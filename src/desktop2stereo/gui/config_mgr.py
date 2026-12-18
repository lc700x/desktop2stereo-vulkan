"""GUI Config Mixin — config read/write, stereo preset data, hot-param save."""
import asyncio
import os

from stereo_runtime.precision import (
    PRECISION_SETTINGS,
    precision_from_settings,
    precision_setting,
)
from streaming.stream_calibration import automatic_peak_bitrate_mbps
from utils import DEFAULT_PORT, OS_NAME
from utils.display_info import display_identity_record, resolve_display_capture_index
from utils.run_mode import normalize_run_mode, target_fps_setting_key
from utils.xr_headset_presets import display_to_xr_headset, xr_headset_to_display

from .capture_sources import (
    get_monitor_index_for_point,
    get_primary_monitor_index,
    monitor_resolution_tier,
)
from .config import (
    COREML_PRECISION_TO_SETTING,
    COREML_SETTING_TO_DISPLAY,
    DEFAULT_FAMILIES,
    DEFAULT_MODEL_LIST,
    DEFAULTS,
    FAMILY_TO_SIZES,
    GUI_MODEL_CATALOG,
    environment_display_label,
    parse_model_name,
)
from .config import (
    save_gui_yaml as save_yaml,
)
from .localization import UI_MESSAGES
from .paths import BASE_DIR, DIAG_LOG


class GUIConfigMixin:
    """Mixin providing config management for Desktop2StereoGUI."""

    # ── config apply ──

    def apply_config(self, cfg, keep_optional=True):
        cfg = cfg.copy()
        capture_mode = cfg.get("Capture Mode", DEFAULTS["Capture Mode"])
        if capture_mode in {"Video", "Image"}:
            capture_mode = "File"
        if capture_mode not in {"Monitor", "Window", "File"}:
            capture_mode = DEFAULTS["Capture Mode"]
        self.capture_mode_key = capture_mode
        self.media_path = str(cfg.get("Media Path") or "")
        self._media_path = self.media_path
        self._media_display_path = self.media_path
        media_position = self._parse_float(
            cfg.get("Media Playback Position", cfg.get("Media Resume Position", 0.0)),
            0.0,
        )
        self.media_resume_position = (
            0.0 if capture_mode == "Image" else max(0.0, media_position)
        )
        self._media_resume_position = self.media_resume_position
        cfg["Capture Mode"] = capture_mode
        cfg["Media Path"] = self.media_path
        cfg["Media Playback Position"] = self.media_resume_position
        cfg["Run Mode"] = normalize_run_mode(
            cfg.get("Run Mode", DEFAULTS.get("Run Mode", "Local Viewer"))
        )
        monitor_identity = cfg.get("Monitor Identity")
        mon_idx = resolve_display_capture_index(
            cfg.get("Monitor Index", DEFAULTS["Monitor Index"]),
            monitor_identity,
        )
        self._missing_monitor_identity = bool(monitor_identity) and mon_idx is None
        cfg["Monitor Index"] = mon_idx
        saved_stereo_index = cfg.get("Stereo Output")
        stereo_identity = cfg.get("Stereo Output Identity")
        self._missing_stereo_output_identity = False
        if saved_stereo_index is not None:
            resolved_stereo_index = resolve_display_capture_index(
                saved_stereo_index,
                stereo_identity,
            )
            self._missing_stereo_output_identity = (
                bool(stereo_identity) and resolved_stereo_index is None
            )
            cfg["Stereo Output"] = resolved_stereo_index
        self._config = cfg.copy()
        self._config.pop("Debug Mode", None)
        self._config.pop("MLX", None)
        
        # Try to find the saved monitor by index, fallback to primary or first available
        label = None
        if mon_idx is not None:
            label = next(
                (lbl for lbl, i in self.monitor_label_to_index.items() if i == mon_idx),
                None,
            )
        if label is None and self.monitor_label_to_index:
            # Fallback: try primary monitor, then first available
            primary_index = get_primary_monitor_index()
            label = next((lbl for lbl, i in self.monitor_label_to_index.items() if i == primary_index), None)
            if label is None:
                label = list(self.monitor_label_to_index.keys())[0]
            # Update config with fallback monitor's identity
            fallback_idx = self.monitor_label_to_index.get(label)
            if fallback_idx is not None:
                self._config["Monitor Index"] = fallback_idx
                self._config["Monitor Identity"] = self._display_identity_for_capture_index(fallback_idx)
                # Clear missing flag since we have a valid fallback
                self._missing_monitor_identity = False
        self.monitor_dd.value = label or ""
        
        # Also apply fallback for stereo output if missing
        stereo_label = None
        stereo_idx = self._config.get("Stereo Output")
        if stereo_idx is not None:
            stereo_label = next((lbl for lbl, i in self.monitor_label_to_index.items() if i == stereo_idx), None)
        if stereo_label is None and self.monitor_label_to_index:
            # Use same fallback as main monitor
            stereo_label = label
            if stereo_label:
                stereo_fallback_idx = self.monitor_label_to_index.get(stereo_label)
                if stereo_fallback_idx is not None:
                    self._config["Stereo Output"] = stereo_fallback_idx
                    self._config["Stereo Output Identity"] = self._display_identity_for_capture_index(stereo_fallback_idx)
                    # Clear missing flag since we have a valid fallback
                    self._missing_stereo_output_identity = False
        self.stereo_monitor_dd.value = stereo_label or ""
        self.selected_window_name = cfg.get("Window Title", "")
        self.selected_window_handle = None
        self.selected_window_rect = None
        if keep_optional and self.capture_mode_key == "Window":
            self.refresh_window_list()
            dev_idx = cfg.get("Computing Device", DEFAULTS["Computing Device"])
            dev_label = next((lbl for lbl, i in self.device_label_to_index.items() if i == dev_idx), None)
            if dev_label:
                self.device_dd.value = dev_label
        model_list = DEFAULT_MODEL_LIST
        selected_model = cfg.get("Depth Model", DEFAULTS["Depth Model"])
        if selected_model not in model_list:
            selected_model = model_list[0] if model_list else DEFAULTS["Depth Model"]
        family, size = parse_model_name(selected_model)
        if family not in DEFAULT_FAMILIES:
            family = DEFAULT_FAMILIES[0] if DEFAULT_FAMILIES else ""
        self.depth_model_dd.options = [f for f in DEFAULT_FAMILIES]
        self.depth_model_dd.value = family
        avail_sizes = FAMILY_TO_SIZES.get(family, [])
        self.model_size_dd.options = [s for s in avail_sizes]
        if size in avail_sizes:
            self.model_size_dd.value = size
        elif avail_sizes:
            self.model_size_dd.value = avail_sizes[0]
        else:
            self.model_size_dd.value = ""
        self.depth_res_dd.value = str(cfg.get("Depth Resolution", DEFAULTS["Depth Resolution"]))
        self.update_depth_resolution_options(self.current_model_name)
        depth_strength = self._clamp_depth_strength(
            cfg.get("Depth Strength", DEFAULTS["Depth Strength"]))
        self.depth_strength_dd.value = f"{depth_strength:.2f}"
        self.depth_quick_dd.value = self._depth_quick_to_display(
            cfg.get("Depth Quick", self._depth_quick_from_strength(depth_strength)))
        self.display_mode_dd.value = cfg.get("Display Mode", DEFAULTS["Display Mode"])
        self.xr_headset_dd.value = xr_headset_to_display(
            cfg.get("XR Headset Model", DEFAULTS["XR Headset Model"]), self.locale)
        self.openxr_floating_widget_cb.value = bool(
            cfg.get("OpenXR Floating Widget", DEFAULTS["OpenXR Floating Widget"])
        )
        self.xr_preview_cb.value = cfg.get("XR Preview Window", DEFAULTS["XR Preview Window"])
        self.local_vsync_cb.value = cfg.get("VSync", DEFAULTS["VSync"])
        self.window_preview_cb.value = cfg.get("Window Preview", DEFAULTS["Window Preview"])
        self.advanced_device_cb.value = False
        self.upscaler_dd.options = self._upscaler_display_options()
        self.upscaler_dd.value = self._upscaler_to_display("Off")
        self.upscaler_sharpness_dd.value = "0.00"
        fps_key = target_fps_setting_key(cfg["Run Mode"])
        fps_default = DEFAULTS.get(fps_key, DEFAULTS["Target FPS"])
        target_fps = self._parse_int(
            cfg.get(fps_key, cfg.get("Target FPS", fps_default)), fps_default
        )
        self.target_fps_dd.value = self._target_fps_to_display(target_fps)
        self.render_policy_dd.value = self._render_policy_to_display(
            cfg.get("Render Size Policy", DEFAULTS["Render Size Policy"]))
        self.render_scale_dd.value = self._render_scale_to_display(
            cfg.get("Render Scale", DEFAULTS["Render Scale"]))
        openxr_render_value = cfg.get(
            "XR Render",
            cfg.get("OpenXR Render Scale", DEFAULTS["XR Render"]),
        )
        if str(cfg.get("XR Render Mode", "")).strip().lower() == "auto":
            openxr_render_value = "Auto (Headset)"
        self.openxr_render_resolution_dd.value = self._openxr_render_resolution_to_display(
            openxr_render_value
        )
        xr_refresh = str(cfg.get("XR Display Refresh", DEFAULTS["XR Display Refresh"])).strip().lower()
        self.xr_refresh_dd.value = {
            "auto": "Auto",
            "90": "90 Hz",
            "90hz": "90 Hz",
            "72": "72 Hz",
            "72hz": "72 Hz",
            "72 hz": "72 Hz",
            "60": "60 Hz",
            "60hz": "60 Hz",
        }.get(xr_refresh, "Auto")
        fixed_width = self._parse_int(cfg.get("Render Fixed Width", DEFAULTS["Render Fixed Width"]), DEFAULTS["Render Fixed Width"])
        fixed_height = self._parse_int(cfg.get("Render Fixed Height", DEFAULTS["Render Fixed Height"]), DEFAULTS["Render Fixed Height"])
        self.render_fixed_dd.value = self._fixed_size_to_display(fixed_width, fixed_height)
        self.render_max_pixels_dd.value = str(self._parse_int(
            cfg.get("Render Max Pixels", DEFAULTS["Render Max Pixels"]), DEFAULTS["Render Max Pixels"]))
        self.render_min_dimension_dd.value = str(self._parse_int(
            cfg.get("Render Min Dimension", DEFAULTS["Render Min Dimension"]), DEFAULTS["Render Min Dimension"]))
        self.render_align_dd.value = str(self._parse_int(cfg.get("Render Align", DEFAULTS["Render Align"]), DEFAULTS["Render Align"]))
        self.antialiasing_dd.value = str(cfg.get("Anti-aliasing", DEFAULTS["Anti-aliasing"]))
        self.depth_pop_dd.value = str(self._clamp_depth_pop(
            cfg.get("Depth Pop", DEFAULTS["Depth Pop"])))
        self.foreground_pop_dd.value = f'{self._parse_float(cfg.get("Foreground Pop", DEFAULTS["Foreground Pop"]), DEFAULTS["Foreground Pop"]):.2f}'
        self.midground_pop_dd.value = f'{self._parse_float(cfg.get("Midground Pop", DEFAULTS["Midground Pop"]), DEFAULTS["Midground Pop"]):.2f}'
        self.background_pop_dd.value = f'{self._parse_float(cfg.get("Background Pop", DEFAULTS["Background Pop"]), DEFAULTS["Background Pop"]):.2f}'
        self.depth_separation_dd.value = self._depth_separation_to_display(
            cfg.get("Depth Separation Preset", DEFAULTS["Depth Separation Preset"]))
        self.convergence_dd.value = str(cfg.get("Convergence", DEFAULTS["Convergence"]))
        self.dynamic_convergence_strength_dd.value = f'{self._parse_float(cfg.get("Dynamic Convergence Strength", DEFAULTS["Dynamic Convergence Strength"]), DEFAULTS["Dynamic Convergence Strength"]):.2f}'
        stereo_preset = self._display_to_preset(cfg.get("Stereo Preset", DEFAULTS["Stereo Preset"]))
        self.stereo_preset_dd.value = self._preset_to_display(stereo_preset)
        self.stereo_quality_dd.value = self._stereo_quality_to_display(
            self._stereo_quality_for_preset(stereo_preset))
        self.parallax_budget_dd.value = self._parallax_budget_to_display(
            cfg.get("Parallax Budget Preset", cfg.get("Parallax Preset", "standard")))
        self.temporal_strength_dd.value = f'{self._parse_float(cfg.get("Temporal Strength", DEFAULTS["Temporal Strength"]), DEFAULTS["Temporal Strength"]):.2f}'
        self.edge_dilation_dd.value = str(cfg.get("Edge Dilation", DEFAULTS["Edge Dilation"]))
        self.mask_feather_dd.value = str(cfg.get("Mask Feather Radius", DEFAULTS["Mask Feather Radius"]))
        self.hole_fill_mode_dd.value = self._hole_fill_mode_to_display(cfg.get("Hole Fill Mode", DEFAULTS["Hole Fill Mode"]))
        self._sync_temporal_with_hole_fill(restore=False)
        self.edge_threshold_dd.value = f'{self._parse_float(cfg.get("Edge Threshold", DEFAULTS["Edge Threshold"]), DEFAULTS["Edge Threshold"]):.2f}'
        self.cross_eyed_cb.value = cfg.get("Cross Eyed", DEFAULTS["Cross Eyed"])
        self.anaglyph_dd.value = cfg.get("Anaglyph Method", DEFAULTS["Anaglyph Method"])
        self.color_brightness_dd.value = f'{self._parse_float(cfg.get("Color Brightness", DEFAULTS["Color Brightness"]), DEFAULTS["Color Brightness"]):.1f}'
        self.color_contrast_dd.value = f'{self._parse_float(cfg.get("Color Contrast", DEFAULTS["Color Contrast"]), DEFAULTS["Color Contrast"]):.1f}'
        self.color_saturation_dd.value = f'{self._parse_float(cfg.get("Color Saturation", DEFAULTS["Color Saturation"]), DEFAULTS["Color Saturation"]):.1f}'
        self.color_gamma_dd.value = f'{self._parse_float(cfg.get("Color Gamma", DEFAULTS["Color Gamma"]), DEFAULTS["Color Gamma"]):.1f}'
        self.color_temperature_dd.value = str(int(self._parse_float(cfg.get("Color Temperature", DEFAULTS["Color Temperature"]), DEFAULTS["Color Temperature"])))
        self.color_tint_dd.value = str(int(self._parse_float(cfg.get("Color Tint", DEFAULTS["Color Tint"]), DEFAULTS["Color Tint"])))
        self.projection_min_lod_dd.value = f'{self._parse_float(cfg.get("Vulkan Projection Min LOD", DEFAULTS["Vulkan Projection Min LOD"]), DEFAULTS["Vulkan Projection Min LOD"]):.2f}'
        self.projection_max_lod_dd.value = f'{self._parse_float(cfg.get("Vulkan Projection Max LOD", DEFAULTS["Vulkan Projection Max LOD"]), DEFAULTS["Vulkan Projection Max LOD"]):.2f}'
        self.projection_mip_lod_bias_dd.value = f'{self._parse_float(cfg.get("Vulkan Projection MIP LOD Bias", DEFAULTS["Vulkan Projection MIP LOD Bias"]), DEFAULTS["Vulkan Projection MIP LOD Bias"]):.2f}'
        self.projection_rcas_sharpness_dd.value = f'{self._parse_float(cfg.get("Vulkan Projection RCAS Sharpness", DEFAULTS["Vulkan Projection RCAS Sharpness"]), DEFAULTS["Vulkan Projection RCAS Sharpness"]):.2f}'
        oversample = max(1.0, min(2.0, self._parse_float(
            cfg.get("Vulkan Projection Screen Oversample", DEFAULTS["Vulkan Projection Screen Oversample"]),
            DEFAULTS["Vulkan Projection Screen Oversample"],
        )))
        self.projection_screen_oversample_dd.value = f"{oversample:.2f}"
        self.advanced_stereo_cb.value = False
        self._sync_advanced_stereo_visibility()
        self._sync_device_advanced_visibility(cfg.get("Run Mode", DEFAULTS.get("Run Mode", "Local Viewer")))
        self.precision_dd.value = precision_setting(precision_from_settings(cfg))
        self.showfps_cb.value = cfg.get("Show FPS", DEFAULTS["Show FPS"])
        self.display_fit_dd.options = self._display_fit_options()
        self.display_fit_dd.value = self._display_fit_to_display(
            cfg.get("Display Fit Mode", DEFAULTS["Display Fit Mode"]))
        if hasattr(self, "stream_display_fit_dd"):
            self.stream_display_fit_dd.options = self._display_fit_options()
            self.stream_display_fit_dd.value = self._display_fit_to_display(
                cfg.get("Stream Display Fit Mode", cfg.get("Display Fit Mode", DEFAULTS["Stream Display Fit Mode"])))
        self.lossless_cb.value = cfg.get(
            "NVIDIA Frame Generation",
            cfg.get("Lossless Scaling Support", DEFAULTS["NVIDIA Frame Generation"]),
        )
        self.lsfg_cb.value = bool(cfg.get("LSFG Support", DEFAULTS["LSFG Support"]))
        if keep_optional:
            self.locale = cfg.get("Language", DEFAULTS["Language"])
            self.lang_dd.value = "English" if self.locale == "EN" else "简体中文"

        saved_ctrl = cfg.get("Controller Model", DEFAULTS.get("Controller Model", "PICO"))
        saved_ctrl_key = str(saved_ctrl).strip().casefold()
        self.ctrl_model_dd.value = next(
            (
                option
                for option in self.ctrl_model_dd.options
                if str(option).strip().casefold() == saved_ctrl_key
            ),
            "PICO",
        )
        saved_env = cfg.get("Environment Model", DEFAULTS.get("Environment Model", "Default"))
        if str(saved_env).strip().lower() == "none":
            saved_env = "Default"
        self.env_key = saved_env if saved_env in self.env_model_keys else (self.env_model_keys[0] if self.env_model_keys else "Default")
        self.env_model_dd.value = environment_display_label(self.env_key, self.locale, self.env_model_display_names)
        self.torch_compile_cb.value = cfg.get("torch.compile")
        if self.torch_compile_cb.value is None:
            self.torch_compile_cb.value = False
        trt_val = cfg.get("TensorRT")
        if trt_val is not None:
            self.tensorrt_cb.value = trt_val
        parallel_workers = cfg.get("Parallel Inference Workers")
        if parallel_workers is None:
            parallel_workers = 2 if bool(cfg.get("Parallel Inference", DEFAULTS["Parallel Inference"])) else 1
        try:
            parallel_workers = int(parallel_workers)
        except (TypeError, ValueError):
            parallel_workers = 1
        self.parallel_inference_dd.options = self._parallel_inference_options()
        self.parallel_inference_dd.value = self._parallel_inference_to_display(parallel_workers)
        self.recompile_trt_cb.value = cfg.get("Recompile TensorRT", DEFAULTS["Recompile TensorRT"])
        mgx_val = cfg.get("MIGraphX")
        if mgx_val is not None:
            self.migraphx_cb.value = mgx_val
        self.recompile_migraphx_cb.value = cfg.get("Recompile MIGraphX", DEFAULTS["Recompile MIGraphX"])
        cml_val = cfg.get("CoreML")
        if cml_val is not None:
            self.coreml_cb.value = cml_val
        self.recompile_coreml_cb.value = cfg.get("Recompile CoreML", DEFAULTS["Recompile CoreML"])
        coreml_precision_setting = str(
            cfg.get("Core ML Precision", DEFAULTS["Core ML Precision"])
        ).strip().casefold()
        self.coreml_precision_dd.value = COREML_SETTING_TO_DISPLAY.get(
            coreml_precision_setting, "Auto"
        )
        ov_val = cfg.get("OpenVINO")
        if ov_val is not None:
            self.openvino_cb.value = ov_val
        self.recompile_openvino_cb.value = cfg.get("Recompile OpenVINO", DEFAULTS["Recompile OpenVINO"])
        self.recompile_trt_cb.visible = self.tensorrt_cb.value and self.tensorrt_cb.visible
        self.recompile_migraphx_cb.visible = self.migraphx_cb.value and self.migraphx_cb.visible
        self.recompile_coreml_cb.visible = self.coreml_cb.value and self.coreml_cb.visible
        coreml_precision_visible = self.coreml_cb.value and self.coreml_cb.visible
        self.coreml_precision_dd.visible = coreml_precision_visible
        self.coreml_precision_label.visible = coreml_precision_visible
        self.coreml_precision_status_dot.visible = coreml_precision_visible
        if hasattr(self, "_update_coreml_precision_status_indicator"):
            self._update_coreml_precision_status_indicator(coreml_precision_setting)
        self.recompile_openvino_cb.visible = self.openvino_cb.value and self.openvino_cb.visible
        ct = cfg.get("Capture Tool", DEFAULTS["Capture Tool"])
        self.capture_tool_dd.value = ct if ct in self.capture_tool_dd.options else (self.capture_tool_dd.options[0] if self.capture_tool_dd.options else '')
        run_mode = cfg.get("Run Mode", DEFAULTS.get("Run Mode", "Local Viewer"))
        if run_mode == "OpenXR Link" and OS_NAME == "Darwin":
            run_mode = "Local Viewer"
        if run_mode == "Moonlight Streamer" and OS_NAME not in ("Windows", "Darwin"):
            run_mode = "Local Viewer"
        self.run_mode_key = run_mode
        self.stream_protocol_key = cfg.get("Stream Protocol", DEFAULTS.get("Stream Protocol", "WebRTC"))
        self.stream_proto_dd.value = self.stream_protocol_key
        self.stream_port_tf.value = str(cfg.get("Streamer Port", DEFAULTS.get("Streamer Port", DEFAULT_PORT)))
        self.stream_calibration_mode_dd.value = (
            UI_MESSAGES[self.locale].get("Auto Calibration", "Auto Calibration")
            if bool(cfg.get("Use Stream Calibration", True))
            else UI_MESSAGES[self.locale].get("Manual", "Manual")
        )
        target_bitrate = self._parse_int(cfg.get("Stream Target Bitrate Mbps", 30), 30)
        peak_bitrate = self._parse_int(cfg.get("Stream Peak Bitrate Mbps", 35), 35)
        manual_bitrate_mode = not bool(cfg.get("Use Stream Calibration", True))
        if manual_bitrate_mode:
            if not 5 <= target_bitrate <= 35:
                target_bitrate = 30
            peak_bitrate = automatic_peak_bitrate_mbps(
                target_bitrate,
                maximum_mbps=35,
            )
        self._set_stream_bitrate_controls(target_bitrate, peak_bitrate)
        self.stream_key_tf.value = cfg.get("Stream Key", DEFAULTS["Stream Key"])
        # Audio output is selected at runtime from the current system default;
        # never restore a previously saved device choice.
        self.audio_dd.value = ""
        self.video_backend_dd.value = {
            "auto": "Auto",
            "pynv": "PyNvVideoCodec",
            "amd": "AMD AMF",
            "intel": "Intel QSV (D3D11)",
            "qsv": "Intel QSV (D3D11)",
            "ffmpeg": "FFmpeg",
            "vulkan": "Vulkan Video",
            "videotoolbox": "Apple VideoToolbox",
        }.get(str(cfg.get("Video Encoder Backend", "auto")).casefold(), "Auto")
        self.crf_tf.value = str(cfg.get("CRF", DEFAULTS["CRF"]))
        self.audio_delay_tf.value = str(cfg.get("Audio Delay", DEFAULTS["Audio Delay"]))
        cm_t = UI_MESSAGES[self.locale]
        capture_mode_label = cm_t.get(
            {
                "Monitor": "Input Screen",
                "Window": "Input Window",
                "File": "Media Player",
            }.get(self.capture_mode_key, self.capture_mode_key),
            self.capture_mode_key,
        )
        self.capture_mode_dd.value = capture_mode_label
        self._sync_capture_mode_visibility()
        self._apply_stereo_output(cfg)
        self.update_tensorrt_visibility_based_on_model(selected_model)
        self.update_migraphx_visibility_based_on_model(selected_model)
        self.update_coreml_visibility_based_on_model(selected_model)
        self.update_openvino_visibility_based_on_model(selected_model)
        self.update_ui_texts()
        self.capture_mode_dd.value = capture_mode_label
        self._sync_visibility()
        self.update_stream_url()
        self.on_device_change(None)
        self.on_capture_tool_change(None)

    # ── config collect ──

    def _collect_config(self):
        if self.capture_mode_key == "Window":
            window_rect = getattr(self, 'selected_window_rect', None)
            if window_rect:
                center_x = window_rect[0] + window_rect[2] // 2
                center_y = window_rect[1] + window_rect[3] // 2
                monitor_idx = get_monitor_index_for_point(center_x, center_y)
            else:
                monitor_idx = get_primary_monitor_index()
        else:
            monitor_idx = self.monitor_label_to_index.get(self.monitor_dd.value, DEFAULTS["Monitor Index"])
        stereo_val = self.stereo_monitor_dd.value
        window_preview = bool(self.window_preview_cb.value)
        if not stereo_val:
            stereo_idx = None
        else:
            stereo_idx = self.monitor_label_to_index.get(stereo_val, None)

        monitor_identity = self._display_identity_for_capture_index(monitor_idx)
        stereo_identity = self._display_identity_for_capture_index(stereo_idx)

        hole_fill_mode = self._display_to_hole_fill_mode(self.hole_fill_mode_dd.value)
        temporal_strength = self._temporal_strength_for_hole_fill(
            self._parse_float(self.temporal_strength_dd.value, DEFAULTS["Temporal Strength"]),
            hole_fill_mode,
        )
        scene_reset_threshold = self._parse_float(self.scene_reset_dd.value, DEFAULTS["Scene Reset Threshold"])
        depth_pop = self._clamp_depth_pop(self._parse_float(self.depth_pop_dd.value, DEFAULTS["Depth Pop"]))
        dynamic_convergence_strength = self._parse_float(self.dynamic_convergence_strength_dd.value, DEFAULTS["Dynamic Convergence Strength"])
        accelerator_values, recompile_values = self._platform_accelerator_values()
        precision_value = str(self.precision_dd.value or DEFAULTS["Precision"]).upper()
        if precision_value not in PRECISION_SETTINGS:
            precision_value = DEFAULTS["Precision"]
        fp16_value = precision_value == "FP16"

        stereo_preset = self._display_to_preset(self.stereo_preset_dd.value)
        preset_values = self._stereo_preset_gui_values(stereo_preset) or {}
        stereo_quality = self._stereo_quality_for_preset(stereo_preset)
        parallax_budget = self._display_to_parallax_budget(self.parallax_budget_dd.value)
        render_fixed_width, render_fixed_height = self._parse_fixed_size(self.render_fixed_dd.value)
        parallel_workers = self._display_to_parallel_inference_workers(
            self.parallel_inference_dd.value
        )
        media_path = str(
            getattr(self, "_media_path", "") or getattr(self, "media_path", "") or ""
        )
        media_position = (
            0.0 if self.capture_mode_key == "Image"
            else self._parse_float(
                getattr(self, "_media_resume_position", getattr(self, "media_resume_position", 0.0)),
                0.0,
            )
        )
        self.media_path = media_path
        self._media_path = media_path
        self.media_resume_position = media_position
        self._media_resume_position = media_position
        self._config.pop("Debug Mode", None)
        fps_key = target_fps_setting_key(self.run_mode_key)
        self._config[fps_key] = self._target_fps_from_display(self.target_fps_dd.value)
        if self._stream_calibration_auto_enabled():
            stream_target_bitrate = self._parse_int(
                self._config.get("Stream Target Bitrate Mbps", 30), 30
            )
            stream_peak_bitrate = self._parse_int(
                self._config.get("Stream Peak Bitrate Mbps", 35), 35
            )
        else:
            stream_target_bitrate = max(
                5,
                min(35, int(round(float(self.stream_target_bitrate_slider.value)))),
            )
            stream_peak_bitrate = automatic_peak_bitrate_mbps(
                stream_target_bitrate,
                maximum_mbps=35,
            )

        self._config.update({
            "Capture Mode": self.capture_mode_key,
            "Media Path": media_path,
            "Media Playback Position": media_position,
            "Monitor Index": monitor_idx,
            "Input Display Resolution Tier": monitor_resolution_tier(monitor_idx),
            "Window Title": self.selected_window_name if self.capture_mode_key == "Window" else "",
            "Show FPS": self.showfps_cb.value,
            "Stereo Preset": stereo_preset,
            "Stereo Quality": stereo_quality,
            "Synthetic View": stereo_quality,
            "Parallax Budget Preset": parallax_budget,
            "Convergence": self._parse_float(self.convergence_dd.value, DEFAULTS["Convergence"]),
            "Dynamic Convergence": dynamic_convergence_strength > 0.0,
            "Dynamic Convergence Strength": dynamic_convergence_strength,
            "Display Mode": self.display_mode_dd.value,
            "Model List": GUI_MODEL_CATALOG,
            "Depth Model": self.current_model_name,
            "Depth Strength": self._clamp_depth_strength(self.depth_strength_dd.value),
            "Depth Quick": self._display_to_depth_quick(self.depth_quick_dd.value),
            "Anti-aliasing": self._parse_int(self.antialiasing_dd.value, DEFAULTS["Anti-aliasing"]),
            "Depth Antialias Strength": self._parse_float(self.antialiasing_dd.value, DEFAULTS["Depth Antialias Strength"]),
            "Temporal": temporal_strength > 0.0,
            "Temporal Strength": temporal_strength,
            "Auto Scene Reset": scene_reset_threshold > 0.0,
            "Scene Reset Threshold": scene_reset_threshold,
            "Edge Dilation": self._parse_int(self.edge_dilation_dd.value, DEFAULTS["Edge Dilation"]),
            "Mask Feather Radius": self._parse_int(self.mask_feather_dd.value, DEFAULTS["Mask Feather Radius"]),
            "Hole Fill Mode": hole_fill_mode,
            "Hole Fill Radius": int(preset_values.get("hole_fill_radius", DEFAULTS["Hole Fill Radius"])),
            "Hole Fill Strength": float(preset_values.get("hole_fill_strength", DEFAULTS["Hole Fill Strength"])),
            "Edge Threshold": self._parse_float(self.edge_threshold_dd.value, DEFAULTS["Edge Threshold"]),
            "Cross Eyed": self.cross_eyed_cb.value,
            "Anaglyph Method": self.anaglyph_dd.value,
            "Color Brightness": self._parse_float(self.color_brightness_dd.value, DEFAULTS["Color Brightness"]),
            "Color Contrast": self._parse_float(self.color_contrast_dd.value, DEFAULTS["Color Contrast"]),
            "Color Saturation": self._parse_float(self.color_saturation_dd.value, DEFAULTS["Color Saturation"]),
            "Color Gamma": self._parse_float(self.color_gamma_dd.value, DEFAULTS["Color Gamma"]),
            "Color Temperature": self._parse_float(self.color_temperature_dd.value, DEFAULTS["Color Temperature"]),
            "Color Tint": self._parse_float(self.color_tint_dd.value, DEFAULTS["Color Tint"]),
            "Vulkan Projection Min LOD": self._parse_float(self.projection_min_lod_dd.value, DEFAULTS["Vulkan Projection Min LOD"]),
            "Vulkan Projection Max LOD": self._parse_float(self.projection_max_lod_dd.value, DEFAULTS["Vulkan Projection Max LOD"]),
            "Vulkan Projection MIP LOD Bias": self._parse_float(self.projection_mip_lod_bias_dd.value, DEFAULTS["Vulkan Projection MIP LOD Bias"]),
            "Vulkan Projection RCAS Sharpness": self._parse_float(self.projection_rcas_sharpness_dd.value, DEFAULTS["Vulkan Projection RCAS Sharpness"]),
            "Vulkan Projection Screen Oversample": max(1.0, min(2.0,
                self._parse_float(self.projection_screen_oversample_dd.value, DEFAULTS["Vulkan Projection Screen Oversample"]))),
            "Depth Pop": depth_pop,
            "Foreground Pop": self._parse_float(self.foreground_pop_dd.value, DEFAULTS["Foreground Pop"]),
            "Midground Pop": self._parse_float(self.midground_pop_dd.value, DEFAULTS["Midground Pop"]),
            "Background Pop": self._parse_float(self.background_pop_dd.value, DEFAULTS["Background Pop"]),
            "Depth Separation Preset": self._display_to_depth_separation(self.depth_separation_dd.value),
            "Depth Resolution": self._parse_int(self.depth_res_dd.value, DEFAULTS["Depth Resolution"]),
            "Precision": precision_value,
            "FP16": fp16_value,
            "Computing Device": self.device_label_to_index.get(self.device_dd.value, DEFAULTS["Computing Device"]),
            "Language": self.locale,
            "Run Mode": self.run_mode_key,
            "XR Headset Model": display_to_xr_headset(self.xr_headset_dd.value),
            "OpenXR Floating Widget": bool(self.openxr_floating_widget_cb.value),
            "XR Preview Window": self.xr_preview_cb.value,
            "XR Display Refresh": {
                "Auto": "auto",
                "90 Hz": "90",
                "72 Hz": "72",
                "60 Hz": "60",
            }.get(self.xr_refresh_dd.value, "auto"),
            "VSync": self.local_vsync_cb.value,
            "Window Preview": window_preview,
            "Processing Resolution": self._config.get("Processing Resolution", DEFAULTS["Processing Resolution"]),
            "Render Size Policy": "scaled",
            "Render Scale": self._display_to_render_scale(self.render_scale_dd.value),
            "XR Render": self._display_to_openxr_render_resolution(
                self.openxr_render_resolution_dd.value
            ),
            "XR Render Mode": (
                "auto"
                if self._openxr_render_resolution_is_auto(
                    self.openxr_render_resolution_dd.value
                )
                else "manual"
            ),
            "Render Fixed Width": render_fixed_width,
            "Render Fixed Height": render_fixed_height,
            "Render Max Pixels": self._parse_int(self.render_max_pixels_dd.value, DEFAULTS["Render Max Pixels"]),
            "Render Min Dimension": self._parse_int(self.render_min_dimension_dd.value, DEFAULTS["Render Min Dimension"]),
            "Render Align": self._parse_int(self.render_align_dd.value, DEFAULTS["Render Align"]),
            "Upscaler": "Off",
            "Upscaler Sharpness": 0.0,
            "Stream Protocol": self.stream_proto_dd.value,
            "Streamer Port": self._parse_int(self.stream_port_tf.value, DEFAULTS["Streamer Port"]),
            # Legacy JPEG compression is separate from Quality Scale geometry.
            "Stream Quality": self._parse_int(self._config.get("Stream Quality"), DEFAULTS["Stream Quality"]),
            "Use Stream Calibration": self._stream_calibration_auto_enabled(),
            "Stream Target Bitrate Mbps": stream_target_bitrate,
            "Stream Peak Bitrate Mbps": stream_peak_bitrate,
            "Stream Calibration Port": self._parse_int(
                min(65535, self._parse_int(self.stream_port_tf.value, DEFAULT_PORT) + 1),
                min(65535, self._parse_int(self.stream_port_tf.value, DEFAULT_PORT) + 1),
            ),
            "torch.compile": self.torch_compile_cb.value,
            **accelerator_values,
            "Parallel Inference": parallel_workers > 1,
            "Parallel Inference Workers": parallel_workers,
            **recompile_values,
            "Core ML Precision": COREML_PRECISION_TO_SETTING.get(
                self.coreml_precision_dd.value, "auto"
            ),
            "Capture Tool": self.capture_tool_dd.value,
            "Display Fit Mode": self._display_to_display_fit(self.display_fit_dd.value),
            "Stream Display Fit Mode": self._display_to_display_fit(
                getattr(self, "stream_display_fit_dd", self.display_fit_dd).value
            ),
            # Retain the legacy keys for older runtime packages reading the same YAML.
            "Fill 16:9": self._display_to_display_fit(self.display_fit_dd.value) == "contain",
            "Fix Viewer Aspect": self._display_to_display_fit(self.display_fit_dd.value) != "stretch",
            "NVIDIA Frame Generation": bool(self.lossless_cb.value),
            "LSFG Support": bool(self.lsfg_cb.value),
            "Stream Key": self.stream_key_tf.value,
            "Video Encoder Backend": {
                "Auto": "auto",
                "PyNvVideoCodec": "pynv",
                "AMD AMF": "amd",
                "Intel QSV (D3D11)": "intel",
                "FFmpeg": "ffmpeg",
                "Vulkan Video": "vulkan",
                "Apple VideoToolbox": "videotoolbox",
            }.get(self.video_backend_dd.value, "ffmpeg"),
            "CRF": self._parse_int(self.crf_tf.value, DEFAULTS["CRF"]),
            "Audio Delay": self._parse_float(self.audio_delay_tf.value, DEFAULTS["Audio Delay"]),
            "Monitor Identity": monitor_identity,
            "Stereo Output": stereo_idx,
            "Stereo Output Identity": stereo_identity,
            "Controller Model": self.ctrl_model_dd.value,
            "Environment Model": self.env_key,
        })
        # Remove legacy persisted audio selections on Windows/Linux: the
        # runtime resolves the current default output through SoundCard/WASAPI
        # on every start. On macOS the selected Stereo Mix device is kept
        # (v2.5.0 parity) so the runtime captures the user's chosen device by
        # name instead of auto-selecting a possibly silent loopback.
        if OS_NAME != "Darwin":
            self._config.pop("Stereo Mix", None)
        self.recompile_trt_cb.value = False
        self.recompile_migraphx_cb.value = False
        self.recompile_coreml_cb.value = False
        self.recompile_openvino_cb.value = False

    # ── stereo hot-param save ──

    @staticmethod
    def _temporal_strength_for_hole_fill(temporal_strength, hole_fill_mode):
        strength = max(0.0, float(temporal_strength))
        return 0.0 if str(hole_fill_mode).strip().lower() == "none" else strength

    def _sync_temporal_with_hole_fill(self, *, restore):
        hole_fill_mode = self._display_to_hole_fill_mode(self.hole_fill_mode_dd.value)
        current_strength = self._parse_float(
            self.temporal_strength_dd.value,
            DEFAULTS["Temporal Strength"],
        )
        if hole_fill_mode == "none":
            effective_strength = 0.0
        elif restore and current_strength <= 0.0:
            stereo_preset = self._display_to_preset(self.stereo_preset_dd.value)
            preset_values = self._stereo_preset_gui_values(stereo_preset) or {}
            effective_strength = max(0.0, float(preset_values.get("temporal_strength", 0.0)))
        else:
            effective_strength = current_strength
        self.temporal_strength_dd.value = f"{effective_strength:.2f}"

    def on_hole_fill_mode_change(self, e=None):
        self._sync_temporal_with_hole_fill(restore=True)
        self.on_stereo_hot_param_change(e)

    def on_stereo_hot_param_change(self, e=None):
        self._schedule_stereo_hot_save()

    def on_audio_delay_change(self, e=None):
        try:
            delay = float(self.audio_delay_tf.value)
        except (TypeError, ValueError):
            return
        if -10.0 <= delay <= 10.0:
            self._schedule_stereo_hot_save()

    def _schedule_stereo_hot_save(self, delay=0.15):
        task = getattr(self, "_hot_save_task", None)
        if task and not task.done():
            task.cancel()
        try:
            self._hot_save_task = asyncio.create_task(self._save_stereo_hot_params_after_delay(delay))
        except RuntimeError:
            self._save_stereo_hot_params()

    async def _save_stereo_hot_params_after_delay(self, delay):
        try:
            await asyncio.sleep(delay)
            self._save_stereo_hot_params()
        except asyncio.CancelledError:
            return

    def _save_stereo_hot_params(self):
        path = os.path.join(BASE_DIR, "settings.yaml")
        # The live GUI state is authoritative. Preserve only OpenXR runtime
        # fields via save_gui_yaml (aliased as save_yaml); reloading the whole
        # saved file here would overwrite the model/precision just selected.
        cfg = self._config.copy()
        cfg.pop("Debug Mode", None)
        cfg.pop("MLX", None)
        hole_fill_mode = self._display_to_hole_fill_mode(self.hole_fill_mode_dd.value)
        temporal_strength = self._temporal_strength_for_hole_fill(
            self._parse_float(self.temporal_strength_dd.value, DEFAULTS["Temporal Strength"]),
            hole_fill_mode,
        )
        scene_reset_threshold = self._parse_float(self.scene_reset_dd.value, DEFAULTS["Scene Reset Threshold"])
        antialias_strength = self._parse_float(self.antialiasing_dd.value, DEFAULTS["Depth Antialias Strength"])
        depth_pop = self._clamp_depth_pop(self._parse_float(self.depth_pop_dd.value, DEFAULTS["Depth Pop"]))
        self.depth_pop_dd.value = f"{depth_pop:.1f}"
        dynamic_convergence_strength = self._parse_float(self.dynamic_convergence_strength_dd.value, DEFAULTS["Dynamic Convergence Strength"])
        stereo_preset = self._display_to_preset(self.stereo_preset_dd.value)
        preset_values = self._stereo_preset_gui_values(stereo_preset) or {}
        stereo_quality = self._stereo_quality_for_preset(stereo_preset)
        parallax_budget = self._display_to_parallax_budget(self.parallax_budget_dd.value)

        display_fit_mode = self._display_to_display_fit(self.display_fit_dd.value)
        stream_fit_mode = self._display_to_display_fit(
            getattr(self, "stream_display_fit_dd", self.display_fit_dd).value
        )
        precision_value = str(
            getattr(getattr(self, "precision_dd", None), "value", "")
            or cfg.get("Precision", DEFAULTS["Precision"])
        ).upper()
        if precision_value not in PRECISION_SETTINGS:
            precision_value = DEFAULTS["Precision"]
        depth_model = getattr(self, "current_model_name", None) or cfg.get(
            "Depth Model", DEFAULTS["Depth Model"]
        )
        depth_resolution = self._parse_int(
            getattr(getattr(self, "depth_res_dd", None), "value", None),
            int(cfg.get("Depth Resolution", DEFAULTS["Depth Resolution"])),
        )
        device_label = getattr(getattr(self, "device_dd", None), "value", "")
        computing_device = cfg.get("Computing Device", DEFAULTS["Computing Device"])
        label_to_index = getattr(self, "device_label_to_index", None)
        if isinstance(label_to_index, dict) and device_label in label_to_index:
            computing_device = label_to_index[device_label]
        cfg.update({
            "Depth Model": depth_model,
            "Depth Resolution": depth_resolution,
            "Precision": precision_value,
            "FP16": precision_value == "FP16",
            "Computing Device": computing_device,
            "Show FPS": bool(self.showfps_cb.value),
            "Display Fit Mode": display_fit_mode,
            "Stream Display Fit Mode": stream_fit_mode,
            "Fill 16:9": display_fit_mode == "contain",
            "Fix Viewer Aspect": display_fit_mode != "stretch",
            "Stereo Preset": stereo_preset,
            "Stereo Quality": stereo_quality,
            "Synthetic View": stereo_quality,
            "Parallax Budget Preset": parallax_budget,
            "Convergence": self._parse_float(self.convergence_dd.value, DEFAULTS["Convergence"]),
            "Dynamic Convergence": dynamic_convergence_strength > 0.0,
            "Dynamic Convergence Strength": dynamic_convergence_strength,
            "Depth Strength": self._clamp_depth_strength(self.depth_strength_dd.value),
            "Depth Quick": self._display_to_depth_quick(self.depth_quick_dd.value),
            "Temporal": temporal_strength > 0.0,
            "Temporal Strength": temporal_strength,
            "Auto Scene Reset": scene_reset_threshold > 0.0,
            "Scene Reset Threshold": scene_reset_threshold,
            "Depth Pop": depth_pop,
            "Foreground Pop": self._parse_float(self.foreground_pop_dd.value, DEFAULTS["Foreground Pop"]),
            "Midground Pop": self._parse_float(self.midground_pop_dd.value, DEFAULTS["Midground Pop"]),
            "Background Pop": self._parse_float(self.background_pop_dd.value, DEFAULTS["Background Pop"]),
            "Depth Separation Preset": self._display_to_depth_separation(self.depth_separation_dd.value),
            "Anti-aliasing": self._parse_int(self.antialiasing_dd.value, DEFAULTS["Anti-aliasing"]),
            "Depth Antialias Strength": antialias_strength,
            "Edge Dilation": self._parse_int(self.edge_dilation_dd.value, DEFAULTS["Edge Dilation"]),
            "Mask Feather Radius": self._parse_int(self.mask_feather_dd.value, DEFAULTS["Mask Feather Radius"]),
            "Hole Fill Mode": hole_fill_mode,
            "Hole Fill Radius": int(preset_values.get("hole_fill_radius", DEFAULTS["Hole Fill Radius"])),
            "Hole Fill Strength": float(preset_values.get("hole_fill_strength", DEFAULTS["Hole Fill Strength"])),
            "Edge Threshold": self._parse_float(self.edge_threshold_dd.value, DEFAULTS["Edge Threshold"]),
            "Anaglyph Method": self.anaglyph_dd.value,
            "Color Brightness": self._parse_float(self.color_brightness_dd.value, DEFAULTS["Color Brightness"]),
            "Color Contrast": self._parse_float(self.color_contrast_dd.value, DEFAULTS["Color Contrast"]),
            "Color Saturation": self._parse_float(self.color_saturation_dd.value, DEFAULTS["Color Saturation"]),
            "Color Gamma": self._parse_float(self.color_gamma_dd.value, DEFAULTS["Color Gamma"]),
            "Color Temperature": self._parse_float(self.color_temperature_dd.value, DEFAULTS["Color Temperature"]),
            "Color Tint": self._parse_float(self.color_tint_dd.value, DEFAULTS["Color Tint"]),
            "Vulkan Projection Min LOD": self._parse_float(self.projection_min_lod_dd.value, DEFAULTS["Vulkan Projection Min LOD"]),
            "Vulkan Projection Max LOD": self._parse_float(self.projection_max_lod_dd.value, DEFAULTS["Vulkan Projection Max LOD"]),
            "Vulkan Projection MIP LOD Bias": self._parse_float(self.projection_mip_lod_bias_dd.value, DEFAULTS["Vulkan Projection MIP LOD Bias"]),
            "Vulkan Projection RCAS Sharpness": self._parse_float(self.projection_rcas_sharpness_dd.value, DEFAULTS["Vulkan Projection RCAS Sharpness"]),
            "Vulkan Projection Screen Oversample": max(1.0, min(2.0,
                self._parse_float(self.projection_screen_oversample_dd.value, DEFAULTS["Vulkan Projection Screen Oversample"]))),
            "XR Render": self._display_to_openxr_render_resolution(
                self.openxr_render_resolution_dd.value
            ),
            "XR Render Mode": (
                "auto"
                if self._openxr_render_resolution_is_auto(
                    self.openxr_render_resolution_dd.value
                )
                else "manual"
            ),
            "XR Display Refresh": {
                "Auto": "auto",
                "90 Hz": "90",
                "72 Hz": "72",
                "60 Hz": "60",
            }.get(self.xr_refresh_dd.value, "auto"),
            "Cross Eyed": bool(self.cross_eyed_cb.value),
            "Audio Delay": self._parse_float(
                self.audio_delay_tf.value, DEFAULTS["Audio Delay"]
            ),
        })
        ok, err = save_yaml(path, cfg)
        if ok:
            self._config.update(cfg)
            self.set_status(UI_MESSAGES[self.locale]["stereo_parameters_saved"], key="stereo_parameters_saved")
        else:
            self.set_status(UI_MESSAGES[self.locale]["failed_save_yaml"].format(err))

    # ── stereo preset values (static data) ──

    @staticmethod
    def _stereo_preset_gui_values(preset):
        presets = {
            "traditional_fastest": {
                "quality": "fast", "parallax_budget": "standard", "depth_strength": 0.48, "depth_quick": "Standard",
                "convergence": 0.5, "dynamic_convergence": False, "dynamic_convergence_strength": 0.0,
                "temporal_strength": 0.0, "scene_reset_threshold": 0.22,
                "depth_pop": 0.0, "depth_separation": "default", "foreground_pop": 1.0, "midground_pop": 1.0, "background_pop": 1.0, "antialiasing": 0, "depth_antialias_strength": 0.0,
                "edge_dilation": 0, "mask_feather_radius": 0, "hole_fill_mode": "balanced",
                "hole_fill_radius": 0, "hole_fill_strength": 0.0, "edge_threshold": 0.04,
                "cross_eyed": False,
            },
            "cinema": {
                "quality": "quality_4k", "parallax_budget": "standard", "depth_strength": 0.48, "depth_quick": "Standard",
                "convergence": 0.5, "dynamic_convergence": False, "dynamic_convergence_strength": 0.0,
                "temporal_strength": 0.0, "scene_reset_threshold": 0.22,
                "depth_pop": 0.0, "depth_separation": "default", "foreground_pop": 1.0, "midground_pop": 1.0, "background_pop": 1.0, "antialiasing": 2, "depth_antialias_strength": 2.0,
                "edge_dilation": 1, "mask_feather_radius": 1, "hole_fill_mode": "none",
                "hole_fill_radius": 0, "hole_fill_strength": 0.0, "edge_threshold": 0.04,
                "cross_eyed": False,
            },
            "game_low_latency": {
                "quality": "fast_plus", "parallax_budget": "standard", "depth_strength": 0.48, "depth_quick": "Standard",
                "convergence": 0.5, "dynamic_convergence": False, "dynamic_convergence_strength": 0.0,
                "temporal_strength": 0.0, "scene_reset_threshold": 0.18,
                "depth_pop": 0.0, "depth_separation": "default", "foreground_pop": 1.0, "midground_pop": 1.0, "background_pop": 1.0, "antialiasing": 2, "depth_antialias_strength": 2.0,
                "edge_dilation": 1, "mask_feather_radius": 0, "hole_fill_mode": "none",
                "hole_fill_radius": 0, "hole_fill_strength": 0.0, "edge_threshold": 0.04,
                "cross_eyed": False,
            },
            "still_image_hq": {
                "quality": "hq_4k", "parallax_budget": "standard", "depth_strength": 0.48, "depth_quick": "Standard",
                "convergence": 0.5, "dynamic_convergence": False, "dynamic_convergence_strength": 0.0,
                "temporal_strength": 0.0, "scene_reset_threshold": 0.00,
                "depth_pop": 0.0, "depth_separation": "default", "foreground_pop": 1.0, "midground_pop": 1.0, "background_pop": 1.0, "antialiasing": 2, "depth_antialias_strength": 2.0,
                "edge_dilation": 3, "mask_feather_radius": 3, "hole_fill_mode": "quality",
                "hole_fill_radius": 3, "hole_fill_strength": 1.0, "edge_threshold": 0.04,
                "cross_eyed": False,
            },
            "debug_export": {
                "quality": "quality_4k", "parallax_budget": "standard", "depth_strength": 0.48, "depth_quick": "Standard",
                "convergence": 0.5, "dynamic_convergence": False, "dynamic_convergence_strength": 0.0,
                "temporal_strength": 0.0, "scene_reset_threshold": 0.22,
                "depth_pop": 0.0, "depth_separation": "default", "foreground_pop": 1.0, "midground_pop": 1.0, "background_pop": 1.0, "antialiasing": 2, "depth_antialias_strength": 2.0,
                "edge_dilation": 1, "mask_feather_radius": 0, "hole_fill_mode": "balanced",
                "hole_fill_radius": 1, "hole_fill_strength": 0.60, "edge_threshold": 0.04,
                "cross_eyed": False,
            },
        }
        return presets.get(preset)

    @staticmethod
    def _depth_separation_values(value):
        return {
            "default": (1.00, 1.00, 1.00),
            "standard": (1.15, 1.05, 1.05),
            "strong": (1.25, 1.10, 1.00),
            "weak": (1.15, 1.05, 0.85),
        }.get(value, (1.15, 1.05, 1.05))

    @classmethod
    def _stereo_quality_for_preset(cls, preset):
        values = cls._stereo_preset_gui_values(preset)
        if values:
            return values["quality"]
        return DEFAULTS["Stereo Quality"]

    @staticmethod
    def _depth_strength_for_quick(value):
        return {"Soft": 0.32, "Standard": 0.48, "Enhanced": 0.50}.get(value, 0.48)

    @staticmethod
    def _clamp_depth_strength(value):
        try:
            strength = float(value)
        except (TypeError, ValueError):
            strength = float(DEFAULTS["Depth Strength"])
        return max(0.0, min(0.5, strength))

    # ── stereo quality converters (delegate to localization module) ──

    def _stereo_quality_options(self):
        from .localization import stereo_quality_options
        return stereo_quality_options(self.locale)

    def _stereo_quality_to_display(self, value):
        from .localization import stereo_quality_to_display
        return stereo_quality_to_display(value, self.locale)

    def _parallax_budget_options(self):
        from .localization import parallax_budget_options
        return parallax_budget_options(self.locale)

    def _parallax_budget_to_display(self, value):
        from .localization import parallax_budget_to_display
        return parallax_budget_to_display(value, self.locale)

    def _hole_fill_mode_options(self):
        from .localization import hole_fill_mode_options
        return hole_fill_mode_options(self.locale)

    def _hole_fill_mode_to_display(self, value):
        from .localization import hole_fill_mode_to_display
        return hole_fill_mode_to_display(value, self.locale)

    def _depth_separation_options(self):
        from .localization import depth_separation_options
        return depth_separation_options(self.locale)

    def _depth_separation_to_display(self, value):
        from .localization import depth_separation_to_display
        return depth_separation_to_display(value, self.locale)

    def _display_identity_for_capture_index(self, capture_index):
        if capture_index is None:
            return None
        displays = getattr(self, "monitor_label_to_display", {})
        for label, index in self.monitor_label_to_index.items():
            if int(index) == int(capture_index):
                return display_identity_record(displays.get(label))
        return None

    def _display_fit_options(self):
        texts = UI_MESSAGES[self.locale]
        return [
            texts["Display Fit Contain"],
            texts["Display Fit Cover"],
            texts["Display Fit Stretch"],
        ]

    def _display_fit_to_display(self, value):
        texts = UI_MESSAGES[self.locale]
        normalized = str(value or "contain").strip().casefold()
        return {
            "contain": texts["Display Fit Contain"],
            "cover": texts["Display Fit Cover"],
            "stretch": texts["Display Fit Stretch"],
        }.get(normalized, texts["Display Fit Contain"])

    @staticmethod
    def _display_to_display_fit(value):
        normalized = str(value or "").strip().casefold()
        translations = {
            "keep ratio (complete)": "contain",
            "保持比例（完整）": "contain",
            "keep ratio (fill)": "cover",
            "保持比例（铺满）": "cover",
            "stretch to fill": "stretch",
            "拉伸铺满": "stretch",
        }
        return translations.get(normalized, "contain")

    def _parallel_inference_options(self):
        from .localization import parallel_inference_options
        return parallel_inference_options(self.locale)

    def _parallel_inference_to_display(self, workers):
        from .localization import parallel_inference_to_display
        return parallel_inference_to_display(workers, self.locale)

    @staticmethod
    def _display_to_parallel_inference_workers(value):
        from .localization import display_to_parallel_inference_workers
        return display_to_parallel_inference_workers(value)

    @staticmethod
    def _display_to_depth_separation(value):
        from .localization import display_to_depth_separation
        return display_to_depth_separation(value)

    @staticmethod
    def _display_to_hole_fill_mode(value):
        from .localization import display_to_hole_fill_mode
        return display_to_hole_fill_mode(value)

    @staticmethod
    def _display_to_stereo_quality(value):
        from .localization import display_to_stereo_quality
        return display_to_stereo_quality(value)

    @staticmethod
    def _display_to_parallax_budget(value):
        from .localization import display_to_parallax_budget
        return display_to_parallax_budget(value)

    # ── static converters (no self.locale dependency) ──

    @staticmethod
    def _upscaler_from_display(value):
        return "Off"

    @staticmethod
    def _target_fps_from_display(value):
        value_l = str(value or "").strip().lower()
        if value_l in ("auto", "自动"):
            return 0
        try:
            return int(value_l)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _display_to_depth_quick(value):
        mapping = {
            "Soft": "Soft", "Standard": "Standard", "Enhanced": "Enhanced",
            "柔和": "Soft", "标准": "Standard", "增强": "Enhanced",
        }
        return mapping.get(value, str(value or "Standard"))

    @staticmethod
    def _depth_quick_from_strength(value):
        try:
            strength = float(value)
        except (TypeError, ValueError):
            return "Standard"
        if strength < 0.225:
            return "Soft"
        if strength > 0.275:
            return "Enhanced"
        return "Standard"

    @staticmethod
    def _display_to_preset(value):
        mapping = {
            "Traditional / Fastest": "traditional_fastest", "传统 / 速度快": "traditional_fastest",
            "Cinema": "cinema", "Cinema / Balance": "cinema", "影院": "cinema", "电影 / 偏均衡": "cinema",
            "Game / Low Latency": "game_low_latency", "游戏 / 低延迟": "game_low_latency",
            "Image  / High Quality": "still_image_hq", "图片 / 高质量": "still_image_hq",
            "Debug / Export": "cinema", "调试 / 导出": "cinema",
        }
        return mapping.get(value, str(value or "cinema").strip().lower())

    @staticmethod
    def _fixed_size_to_display(width, height):
        return f"{width}x{height}"

    @staticmethod
    def _parse_fixed_size(value):
        text = str(value or "").strip().lower().replace(" ", "")
        if "x" not in text:
            return DEFAULTS["Render Fixed Width"], DEFAULTS["Render Fixed Height"]
        width_text, height_text = text.split("x", 1)
        try:
            width = int(width_text)
            height = int(height_text)
        except (TypeError, ValueError):
            return DEFAULTS["Render Fixed Width"], DEFAULTS["Render Fixed Height"]
        if width <= 0 or height <= 0:
            return DEFAULTS["Render Fixed Width"], DEFAULTS["Render Fixed Height"]
        return width, height

    @staticmethod
    def _clamp_depth_pop(value):
        try:
            value = float(value)
        except (ValueError, TypeError):
            value = float(DEFAULTS["Depth Pop"])
        return max(-0.9, min(5.0, value))

    @staticmethod
    def _parse_int(val, default):
        try:
            return int(val)
        except (ValueError, TypeError):
            return default

    @staticmethod
    def _parse_float(val, default):
        try:
            return float(val)
        except (ValueError, TypeError):
            return default
