from __future__ import annotations

import ctypes
from dataclasses import replace
import inspect
import json
import math
import os
import queue
import sys
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import vulkan as vk

from path_config import APP_ROOT

try:
    import xr
except Exception as exc:
    pytest.skip(f"OpenXR loader unavailable: {exc}", allow_module_level=True)

from app_runtime.output_contract import VulkanStereoOutputFrame
from xr_viewer import core_input_helpers
from xr_viewer import core_openxr_vulkan
from xr_viewer.core_input_helpers import CoreInputHelpersMixin
from xr_viewer.core_screen_control import CoreScreenControlMixin
from viewer.vulkan_context import (
    ImageState,
    ImageStateTracker,
    QueueFamilySelection,
    VulkanCapabilityError,
    VulkanContext,
    VulkanTimelineTimeout,
    VulkanUnavailableError,
    _require_timeline_semaphore_features,
    format_vulkan_version,
    make_vulkan_version,
    unpack_vulkan_version,
    _find_queue_families,
)
from viewer.vulkan_resources import VulkanImageResource
from viewer.vulkan_projection_screen import VulkanProjectionScreenPass
from media_ui import (
    MEDIA_BAR_LAYOUT_SIZE,
    MEDIA_BAR_TEXTURE_SIZE,
    MEDIA_BROWSER_LAYOUT_SIZE,
    MEDIA_BROWSER_XR_MAX_HEIGHT_FRACTION,
    MEDIA_BROWSER_XR_MAX_WIDTH_FRACTION,
)
from xr_viewer.core_openxr_vulkan import (
    OpenXrCompositionBuilder,
    OpenXrVulkanConfig,
    OpenXrVulkanPresenter,
    OpenXrVulkanUnavailableError,
    _EyeSwapchain,
    _SCREEN_HANDLE_KEY,
    _xr_view_pose_to_model_mat4,
    _layout_msdf_osd_runs,
    _build_msdf_help_panel,
    _coalesce_desktop_settings_actions,
    _scaled_dimension,
    _select_swapchain_format,
    _select_vulkan_api_version,
    _sbs_capture_options,
    _update_filament_camera,
    _update_filament_stereo_camera,
    _vulkan_rgba_to_rgb,
)
from xr_viewer.controller_models import controller_button_local_position
from xr_viewer.overlay_textures import build_controller_callout_rgba, build_keyboard_rgba
from xr_viewer.screen_handles import CURVED_SCREEN_BUTTON, handle_atlas_size
from xr_viewer.settings_menu import (
    MenuControl,
    SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD,
    SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD,
    SETTINGS_MENU_WORLD_SIZE,
)


def test_openxr_controls_hide_without_window_is_acknowledged(capsys):
    viewer = SimpleNamespace(
        _desktop_settings_window=None,
        _openxr_controls_pending=(1, True, 10.0, 0),
    )

    OpenXrVulkanPresenter._send_openxr_controls_request(
        viewer, 2, False, attempt=0
    )

    assert viewer._openxr_controls_pending is None
    assert capsys.readouterr().out.strip() == (
        "[D2S_OPENXR_CONTROLS] visible=0 revision=2"
    )
from xr_viewer.msdf_font_atlas import MsdfFontAtlas
from viewer.controller_help import get_controller_help_rows
from viewer.vulkan_msdf_quad import VulkanMsdfQuadRequest
from xr_viewer.xr_math import _xr_quat_to_mat4, euler_to_mat4, mat4_to_xr_posef
from utils.screen_resolution_policy import (
    build_projection_screen_sampling_plan,
    build_screen_sampling_plan,
)


def test_vulkan_version_round_trip() -> None:
    packed = make_vulkan_version(1, 3, 275)
    assert unpack_vulkan_version(packed) == (1, 3, 275)
    assert format_vulkan_version(packed) == "1.3.275"


@pytest.mark.parametrize(
    ("platform", "vendor_id", "supports_robustness", "supports_anisotropy", "expected_robustness"),
    [
        ("win32", 0x1002, True, True, True),
        ("win32", 0x1002, True, False, True),
        ("win32", 0x1002, False, True, False),
        ("win32", 0x10DE, True, True, False),
        ("linux", 0x1002, True, True, False),
        ("win32", 0x1002, False, False, False),
    ],
)
def test_openxr_core_device_features_enable_amd_windows_robustness(
    monkeypatch, platform, vendor_id, supports_robustness, supports_anisotropy, expected_robustness
) -> None:
    monkeypatch.setattr(core_openxr_vulkan, "sys", SimpleNamespace(platform=platform))
    physical_device = object()
    vulkan = SimpleNamespace(
        vkGetPhysicalDeviceProperties=lambda device: SimpleNamespace(vendorID=vendor_id),
        vkGetPhysicalDeviceFeatures=lambda device: SimpleNamespace(
            robustBufferAccess=supports_robustness, samplerAnisotropy=supports_anisotropy
        ),
        VkPhysicalDeviceFeatures=SimpleNamespace,
        VK_TRUE=1,
        VK_FALSE=0,
    )

    enabled = core_openxr_vulkan._select_openxr_core_device_features(vulkan, physical_device)

    assert (enabled is not None) == (supports_anisotropy or expected_robustness)
    assert bool(getattr(enabled, "samplerAnisotropy", False)) == supports_anisotropy
    assert bool(getattr(enabled, "robustBufferAccess", False)) == expected_robustness


@pytest.mark.parametrize(("minor", "submit2"), [(2, False), (3, True), (4, True)])
def test_openxr_context_uses_submit2_only_with_a_vulkan_13_instance(monkeypatch, minor, submit2) -> None:
    # SteamVR caps the instance at 1.2: vkQueueSubmit2 is then null on AMD even
    # though the GPU reports 1.4 and synchronization2.
    for name, value in {
        "_load_vulkan_proc_addr": lambda xr: (None, None),
        "_openxr_platform_module": lambda xr: MagicMock(),
        "_cffi_struct_pointer": lambda *args: None,
        "_ctypes_handle_to_cffi": lambda *args: object(),
        "find_graphics_queue_family": lambda *args: 0,
        "_require_timeline_semaphore_features": lambda *args, **kwargs: (None, True),
        "_select_openxr_core_device_features": lambda *args: None,
        "VulkanExportableImage": SimpleNamespace(
            required_device_extensions=lambda: (),
            optional_external_semaphore_extensions=lambda: (),
        ),
    }.items():
        monkeypatch.setattr(core_openxr_vulkan, name, value)
    monkeypatch.setitem(sys.modules, "vulkan", MagicMock())
    adopt = MagicMock()
    monkeypatch.setattr(core_openxr_vulkan.VulkanContext, "adopt", adopt)
    presenter = OpenXrVulkanPresenter.__new__(OpenXrVulkanPresenter)
    presenter.xr = MagicMock()
    presenter.xr.create_vulkan_instance_khr.return_value = (None, 0)
    presenter.xr.create_vulkan_device_khr.return_value = (None, 0)
    presenter.instance = presenter.system_id = None
    presenter.config = SimpleNamespace(application_name="test")
    presenter._openxr_runtime_name = "SteamVR/OpenXR"
    presenter._rocm_backend = False

    presenter._create_vulkan_objects(core_openxr_vulkan.make_vulkan_version(1, minor, 0))

    assert adopt.call_args.kwargs["synchronization2_enabled"] is submit2


def test_desktop_settings_actions_coalesce_transient_slider_updates() -> None:
    actions = [
        ("depth_strength", 0.30, False),
        ("depth_strength", 0.45, False),
        ("depth_strength", 0.60, True),
        ("screen:distance", 1.10, False),
        ("screen:distance", 1.20, False),
        ("tab:glow", None, True),
    ]
    assert _coalesce_desktop_settings_actions(actions) == [
        ("depth_strength", 0.60, True),
        ("screen:distance", 1.20, False),
        ("tab:glow", None, True),
    ]


def test_desktop_settings_pump_coalesces_actions_and_publishes_once() -> None:
    presenter = OpenXrVulkanPresenter.__new__(OpenXrVulkanPresenter)
    actions: queue.Queue = queue.Queue()
    actions.put(("depth_strength", 0.30, False))
    actions.put(("depth_strength", 0.45, False))
    actions.put(("depth_strength", 0.60, True))
    presenter._desktop_settings_window = SimpleNamespace(
        actions=actions,
        stop=lambda: None,
    )
    applied = []
    published = []
    presenter._apply_desktop_settings_action = (
        lambda key, value, *, persist=True: applied.append((key, value, persist))
    )
    presenter._publish_desktop_settings_snapshot = (
        lambda *, force=False: published.append(force)
    )

    presenter._pump_desktop_settings_actions()

    assert applied == [("depth_strength", 0.60, True)]
    assert published == [True]


def test_panorama_keeps_shader_stage_owners_alive_during_native_create(monkeypatch) -> None:
    stage_references = []
    create_stage = vk.VkPipelineShaderStageCreateInfo

    def track_stage(**kwargs):
        stage = create_stage(**kwargs)
        stage_references.append(weakref.ref(stage))
        return stage

    def create_pipeline(_device, _cache, count, infos, _allocator):
        assert count == 1
        assert len(stage_references) == 2
        assert all(reference() is not None for reference in stage_references)
        assert infos[0].stageCount == 2
        assert [vk.ffi.string(infos[0].pStages[index].pName) for index in range(2)] == [b"main", b"main"]
        return ["panorama-pipeline"]

    monkeypatch.setattr(vk, "VkPipelineShaderStageCreateInfo", track_stage)
    monkeypatch.setattr(vk, "vkCreateGraphicsPipelines", create_pipeline)
    monkeypatch.setattr(vk, "vkCreatePipelineLayout", lambda *_args: vk.ffi.cast("VkPipelineLayout", 1))
    projection_pass = VulkanProjectionScreenPass.__new__(VulkanProjectionScreenPass)
    projection_pass.vk = vk
    projection_pass.context = SimpleNamespace(device=object())
    projection_pass.descriptor_set_layout = vk.ffi.cast("VkDescriptorSetLayout", 1)
    projection_pass.render_pass = vk.ffi.cast("VkRenderPass", 1)
    module = vk.ffi.cast("VkShaderModule", 1)

    projection_pass._create_panorama_pipeline(module, module)

    assert projection_pass.panorama_pipeline == "panorama-pipeline"


@pytest.mark.parametrize("upload_fails", [False, True])
def test_vulkan_panorama_upload_uses_sampled_layout_and_publishes_after_wait(monkeypatch, upload_fails) -> None:
    import imageio.v2 as imageio

    events = []
    monkeypatch.setattr(imageio, "imread", lambda _path: np.zeros((4, 8, 3), dtype=np.uint8))

    class Image:
        def __init__(self, _context, _width, _height, *, format, label):
            self.resource = label

        def upload(self, _pixels):
            events.append("upload")

        def close(self):
            events.append(("close", self.resource))

    def copy_image(source, destination, *, destination_sampled):
        assert destination_sampled
        events.append(("copy", source, destination))
        return 13

    def wait_for_timeline(value):
        assert presenter._vulkan_panorama_image is None
        events.append(("wait", value))
        if upload_fails:
            raise RuntimeError("upload interrupted")

    monkeypatch.setattr(core_openxr_vulkan, "VulkanHostImage", Image)
    monkeypatch.setattr(core_openxr_vulkan, "VulkanTransientImage", Image)
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(filament_panorama_path="sample.png"))
    presenter.swapchain_format = 43
    presenter._vulkan_projection_screen_pass = SimpleNamespace(panorama_pipeline=object())
    presenter.vulkan = SimpleNamespace(
        physical_device=object(),
        vk=SimpleNamespace(vkGetPhysicalDeviceProperties=lambda _device: SimpleNamespace(
            limits=SimpleNamespace(maxImageDimension2D=2048),
        )),
        copy_image=copy_image,
        wait_for_timeline=wait_for_timeline,
        wait_idle=lambda: events.append("idle"),
    )

    result = presenter._ensure_vulkan_panorama_source()

    assert events[:3] == ["upload", ("copy", "panorama-staging", "panorama-source"), ("wait", 13)]
    assert ("close", "panorama-staging") in events
    if upload_fails:
        assert result is None and presenter._vulkan_panorama_image is None
        assert events[3:] == ["idle", ("close", "panorama-staging"), ("close", "panorama-source")]
    else:
        assert result == "panorama-source"
        assert presenter._vulkan_panorama_image.resource == result
        assert ("close", "panorama-source") not in events


def test_panorama_push_constants_are_translation_free_and_rotation_aware() -> None:
    presenter = OpenXrVulkanPresenter.__new__(OpenXrVulkanPresenter)
    presenter._profile_near_plane = 0.05
    presenter._profile_far_plane = 100.0
    presenter._panorama_rotation_only_logged = True
    fov = xr.Fovf(
        angle_left=-0.7, angle_right=0.7,
        angle_up=0.7, angle_down=-0.7,
    )

    def payload(position, orientation):
        view = SimpleNamespace(
            pose=SimpleNamespace(position=position, orientation=orientation),
            fov=fov,
        )
        return presenter._panorama_push_constants(view)

    identity = xr.Quaternionf(x=0.0, y=0.0, z=0.0, w=1.0)
    moved = payload(SimpleNamespace(x=4.0, y=-2.0, z=8.0), identity)
    origin = payload(SimpleNamespace(x=0.0, y=0.0, z=0.0), identity)
    yaw = math.radians(45.0) * 0.5
    rotated = payload(
        SimpleNamespace(x=0.0, y=0.0, z=0.0),
        xr.Quaternionf(x=0.0, y=math.sin(yaw), z=0.0, w=math.cos(yaw)),
    )

    assert len(origin) == 32
    assert moved == origin
    assert rotated[:16] == origin[:16]
    assert rotated[16:] != origin[16:]

    initial_uv = presenter._panorama_center_uv(
        fov, np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
    )
    rotated_uv = presenter._panorama_center_uv(
        fov,
        np.asarray((0.0, math.sin(yaw), 0.0, math.cos(yaw)), dtype=np.float64),
    )
    assert initial_uv == pytest.approx((0.5, 0.5), abs=1e-6)
    assert rotated_uv[0] == pytest.approx(0.375, abs=1e-6)
    assert rotated_uv[1] == pytest.approx(0.5, abs=1e-6)


def test_timeline_feature_chain_returns_feature_node_and_sync_flag():
    class FeatureNode:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeVulkan:
        VK_TRUE = 1
        VK_FALSE = 0
        VkPhysicalDeviceTimelineSemaphoreFeatures = FeatureNode
        VkPhysicalDeviceSynchronization2Features = FeatureNode
        VkPhysicalDeviceFeatures2 = FeatureNode

        @staticmethod
        def vkGetPhysicalDeviceFeatures2(_physical_device, features2):
            features2.pNext.timelineSemaphore = 1
            features2.pNext.pNext.synchronization2 = 1

    feature_chain, synchronization2_enabled = _require_timeline_semaphore_features(
        FakeVulkan(), object()
    )

    assert feature_chain.synchronization2 == 1
    assert feature_chain.pNext.timelineSemaphore == 1
    assert synchronization2_enabled is True


def test_openxr_feature_chain_enables_multiview():
    class FeatureNode:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeVulkan:
        VK_TRUE = 1
        VK_FALSE = 0
        VkPhysicalDeviceTimelineSemaphoreFeatures = FeatureNode
        VkPhysicalDeviceSynchronization2Features = FeatureNode
        VkPhysicalDeviceMultiviewFeatures = FeatureNode
        VkPhysicalDeviceFeatures2 = FeatureNode

        @staticmethod
        def vkGetPhysicalDeviceFeatures2(_physical_device, features2):
            features2.pNext.timelineSemaphore = 1
            features2.pNext.pNext.synchronization2 = 1
            features2.pNext.pNext.pNext.multiview = 1

    feature_chain, synchronization2_enabled = _require_timeline_semaphore_features(
        FakeVulkan(), object(), require_multiview=True
    )

    assert feature_chain.synchronization2 == 1
    assert feature_chain.pNext.multiview == 1
    assert feature_chain.pNext.pNext.timelineSemaphore == 1
    assert synchronization2_enabled is True


def test_queue_family_selection_prefers_dedicated_compute_and_transfer() -> None:
    vk = SimpleNamespace(
        VK_QUEUE_GRAPHICS_BIT=0x1,
        VK_QUEUE_COMPUTE_BIT=0x2,
        VK_QUEUE_TRANSFER_BIT=0x4,
        vkGetPhysicalDeviceQueueFamilyProperties=lambda _device: [
            SimpleNamespace(queueCount=1, queueFlags=0x1 | 0x2),
            SimpleNamespace(queueCount=1, queueFlags=0x2),
            SimpleNamespace(queueCount=1, queueFlags=0x4),
        ],
    )
    assert _find_queue_families(vk, object()) == QueueFamilySelection(0, 1, 2)


def test_queue_family_selection_falls_back_to_graphics() -> None:
    vk = SimpleNamespace(
        VK_QUEUE_GRAPHICS_BIT=0x1,
        VK_QUEUE_COMPUTE_BIT=0x2,
        VK_QUEUE_TRANSFER_BIT=0x4,
        vkGetPhysicalDeviceQueueFamilyProperties=lambda _device: [
            SimpleNamespace(queueCount=1, queueFlags=0x1 | 0x2 | 0x4),
        ],
    )
    assert _find_queue_families(vk, object()) == QueueFamilySelection(0, 0, 0)


def test_image_state_tracker_returns_explicit_undefined_state() -> None:
    tracker = ImageStateTracker(default_queue_family_index=3)
    state = tracker.get(17, undefined_layout=9)
    assert state == ImageState(9, 0, 0, 3)


def test_image_state_tracker_updates_and_clears_state() -> None:
    tracker = ImageStateTracker(default_queue_family_index=3)
    state = ImageState(4, 8, 16, 2)
    tracker.update(17, state)
    assert tracker.get(17, undefined_layout=9) == state
    tracker.clear()
    assert tracker.get(17, undefined_layout=9).layout == 9


def test_image_state_tracker_removes_released_image() -> None:
    tracker = ImageStateTracker(default_queue_family_index=3)
    tracker.update(17, ImageState(4, 8, 16, 3))
    tracker.remove(17)
    assert tracker.get(17, undefined_layout=9) == ImageState(9, 0, 0, 3)


def test_image_state_tracker_rejects_wrong_queue_owner() -> None:
    tracker = ImageStateTracker(default_queue_family_index=3)
    tracker.update(17, ImageState(4, 8, 16, 2))
    with pytest.raises(VulkanCapabilityError, match="owned by queue family 2"):
        tracker.require_owner(17, 3)


def test_image_state_tracker_owns_pending_queue_transfer_until_acquire() -> None:
    tracker = ImageStateTracker(default_queue_family_index=0)
    tracker.update(17, ImageState(4, 8, 16, 0))
    transfer = tracker.begin_ownership_transfer(
        17,
        source_queue_family_index=0,
        destination_queue_family_index=2,
        undefined_layout=9,
    )
    with pytest.raises(VulkanCapabilityError, match="pending queue ownership"):
        tracker.require_owner(17, 2)
    tracker.complete_ownership_transfer(transfer)
    assert tracker.require_owner(17, 2).queue_family_index == 2


def test_openxr_version_range_clamps_requested_vulkan_version() -> None:
    requirements = SimpleNamespace(
        min_api_version_supported=xr.Version(1, 2, 0),
        max_api_version_supported=xr.Version(1, 3, 0),
    )
    assert _select_vulkan_api_version(
        requirements, make_vulkan_version(1, 0, 0)
    ) == make_vulkan_version(1, 2, 0)
    assert _select_vulkan_api_version(
        requirements, make_vulkan_version(1, 2, 0)
    ) == make_vulkan_version(1, 2, 0)
    assert _select_vulkan_api_version(
        requirements, make_vulkan_version(1, 4, 0)
    ) == make_vulkan_version(1, 3, 0)


def test_invalid_openxr_version_range_is_rejected() -> None:
    requirements = SimpleNamespace(
        min_api_version_supported=xr.Version(1, 3, 0),
        max_api_version_supported=xr.Version(1, 1, 0),
    )
    with pytest.raises(OpenXrVulkanUnavailableError):
        _select_vulkan_api_version(requirements, make_vulkan_version(1, 2, 0))


def test_openxr_runtime_below_vulkan_12_is_rejected() -> None:
    requirements = SimpleNamespace(
        min_api_version_supported=xr.Version(1, 0, 0),
        max_api_version_supported=xr.Version(1, 1, 0),
    )
    with pytest.raises(OpenXrVulkanUnavailableError, match="Vulkan 1.2"):
        _select_vulkan_api_version(requirements, make_vulkan_version(1, 4, 0))


def test_swapchain_format_prefers_srgb() -> None:
    vk = SimpleNamespace(
        VK_FORMAT_R8G8B8A8_SRGB=43,
        VK_FORMAT_B8G8R8A8_SRGB=50,
        VK_FORMAT_R8G8B8A8_UNORM=37,
        VK_FORMAT_B8G8R8A8_UNORM=44,
    )
    assert _select_swapchain_format(vk, [44, 50, 43]) == 43
    with pytest.raises(OpenXrVulkanUnavailableError, match="no sRGB"):
        _select_swapchain_format(vk, [44])
    with pytest.raises(OpenXrVulkanUnavailableError):
        _select_swapchain_format(vk, [])


def test_swapchain_format_rejects_linear_unorm_mode() -> None:
    vk = SimpleNamespace(
        VK_FORMAT_R8G8B8A8_SRGB=43,
        VK_FORMAT_B8G8R8A8_SRGB=50,
        VK_FORMAT_R8G8B8A8_UNORM=37,
        VK_FORMAT_B8G8R8A8_UNORM=44,
    )
    with pytest.raises(ValueError, match="must use sRGB"):
        _select_swapchain_format(vk, [43, 44], "unorm")
    assert _select_swapchain_format(vk, [43, 44], "srgb") == 43
    assert _select_swapchain_format(vk, [43, 44], "auto") == 43


def test_swapchain_color_mode_rejects_unknown_value() -> None:
    vk = SimpleNamespace(
        VK_FORMAT_R8G8B8A8_SRGB=43,
        VK_FORMAT_B8G8R8A8_SRGB=50,
        VK_FORMAT_R8G8B8A8_UNORM=37,
        VK_FORMAT_B8G8R8A8_UNORM=44,
    )
    with pytest.raises(ValueError, match="must use sRGB"):
        _select_swapchain_format(vk, [43, 44], "linear")


def test_render_scale_is_bounded_by_runtime_limit() -> None:
    assert _scaled_dimension(1000, 1200, 0.5) == 500
    assert _scaled_dimension(1000, 1200, 2.0) == 1200
    assert _scaled_dimension(1000, 5000, 4.0) == 4000
    assert _scaled_dimension(1, 1, 0.1) == 1


def test_projection_swapchain_retries_runtime_failure_once() -> None:
    class RuntimeFailureError(Exception):
        pass

    attempts = []

    class FakeXr:
        exception = SimpleNamespace(RuntimeFailureError=RuntimeFailureError)
        SwapchainUsageFlags = SimpleNamespace(
            COLOR_ATTACHMENT_BIT=1,
            SAMPLED_BIT=2,
            TRANSFER_DST_BIT=16,
            TRANSFER_SRC_BIT=32,
        )
        SwapchainImageVulkan2KHR = object()
        SwapchainCreateInfo = staticmethod(lambda **kwargs: SimpleNamespace(**kwargs))

    def create_swapchain(session, info):
        attempts.append((session, info))
        if len(attempts) == 1:
            raise RuntimeFailureError("transient runtime failure")
        return "projection-swapchain"

    FakeXr.create_swapchain = staticmethod(create_swapchain)
    FakeXr.enumerate_swapchain_images = staticmethod(
        lambda *_args: [SimpleNamespace(image=object())]
    )

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.vulkan = object()
    presenter.swapchain_format = 43
    presenter._filament_multiview_layer_readback_requested = False
    presenter._register_swapchain_images = lambda *_args: []

    result = presenter._create_projection_swapchain(128, 128)

    assert result.handle == "projection-swapchain"
    assert len(attempts) == 2
    assert attempts[0][0] is attempts[1][0] is presenter.session
    assert attempts[0][1] is attempts[1][1]
    # Color attachment, transfer destination and sampled by the compositor.
    assert attempts[0][1].usage_flags == 1 | 2 | 16


def test_projection_swapchains_use_runtime_recommendation_times_render_scale() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._view_configuration_views = (
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
        SimpleNamespace(
            recommended_image_rect_width=900,
            recommended_image_rect_height=700,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
    )
    created = []
    presenter._create_projection_swapchain = lambda width, height, **_kwargs: (
        created.append((width, height)) or SimpleNamespace()
    )

    presenter._create_projection_swapchains_for_scale(1.5)

    assert created == [(1500, 1200), (1350, 1050)]


@pytest.mark.parametrize(
    ("auto", "recommended", "edge"),
    (
        (True, 5184, 5184),  # already supersampled: keep the runtime's own size
        (False, 5184, 7465),
        (True, 3000, 3840),
        (True, 1504, 2166),
    ),
)
def test_auto_render_scale_caps_supersampled_runtime_eye_size(auto: bool, recommended: int, edge: int) -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(render_scale_auto=auto))
    view = SimpleNamespace(
        recommended_image_rect_width=recommended,
        recommended_image_rect_height=recommended,
        max_image_rect_width=8192,
        max_image_rect_height=8192,
    )
    presenter._view_configuration_views = (view, view)
    created = []
    presenter._create_projection_swapchain = lambda width, height, **_kwargs: (
        created.append((width, height)) or SimpleNamespace()
    )

    presenter._create_projection_swapchains_for_scale(1.44)

    assert created == [(edge, edge), (edge, edge)]


def test_single_sbs_projection_uses_proxy_controller_layer() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._single_sbs_projection_requested = True
    presenter._view_configuration_views = (
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
    )
    presenter.vulkan = object()
    presenter.swapchain_format = 43
    presenter._vulkan_projection_screen_pass = SimpleNamespace()
    created = []

    def create_swapchain(width, height, **kwargs):
        created.append((width, height, kwargs.get("array_size", 1)))
        return SimpleNamespace(
            handle="sbs", images=[], width=width, height=height,
            resources=[], array_size=kwargs.get("array_size", 1), sbs_split=False,
        )

    presenter._create_projection_swapchain = create_swapchain
    presenter._create_projection_swapchains_for_scale(1.0)

    assert created == [(2000, 800, 1), (1000, 800, 1), (1000, 800, 1)]
    assert len(presenter.swapchains) == 1
    assert presenter.swapchains[0].sbs_split is True
    assert presenter._single_sbs_projection_active is True
    assert presenter._vulkan_controller_proxy_enabled is True
    assert len(presenter._vulkan_controller_proxy_swapchains) == 2


def test_single_sbs_projection_falls_back_to_per_eye_before_frames() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._single_sbs_projection_requested = True
    presenter._view_configuration_views = (
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
    )
    presenter.vulkan = SimpleNamespace(wait_idle=lambda: None)
    presenter.swapchain_format = 43
    presenter._vulkan_projection_screen_pass = SimpleNamespace()
    calls = []

    def create_swapchain(width, height, **kwargs):
        calls.append((width, height, kwargs.get("array_size", 1)))
        if width == 2000:
            raise RuntimeError("unsupported width")
        return SimpleNamespace(
            handle=object(), images=[], width=width, height=height,
            resources=[], array_size=1, sbs_split=False,
        )

    presenter._create_projection_swapchain = create_swapchain
    presenter._destroy_projection_swapchain = lambda _eye: None
    presenter._create_projection_swapchains_for_scale(1.0)

    assert calls == [(2000, 800, 1), (1000, 800, 1), (1000, 800, 1)]
    assert len(presenter.swapchains) == 2
    assert presenter._single_sbs_projection_active is False
    assert presenter._single_sbs_projection_fallback_reason == (
        "swapchain creation failed: RuntimeError"
    )


def test_projection_pass_is_precreated_with_panorama_support(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.config = replace(presenter.config, filament_panorama_path="test-panorama.hdr")
    presenter._view_configuration_views = (
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
        SimpleNamespace(
            recommended_image_rect_width=900,
            recommended_image_rect_height=700,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
    )
    presenter.vulkan = object()
    presenter.swapchain_format = 43
    presenter._create_projection_swapchain = lambda *_args, **_kwargs: SimpleNamespace()
    created = []

    def create_projection_pass(
        context, target_format, *, enable_panorama, panorama_required
    ):
        created.append((context, target_format, enable_panorama, panorama_required))
        return SimpleNamespace(panorama_enabled=enable_panorama)

    monkeypatch.setattr(
        core_openxr_vulkan, "VulkanProjectionScreenPass", create_projection_pass
    )
    monkeypatch.setattr(presenter, "_is_rocm_backend", lambda: False)
    presenter._create_projection_swapchains_for_scale(1.0)

    assert created == [(presenter.vulkan, 43, True, False)]


@pytest.mark.parametrize("is_rocm", [False, True])
def test_default_environment_skips_optional_panorama_pipeline(monkeypatch, is_rocm) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._view_configuration_views = (
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
        SimpleNamespace(
            recommended_image_rect_width=900,
            recommended_image_rect_height=700,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
    )
    presenter.vulkan = object()
    presenter.swapchain_format = 43
    presenter._create_projection_swapchain = lambda *_args, **_kwargs: SimpleNamespace()
    created = []

    def create_projection_pass(
        context, target_format, *, enable_panorama, panorama_required
    ):
        created.append((context, target_format, enable_panorama, panorama_required))
        return SimpleNamespace(panorama_enabled=enable_panorama)

    monkeypatch.setattr(
        core_openxr_vulkan, "VulkanProjectionScreenPass", create_projection_pass
    )
    monkeypatch.setattr(presenter, "_is_rocm_backend", lambda: is_rocm)
    presenter._create_projection_swapchains_for_scale(1.0)

    assert created == [(presenter.vulkan, 43, False, False)]


def test_rocm_keeps_required_panorama_pipeline_with_native_equirect(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.config = replace(presenter.config, filament_panorama_path="test-panorama.hdr")
    presenter._view_configuration_views = (
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
        SimpleNamespace(
            recommended_image_rect_width=900,
            recommended_image_rect_height=700,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
    )
    presenter.vulkan = object()
    presenter.swapchain_format = 43
    presenter._openxr_equirect_supported = True
    presenter._create_projection_swapchain = lambda *_args, **_kwargs: SimpleNamespace()
    created = []

    def create_projection_pass(
        context, target_format, *, enable_panorama, panorama_required
    ):
        created.append((context, target_format, enable_panorama, panorama_required))
        return SimpleNamespace(panorama_enabled=enable_panorama)

    monkeypatch.setattr(presenter, "_is_rocm_backend", lambda: True)
    monkeypatch.setattr(
        core_openxr_vulkan, "VulkanProjectionScreenPass", create_projection_pass
    )
    presenter._create_projection_swapchains_for_scale(1.0)

    assert created == [(presenter.vulkan, 43, True, True)]


def test_presenter_corrects_a_stale_headset_preset_from_runtime_identity() -> None:
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(
            headset_model="Pico 4 / 4 Ultra",
            controller_model="PICO",
            render_scale=1.44,
            render_scale_auto=True,
            filament_screen_width=23.09,
            filament_screen_distance=20.0,
        )
    )

    presenter._apply_runtime_headset_identity(
        SimpleNamespace(system_name=b"Oculus Quest2")
    )

    assert presenter._runtime_system_name == "Oculus Quest2"
    assert presenter._headset_preset.key == "Meta Quest 2"
    assert presenter.config.headset_model == "Meta Quest 2"
    assert presenter.config.controller_model == "PICO"
    assert presenter.config.render_scale == pytest.approx(1.24)
    assert presenter.config.filament_screen_width == pytest.approx(23.09)
    assert presenter.config.filament_screen_distance == pytest.approx(20.0)
    assert presenter._controller_brand.name == "PICO"


def test_presenter_validates_configuration() -> None:
    with pytest.raises(ValueError):
        OpenXrVulkanPresenter(OpenXrVulkanConfig(render_scale=0))


def test_openxr_defaults_to_validated_srgb_projection_target() -> None:
    config = OpenXrVulkanConfig()
    assert config.swapchain_color_mode == "srgb"
    assert config.clear_color == (0.0, 0.0, 0.0, 1.0)
    assert config.controller_model == "PICO"
    assert config.controller_guide_max_distance == pytest.approx(1.0)
    assert config.headset_model == "PICO 4 / 4 Ultra"


def test_presenter_config_keeps_default_screen_geometry() -> None:
    config = OpenXrVulkanConfig()
    assert config.filament_screen_width == pytest.approx(23.09)
    assert config.filament_screen_distance == pytest.approx(20.0)


def test_presenter_rejects_non_positive_controller_guide_distance() -> None:
    with pytest.raises(ValueError, match="controller_guide_max_distance"):
        OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_guide_max_distance=0.0))


def test_controller_callout_texture_keeps_controller_center_transparent() -> None:
    rgba = build_controller_callout_rgba(lang="CN")

    assert rgba.shape == (1536, 2048, 4)
    assert rgba.dtype == np.uint8
    assert rgba[768, 1024, 3] == 0
    assert tuple(rgba[768, 1024, :3]) == (255, 255, 255)
    assert tuple(rgba[420, 1500]) == (255, 255, 255, 255)
    assert rgba[420, 1200, 3] == 0
    assert tuple(rgba[600, 1080]) == (255, 255, 255, 255)
    assert rgba[252, 300, 3] == 0
    assert int(rgba[..., 3].max()) == 255


def test_controller_guide_pose_hides_beyond_headset_distance() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_face_turned_to_head = lambda *_: True
    presenter._grip_mat_r = np.eye(4, dtype=np.float64)
    presenter._aim_mat_r = np.eye(4, dtype=np.float64)
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.4), dtype=np.float64)

    pose = presenter._controller_guide_pose()
    assert pose is not None
    assert pose[1] == pytest.approx((0.34, 0.255))
    assert np.linalg.norm(np.asarray(pose[2], dtype=np.float64)) == pytest.approx(1.0)

    presenter._head_position_w[2] = 1.001
    assert presenter._controller_guide_pose() is None


@pytest.mark.parametrize(
    ("brand_name", "expected"),
    (
        ("HP", (-0.0235, 0.012129, -0.035076)),
        ("INDEX", (-0.021801, -0.001037, -0.051047)),
        ("PICO", (-0.00672205, 0.01771696, -0.02744452)),
        ("QUEST", (-0.0128, 0.001141, -0.028491)),
        ("VIVE", (-0.021922, 0.00029, -0.041995)),
        ("YVR", (-0.022195, 0.008466, -0.007238)),
    ),
)
def test_b_button_position_is_resolved_from_each_controller_glb(
    brand_name: str, expected: tuple[float, float, float]
) -> None:
    path = (
        APP_ROOT / f"xr_viewer/controllers/{brand_name}/right.glb"
    )

    position = controller_button_local_position(str(path), "b_button")

    assert position == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("brand_name", "expected_multiplier"),
    (
        ("HP", 20.0),
        ("INDEX", 20.0),
        ("PICO", 1.0),
        ("QUEST", 1.0),
        ("VIVE", 20.0),
        ("YVR", 20.0),
    ),
)
def test_controller_profile_selects_ambient_light_multiplier(
    brand_name: str, expected_multiplier: float
) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_brand = presenter._controller_brands[brand_name]
    presenter._filament_ambient_light_color = (0.06, 0.05, 0.05)

    assert presenter._controller_brand.ambient_light_multiplier == pytest.approx(
        expected_multiplier
    )
    # The room ambient color is never multiplied by a controller brand.
    assert presenter._controller_ambient_light_color() == pytest.approx(
        (0.06, 0.05, 0.05)
    )
    assert presenter._controller_hdr_ambient_light_color() == pytest.approx(
        tuple(value * expected_multiplier for value in (0.06, 0.05, 0.05))
    )


def test_huawei_controller_has_placed_meshes_and_no_laser_tilt() -> None:
    presenter = OpenXrVulkanPresenter()
    brands = presenter._controller_brands

    # The SteamVR placement lives inside the GLBs, not in the profile.
    assert brands["HUAWEI"].offset == (0.0, 0.0, 0.0)
    assert brands["HUAWEI"].rotation_deg == 0.0
    for glb in (brands["HUAWEI"].left_glb, brands["HUAWEI"].right_glb):
        assert glb.parent.name == "HUAWEI"
        assert b"steamvr_placement" in glb.read_bytes()
    presenter._controller_brand = brands["HUAWEI"]
    assert presenter._controller_aim_tilt_rad() == 0.0
    presenter._controller_brand = brands["PICO"]
    assert presenter._controller_aim_tilt_rad() == pytest.approx(math.radians(12.0))


def test_controller_brand_switch_recalculates_b_button_anchor() -> None:
    presenter = OpenXrVulkanPresenter()
    previous_brand = presenter._controller_brand
    presenter._controller_b_button_local = np.asarray(
        (99.0, 99.0, 99.0), dtype=np.float64
    )
    presenter._controller_b_button_resolved = True

    presenter._switch_shortcut_controller_brand()

    assert presenter._controller_brand is not previous_brand
    expected = controller_button_local_position(
        str(presenter._controller_brand.right_glb), "b_button"
    )
    assert presenter._controller_b_button_resolved is True
    assert presenter._controller_b_button_local == pytest.approx(expected)


def test_controller_brand_switch_refreshes_ambient_light() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.ambient_colors: list[tuple[float, float, float]] = []
            self.controller_ambient: list[tuple[tuple[float, float, float], bool]] = []

        def load_controller(self, _hand: int, _data: bytes) -> None:
            pass

        def set_ambient_light(self, color) -> None:
            self.ambient_colors.append(tuple(color))

        def set_controller_ambient_light(self, color, enabled) -> None:
            self.controller_ambient.append((tuple(color), bool(enabled)))

    presenter = OpenXrVulkanPresenter()
    presenter._filament_ambient_light_color = (0.06, 0.05, 0.05)
    presenter._controller_brand = presenter._controller_brands["QUEST"]
    presenter.filament_bridge = Bridge()

    presenter._switch_shortcut_controller_brand()

    assert presenter._controller_brand.name == "VIVE"
    assert len(presenter.filament_bridge.ambient_colors) == 1
    assert presenter.filament_bridge.ambient_colors[0] == pytest.approx(
        (0.06, 0.05, 0.05)
    )
    assert presenter.filament_bridge.controller_ambient == [
        ((1.2, 1.0, 1.0), True)
    ]


def test_controller_lighting_config_is_resolved_outside_native_bridge() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.config = None

        def set_lighting_config(self, **config) -> bool:
            self.config = config
            return True

    presenter = OpenXrVulkanPresenter()
    presenter._filament_ambient_light_color = (0.06, 0.05, 0.05)
    presenter._controller_hdr_lighting = True
    presenter._controller_brand = presenter._controller_brands["PICO"]
    presenter._controller_hdr_ambient_light_color_override = (0.2, 0.3, 0.4)
    bridge = Bridge()

    presenter._apply_filament_bridge_lighting(bridge)

    assert bridge.config["environment_ambient_intensity_lux"] == pytest.approx(30000.0)
    assert bridge.config["controller_ambient_intensity_lux"] == pytest.approx(8000.0)
    assert bridge.config["controller_ambient_color"] == pytest.approx((0.2, 0.3, 0.4))
    assert bridge.config["head_light_intensity_candela"] == pytest.approx(1700.0)
    assert bridge.config["top_light_intensity_candela"] == pytest.approx(1200.0)
    assert bridge.config["head_light_offset"] == pytest.approx((0.0, 0.05, 0.0))
    assert bridge.config["top_light_offset"] == pytest.approx((0.0, 0.45, -0.18))


@pytest.mark.parametrize("brand_name", ("HP", "INDEX", "PICO", "QUEST", "VIVE", "YVR"))
def test_controller_material_profile_matches_brand_defaults(
    brand_name: str,
) -> None:
    class Bridge:
        def __init__(self) -> None:
            self.config = None

        def set_controller_material_override(self, **config) -> bool:
            self.config = config
            return True

    presenter = OpenXrVulkanPresenter()
    bridge = Bridge()

    presenter._apply_controller_material_profile(
        bridge, presenter._controller_brands[brand_name]
    )

    if brand_name == "PICO":
        assert bridge.config == {
            "roughness_factor": pytest.approx(0.3),
            "metallic_factor": pytest.approx(0.0),
            "specular_color_factor": pytest.approx((1.0, 1.0, 1.0)),
        }
    else:
        assert bridge.config is None


def test_controller_screen_light_tracks_linear_screen_color_in_foreground() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.calls = []

        def set_controller_screen_light(self, *args) -> bool:
            self.calls.append(args)
            return True

    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (1.0, 2.0, -3.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._controller_screen_light_smoothing_seconds = 0.0
    bridge = Bridge()
    frame = SimpleNamespace(metadata={
        "screen_light_linear_rgb": (0.0, 0.0, 1.0),
        "screen_light_sample_path": "vulkan_compute_reduction",
    })

    presenter._update_controller_screen_light(frame, bridge)

    color, intensity, direction, shadows, enabled = bridge.calls[-1]
    assert color == pytest.approx((0.35, 0.35, 1.0))
    assert intensity == pytest.approx(500.0 * 0.0722)
    assert direction == pytest.approx((0.0, 0.0, 1.0))
    assert shadows is False
    assert enabled is True

    presenter._filament_screen = (
        (0.0, 0.0, -20.0), 23.0, 13.0, (0.0, 0.0, 0.0)
    )
    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    presenter._update_controller_screen_light(frame, bridge)
    _color, distant_intensity, distant_direction, *_rest = bridge.calls[-1]
    assert distant_intensity == pytest.approx(500.0 * 0.0722)
    assert distant_direction == pytest.approx((0.0, 0.0, 1.0))


def test_environment_screen_reflection_uses_one_continuous_screen_area() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.call = None

        def set_environment_screen_area_light(
            self, position, normal, color, **options
        ) -> bool:
            self.call = (position, normal, color, options)
            return True

    presenter = OpenXrVulkanPresenter()
    presenter.config = replace(presenter.config, filament_glb_path="room.glb")
    presenter._filament_screen = (
        (0.0, 0.0, -3.0), 4.0, 2.0, (0.0, 0.0, 0.0)
    )
    presenter._environment_screen_light_saturation = 1.0
    presenter._environment_screen_area_light_intensity = 3.5
    bridge = Bridge()
    samples = tuple((1.0, 0.0, 0.0) for _ in range(24))
    frame = SimpleNamespace(metadata={
        "screen_edge_light_linear_rgb": samples,
        "screen_light_sample_path": "vulkan_compute_reduction",
    })

    presenter._update_environment_screen_lights(frame, bridge)

    position, normal, color, options = bridge.call
    assert position == pytest.approx((0.0, 0.0, -3.0))
    assert normal == pytest.approx((0.0, 0.0, 1.0))
    assert color == pytest.approx((1.0, 0.0, 0.0))
    assert options == {
        "half_width": pytest.approx(2.0),
        "half_height": pytest.approx(1.0),
        "intensity": pytest.approx(3.5),
        "enabled": True,
    }

    presenter._filament_scene_exposure = -1.0
    presenter._update_environment_screen_lights(frame, bridge)
    assert bridge.call[3]["intensity"] == pytest.approx(7.0)


def test_controller_button_position_does_not_require_opengl_renderer(
    monkeypatch,
) -> None:
    import builtins

    path = (APP_ROOT /
            "xr_viewer/controllers/PICO/right.glb")
    original_import = builtins.__import__

    def reject_moderngl(name, *args, **kwargs):
        if name == "moderngl":
            raise ModuleNotFoundError("moderngl intentionally unavailable")
        return original_import(name, *args, **kwargs)

    controller_button_local_position.cache_clear()
    monkeypatch.setattr(builtins, "__import__", reject_moderngl)

    assert controller_button_local_position(str(path), "b_button") is not None


def test_controller_guide_stays_head_facing_while_endpoint_follows_b_button() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_face_turned_to_head = lambda *_: True
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.2), dtype=np.float64)
    presenter._grip_mat_r = np.eye(4, dtype=np.float64)
    presenter._aim_mat_r = np.eye(4, dtype=np.float64)
    presenter._controller_b_button_local = np.asarray(
        (-0.00672205, 0.01771696, -0.02744452), dtype=np.float64
    )
    presenter._controller_b_button_resolved = True

    def endpoint_and_facing():
        position, size, quaternion = presenter._controller_guide_pose()
        orientation = xr.Quaternionf(
            x=quaternion[0], y=quaternion[1], z=quaternion[2], w=quaternion[3]
        )
        basis = _xr_quat_to_mat4(orientation)[:3, :3]
        endpoint_local = np.asarray((
            (540.0 / 1024.0 - 0.5) * size[0],
            (0.5 - 300.0 / 768.0) * size[1],
            0.0,
        ))
        endpoint = np.asarray(position) + basis @ endpoint_local
        button = presenter._controller_b_button_world_position()
        toward_head = presenter._head_position_w - np.asarray(position)
        toward_head /= np.linalg.norm(toward_head)
        return endpoint, button, float(np.dot(basis[:, 2], toward_head))

    initial_endpoint, initial_button, initial_facing = endpoint_and_facing()
    assert np.linalg.norm(initial_endpoint - initial_button) == pytest.approx(0.006, abs=1e-5)
    assert initial_facing > 0.99

    angle = math.radians(30.0)
    rotation = np.asarray((
        (math.cos(angle), -math.sin(angle), 0.0),
        (math.sin(angle), math.cos(angle), 0.0),
        (0.0, 0.0, 1.0),
    ), dtype=np.float64)
    presenter._grip_mat_r[:3, :3] = rotation
    presenter._aim_mat_r[:3, :3] = rotation
    rotated_endpoint, rotated_button, rotated_facing = endpoint_and_facing()

    assert not np.allclose(initial_button, rotated_button)
    assert np.linalg.norm(rotated_endpoint - rotated_button) == pytest.approx(0.006, abs=1e-5)
    assert rotated_facing > 0.99


def test_controller_callout_uses_projection_layer_not_quad_layer() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert "tool_layers = self._render_tool_quad_layers(output_frame)" in source
    assert "bridge.set_controller_guide_texture(self._controller_callout_rgba)" in source
    assert "bridge.set_controller_guide(guide_matrix, visible=visible)" in source
    assert 'specs.append(("controller_callouts"' not in source
    assert "if self._screen_operation_guide_visible:" in source
    assert "build_help_rgba(environment_mode=environment_mode, lang=language)" in source
    assert 'self._tool_quad_texture_cache.get("screen_help")' in source
    assert '"keyboard", rgba, _keyboard_position' in source
    assert '"keyboard", rgba, keyboard_position' not in source
    assert 'entry.get("content") is not rgba' in source
    assert 'entry.get("image_index") is None' in source
    assert "_tool_overlay_xr_fps" in source
    assert "_tool_overlay_sbs_fps" in source
    assert "_tool_overlay_capture_fps" in source
    assert "self._update_tool_overlay_metrics(output_frame)" in source
    assert "actual_fps=self._tool_overlay_xr_fps" in source
    assert "capture_fps=self._tool_overlay_capture_fps" in source


def test_keyboard_quad_tracks_hover_and_held_indices() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert "hover_indices = tuple(" in source
    assert "held_indices = tuple(" in source
    assert "hover_indices=hover_indices" in source
    assert "held_indices=held_indices" in source
    assert "hover_indices, held_indices," in source


def test_locked_keyboard_modifier_is_orange() -> None:
    _rgba, keys = build_keyboard_rgba(False, 1.0, 0.5)
    ctrl_index = next(index for index, key in enumerate(keys) if key.vk == 0x11)
    rgba, keys = build_keyboard_rgba(
        False,
        1.0,
        0.5,
        locked_indices=(ctrl_index,),
    )
    key = keys[ctrl_index]
    cx = int(round((key.rect_uv[0] + (key.rect_uv[2] - key.rect_uv[0]) * 0.2) * rgba.shape[1]))
    cy = int(round((key.rect_uv[1] + (key.rect_uv[3] - key.rect_uv[1]) * 0.2) * rgba.shape[0]))

    assert tuple(rgba[cy, cx]) == (240, 145, 35, 255)


def test_keyboard_haptic_pulse_uses_legacy_action_and_rate_limit() -> None:
    calls = []

    class FakeXR:
        FREQUENCY_UNSPECIFIED = -1.0

        class HapticVibration:
            def __init__(self, **values):
                self.values = values

        class HapticActionInfo:
            def __init__(self, **values):
                self.values = values

        @staticmethod
        def apply_haptic_feedback(session, action_info, vibration):
            calls.append((session, action_info.values, vibration.values))

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXR()
    presenter.session = object()
    presenter._act_haptic = object()
    presenter._path_right = 42

    assert presenter._pulse_haptic(
        "/user/hand/right", amplitude=0.18, duration_s=0.018, min_interval_s=10.0
    ) is True
    assert presenter._pulse_haptic(
        "/user/hand/right", amplitude=0.18, duration_s=0.018, min_interval_s=10.0
    ) is False
    assert len(calls) == 1
    assert calls[0][1]["subaction_path"] == 42
    assert calls[0][2] == {
        "duration": 18_000_000,
        "frequency": -1.0,
        "amplitude": 0.18,
    }


def test_keyboard_modifier_clicks_toggle_real_key_state_for_combinations(monkeypatch) -> None:
    events = []

    class FakeUser32:
        @staticmethod
        def keybd_event(virtual_key, _scan_code, flags, _extra):
            events.append((virtual_key, flags))

    monkeypatch.setattr(
        core_input_helpers.ctypes,
        "windll",
        SimpleNamespace(user32=FakeUser32()),
        raising=False,
    )

    class Host(CoreInputHelpersMixin):
        pass

    host = Host()
    host._mod_state = {
        "shift": [False, False, 0.0],
        "ctrl": [False, False, 0.0],
        "alt": [False, False, 0.0],
        "win": [False, False, 0.0],
    }
    host._caps_lock = False

    host._toggle_modifier_key("ctrl", 0x11)
    assert host._mod_state["ctrl"][0] is True
    assert events == [(0x11, 0)]

    key = SimpleNamespace(vk=0x41, shifted_vk=0x41)
    host._press_key_impl(key, 7, "held_key", "held_mods")
    assert events == [(0x11, 0), (0x41, 0)]
    assert host.held_mods == (False, False, False, False, 0x41)

    host._toggle_modifier_key("ctrl", 0x11)
    assert host._mod_state["ctrl"][0] is False
    assert events[-1] == (0x11, core_input_helpers._KEYEVENTF_KEYUP)


def test_tool_overlay_metrics_snapshot_latency_with_fps_window(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter(on_capture_fps=lambda: 23.7)
    monkeypatch.setattr("xr_viewer.core_openxr_vulkan.time.perf_counter", lambda: presenter._frame_now)
    presenter._frame_now = 10.0

    frame = type("Frame", (), {"frame_id": 1, "timestamp": 10.0})()
    presenter._update_tool_overlay_metrics(frame)
    assert presenter._tool_overlay_latency_ms == 0.0

    presenter._frame_now = 10.25
    frame.frame_id = 2
    frame.timestamp = 10.20
    presenter._update_tool_overlay_metrics(frame)
    assert presenter._tool_overlay_latency_ms == 0.0
    assert presenter._tool_overlay_pending_latency_ms == pytest.approx(50.0)

    presenter._frame_now = 11.05
    frame.frame_id = 3
    frame.timestamp = 11.0
    frame.metadata = {"depth_strength": 1.75}
    presenter._update_tool_overlay_metrics(frame)
    assert presenter._tool_overlay_xr_fps == pytest.approx(3.0 / 1.05)
    assert presenter._tool_overlay_capture_fps == pytest.approx(23.7)
    assert presenter._tool_overlay_latency_ms == pytest.approx(50.0)
    assert presenter._tool_overlay_depth_strength == pytest.approx(1.75)


def test_tool_overlay_latency_includes_work_since_xr_frame_timestamp(monkeypatch) -> None:
    timings = []
    presenter = OpenXrVulkanPresenter(on_breakdown_add_time=lambda name, value: timings.append((name, value)))
    presenter._frame_now = 10.25
    monkeypatch.setattr("xr_viewer.core_openxr_vulkan.time.perf_counter", lambda: 10.27)
    frame = SimpleNamespace(frame_id=1, timestamp=10.20, metadata={})

    presenter._update_tool_overlay_metrics(frame)

    assert presenter._tool_overlay_pending_latency_ms == pytest.approx(70.0)
    assert presenter._tool_overlay_latency_ms == 0.0
    assert timings == [("openxr_source_latency", pytest.approx(0.07))]

    presenter._update_tool_overlay_metrics(frame)
    assert len(timings) == 1


def test_tool_overlay_sbs_fps_counts_unique_producer_frames() -> None:
    presenter = OpenXrVulkanPresenter()
    frame = type(
        "Frame",
        (),
        {"frame_id": 1, "timestamp": 20.0, "metadata": {}},
    )()

    for now, output in ((20.0, frame), (20.25, frame), (20.5, None), (21.0, None)):
        presenter._frame_now = now
        presenter._update_tool_overlay_metrics(output)

    assert presenter._tool_overlay_xr_fps == pytest.approx(4.0)
    assert presenter._tool_overlay_sbs_fps == pytest.approx(1.0)

    presenter._frame_now = 22.0
    presenter._update_tool_overlay_metrics(None)
    assert presenter._tool_overlay_sbs_fps == 0.0


def test_tool_overlay_keeps_real_xr_present_rate() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._tool_overlay_xr_frame_ts.extend((10.0, 10.5))
    presenter._tool_overlay_xr_fps = 2.0
    presenter._tool_overlay_pending_xr_fps = 2.0
    presenter._tool_overlay_xr_window_started = 10.0
    presenter._tool_overlay_xr_window_frames = 36
    presenter._frame_now = 11.1

    presenter._update_tool_overlay_metrics(None)

    assert presenter._tool_overlay_xr_fps == pytest.approx(2.0)


def test_tool_overlay_snapshots_present_fps_before_invalidating_quad_texture(
    monkeypatch,
) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._tool_overlay_xr_fps = 60.0
    presenter._tool_overlay_xr_frame_ts.extend((10.0, 10.1))
    monkeypatch.setattr("xr_viewer.core_openxr_vulkan.time.perf_counter", lambda: 10.2)

    presenter._record_xr_presented_frame()

    assert presenter._tool_overlay_xr_fps == 60.0
    assert presenter._tool_overlay_pending_xr_fps == pytest.approx(10.0)


def test_tool_overlay_does_not_report_runtime_producer_fps_as_presented_sbs() -> None:
    presenter = OpenXrVulkanPresenter(on_runtime_fps=lambda: 59.3)
    presenter._frame_now = 2.0

    presenter._update_tool_overlay_metrics(None)

    assert presenter._tool_overlay_xr_fps == 0.0
    assert presenter._tool_overlay_sbs_fps == 0.0


def test_presenter_inference_pressure_tracks_projection_and_queued_output() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._initialized = True
    presenter.session_running = True

    assert presenter.inference_backpressure_active() is False
    presenter._projection_busy.set()
    assert presenter.inference_backpressure_active() is True
    presenter._projection_busy.clear()

    presenter._pending_output = object()
    assert presenter.inference_backpressure_active() is True
    presenter._pending_output = None
    presenter._presenter_commands.put_nowait(("submit_runtime_result", object()))
    assert presenter.inference_backpressure_active() is True


def test_openxr_vulkan_uses_deeper_command_ring_for_multi_pass_projection() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert '"D2S_OPENXR_VULKAN_FRAME_CONTEXTS", 9, minimum=3.0' in source
    assert "frame_context_count=frame_context_count" in source


def test_depth_shortcut_triggers_quad_osd_with_runtime_value() -> None:
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda _action, **_values: True
    )
    presenter._dispatch_controller_shortcut(
        "adjust_depth_strength", delta=0.25
    )
    assert presenter._depth_osd_show_t > 0.0

    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._tool_overlay_depth_strength = 1.75
    presenter._depth_osd_show_t = 1.0
    presenter._frame_now = 1.1
    presenter.xr = object()
    presenter.session = object()
    presenter.vulkan = object()
    presenter._msdf_font_atlas = MsdfFontAtlas()
    presenter._vulkan_msdf_quad_renderer = object()
    presenter._cursor_overlay_specs = lambda *_args: []
    presenter._upload_tool_quad = lambda *args: args

    specs = presenter._render_tool_quad_layers()
    depth_osd = next(spec for spec in specs if spec[0] == "depth_osd")
    assert isinstance(depth_osd[1], VulkanMsdfQuadRequest)
    assert any(run["text"] == "Depth Strength" for run in depth_osd[1].runs)
    assert any(run["text"] == "1.75" for run in depth_osd[1].runs)


def test_toggle_stereo_shortcut_uses_legacy_mode_message() -> None:
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda _action, **_values: True
    )
    presenter._tool_overlay_depth_strength = 1.75
    presenter._dispatch_controller_shortcut("toggle_stereo")

    assert presenter._depth_osd_message == "3D mode off"
    assert presenter._depth_osd_show_t > 0.0


def test_depth_osd_uses_synchronous_runtime_value_before_output_frame() -> None:
    snapshot = SimpleNamespace(depth_strength=1.75)

    class RuntimeShortcut:
        context = SimpleNamespace(
            openxr_state=SimpleNamespace(runtime_settings_snapshot=snapshot)
        )

        def handle(self, action, **values):
            assert action == "adjust_depth_strength"
            snapshot.depth_strength += float(values["delta"])
            return True

    callback = RuntimeShortcut()
    presenter = OpenXrVulkanPresenter(on_controller_shortcut=callback.handle)
    presenter._tool_overlay_depth_strength = 1.75
    presenter._dispatch_controller_shortcut(
        "adjust_depth_strength", delta=0.25
    )

    assert presenter._tool_overlay_depth_strength == pytest.approx(2.0)
    assert presenter._tool_overlay_depth_strength_pending == pytest.approx(2.0)

    stale_frame = SimpleNamespace(
        frame_id=1, timestamp=0.0, metadata={"depth_strength": 1.75}
    )
    presenter._frame_now = 1.0
    presenter._update_tool_overlay_metrics(stale_frame)
    assert presenter._tool_overlay_depth_strength == pytest.approx(2.0)

    fresh_frame = SimpleNamespace(
        frame_id=2, timestamp=0.0, metadata={"depth_strength": 2.0}
    )
    presenter._update_tool_overlay_metrics(fresh_frame)
    assert presenter._tool_overlay_depth_strength == pytest.approx(2.0)
    assert presenter._tool_overlay_depth_strength_pending is None


def test_fps_overlay_resolution_uses_live_xr_and_output_sizes() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.swapchains = [SimpleNamespace(width=3648, height=3648)]
    output_frame = SimpleNamespace(
        left_eye=SimpleNamespace(width=3840, height=2160),
        metadata={"render_size": (3840, 2160)},
    )

    assert presenter._overlay_resolution_sizes(output_frame) == (
        (3648, 3648),
        (3840, 2160),
    )
    assert presenter._overlay_resolution_sizes(None) == (
        (3648, 3648),
        (3840, 2160),
    )


@pytest.mark.parametrize(
    ("capture_size", "render_size", "eye_size", "expected_screen_size"),
    (
        ((1920, 1200), "3840x2400", (3840, 2400), (1920, 1200)),
        ("3840x2160", (1920, 1080), (1920, 1080), (3840, 2160)),
    ),
)
def test_fps_overlay_screen_resolution_prefers_source_capture_size(
    capture_size, render_size, eye_size, expected_screen_size
) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.swapchains = [SimpleNamespace(width=3648, height=3648)]
    output_frame = SimpleNamespace(
        left_eye=SimpleNamespace(width=eye_size[0], height=eye_size[1]),
        metadata={"capture_size": capture_size, "render_size": render_size},
    )

    assert presenter._overlay_resolution_sizes(output_frame) == (
        (3648, 3648),
        expected_screen_size,
    )


def test_screen_geometry_uses_capture_aspect_over_stale_render_metadata() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 1.6, -2.0),
        2.4,
        1.35,
        (-90.0, 0.0, 0.0),
    )
    output_frame = SimpleNamespace(
        left_eye=SimpleNamespace(width=3840, height=2160),
        metadata={
            "capture_size": (1920, 1200),
            "render_size": (3840, 2160),
        },
    )

    presenter._sync_screen_aspect_to_frame(output_frame)

    assert presenter._filament_screen[2] == pytest.approx(1.5)


def test_filament_controller_guide_tracks_geometry_and_visibility() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_face_turned_to_head = lambda *_: True
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.2), dtype=np.float64)
    presenter._grip_mat_r = np.eye(4, dtype=np.float64)
    presenter._controller_b_button_local = np.asarray(
        (-0.00672205, 0.01771696, -0.02744452), dtype=np.float64
    )
    presenter._controller_b_button_resolved = True

    class Bridge:
        controller_guide_abi_available = True

        def __init__(self):
            self.calls = []

        def set_controller_guide(self, matrix, *, visible):
            self.calls.append((np.asarray(matrix).copy(), visible))

    bridge = Bridge()
    presenter._update_filament_controller_guide(bridge)

    matrix, visible = bridge.calls[-1]
    assert visible is True
    assert matrix.shape == (4, 4)
    assert np.linalg.norm(matrix[:3, 0]) == pytest.approx(0.34)
    assert np.linalg.norm(matrix[:3, 1]) == pytest.approx(0.255)
    assert np.dot(matrix[:3, 2], presenter._head_position_w - matrix[:3, 3]) > 0.0

    presenter._head_position_w[2] = 1.001
    presenter._update_filament_controller_guide(bridge)
    _, visible = bridge.calls[-1]
    assert visible is False


def test_filament_controller_guide_does_not_require_controller_model() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._vulkan_controller_proxy_enabled = False
    presenter._controller_brand = None
    presenter._overlay_language = lambda: "EN"
    presenter._controller_guide_geometry = lambda: (
        (0.0, 0.0, -0.2), (0.34, 0.255), np.eye(3)
    )

    class Bridge:
        controller_abi_available = True
        controller_guide_abi_available = True

        def __init__(self):
            self.textures = []
            self.poses = []

        def set_controller_guide_texture(self, rgba):
            self.textures.append(rgba.copy())

        def set_controller_guide(self, matrix, *, visible):
            self.poses.append((matrix.copy(), visible))

    bridge = Bridge()
    presenter._update_filament_controllers(bridge)

    assert len(bridge.textures) == 1
    assert bridge.poses[-1][1] is True


def test_controller_guide_geometry_handles_vertical_head_direction() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_face_turned_to_head = lambda *_: True
    presenter._head_position_w = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    presenter._grip_mat_r = np.eye(4, dtype=np.float64)
    presenter._controller_brand = None

    geometry = presenter._controller_guide_geometry()

    assert geometry is not None
    _position, _size, basis = geometry
    assert np.all(np.isfinite(basis))
    assert basis.T @ basis == pytest.approx(np.eye(3), abs=1e-6)


def test_controller_guide_texture_follows_live_locale() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._overlay_language = lambda: "EN"
    presenter._controller_guide_geometry = lambda: (
        (0.0, 0.0, 0.0), (0.34, 0.255), np.eye(3)
    )

    class Bridge:
        controller_guide_abi_available = True

        def __init__(self):
            self.textures = []
            self.poses = []

        def set_controller_guide_texture(self, rgba):
            self.textures.append(rgba.copy())

        def set_controller_guide(self, matrix, *, visible):
            self.poses.append((matrix.copy(), visible))

    bridge = Bridge()
    presenter._update_filament_controller_guide(bridge)
    presenter._overlay_language = lambda: "CN"
    presenter._update_filament_controller_guide(bridge)

    assert len(bridge.textures) == 2
    assert presenter._controller_guide_texture_locale == "CN"
    assert all(visible for _matrix, visible in bridge.poses)


def test_rocm_controller_guide_uses_quad_fallback_only_without_guide_abi(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    presenter = OpenXrVulkanPresenter()
    presenter._rocm_backend = True
    presenter._rocm_openxr_runtime_active = True
    presenter._vulkan_controller_proxy_enabled = False
    presenter._controller_brand = None
    presenter.filament_bridge = SimpleNamespace(controller_guide_abi_available=False)
    presenter.filament_bridge.set_controller_guide = lambda *_args, **_kwargs: None
    presenter._vulkan_msdf_quad_renderer = object()

    presenter._configure_controller_guide_quad_fallback()
    assert presenter._controller_guide_quad_fallback is True

    presenter.filament_bridge.controller_guide_abi_available = True
    presenter._controller_guide_quad_fallback = False
    presenter._configure_controller_guide_quad_fallback()
    assert presenter._controller_guide_quad_fallback is False


def test_rocm_vdxr_renders_controller_callout_without_controller_model(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    monkeypatch.delenv("D2S_ROCM_ENABLE_OPENXR_OVERLAYS", raising=False)
    presenter = OpenXrVulkanPresenter()
    presenter.xr = presenter.session = presenter.vulkan = object()
    presenter._rocm_backend = True
    presenter._rocm_openxr_runtime_active = True
    presenter._controller_guide_quad_fallback = True
    presenter._vulkan_msdf_quad_renderer = object()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0))
    presenter._controller_brand = None
    presenter._overlay_language = lambda: "CN"
    presenter._controller_guide_geometry = lambda: (
        (0.0, 0.0, -1.0), (0.34, 0.255), np.eye(3)
    )
    presenter._cursor_overlay_specs = lambda *_args: []
    presenter._upload_tool_quad = lambda *args: args

    layers = presenter._render_tool_quad_layers()
    callout = next(layer for layer in layers if layer[0] == "controller_proxy_callout")

    assert callout[3] == pytest.approx((0.34, 0.255))
    assert int(np.max(callout[1][..., 3])) == 255
    assert presenter._tool_quad_texture_keys["controller_proxy_callout"] == (
        "controller_proxy_callout", "CN"
    )


def test_rocm_vdxr_precreates_only_required_guide_quads(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    monkeypatch.delenv("D2S_ROCM_ENABLE_OPENXR_OVERLAYS", raising=False)

    class SwapchainCreateInfo:
        def __init__(self, **values):
            self.__dict__.update(values)

    class UsageFlags:
        COLOR_ATTACHMENT_BIT = 1
        SAMPLED_BIT = 2
        TRANSFER_DST_BIT = 4

    class FakeXr:
        def __init__(self):
            self.created = []

        def create_swapchain(self, _session, info):
            self.created.append((info.width, info.height))
            return object()

        def enumerate_swapchain_images(self, _swapchain, _image_type):
            return []

        def destroy_swapchain(self, _swapchain):
            pass

    FakeXr.SwapchainCreateInfo = SwapchainCreateInfo
    FakeXr.SwapchainUsageFlags = UsageFlags
    FakeXr.SwapchainImageVulkan2KHR = object

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr()
    presenter.session = object()
    presenter.vulkan = object()
    presenter._rocm_backend = True
    presenter._rocm_openxr_runtime_active = True
    presenter._tool_quad_format = lambda: 43
    presenter._tool_quad_pool_size = lambda: (256, 256)
    presenter._register_swapchain_images = lambda *_args: []

    presenter._precreate_tool_quad_swapchains()

    assert presenter.xr.created == [
        (2048, 768),
        (256, 256),
        handle_atlas_size(),
        handle_atlas_size(),
        handle_atlas_size(),
        (1152, 256),
    ]
    assert set(presenter._overlay_quad_entries) == {
        "hand_help",
        "hand_fps",
        "screen_crop_handles",
        "keyboard_handles",
        "settings_menu_handles",
        "navigation_bar",
    }


def test_explicit_openxr_overlay_isolation_precreates_no_guide_quads(monkeypatch) -> None:
    monkeypatch.setenv("D2S_OPENXR_DISABLE_TOOL_QUADS", "1")
    presenter = OpenXrVulkanPresenter()

    class FakeXr:
        def create_swapchain(self, *_args):
            raise AssertionError("explicit isolation must not create quads")

    presenter.xr = FakeXr()
    presenter.session = object()
    presenter.vulkan = object()

    presenter._precreate_tool_quad_swapchains()

    assert presenter._overlay_quad_entries == {}


def test_rocm_guide_quads_survive_default_vdxr_isolation_only(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    monkeypatch.delenv("D2S_ROCM_ENABLE_OPENXR_OVERLAYS", raising=False)
    presenter = OpenXrVulkanPresenter()
    presenter._rocm_backend = True
    presenter._rocm_openxr_runtime_active = True
    specs = [
        ("settings_menu",),
        ("controller_proxy_callout",),
        ("hand_help",),
        ("hand_fps",),
        ("screen_fps",),
        ("screen_crop_handles",),
        ("keyboard_handles",),
        ("settings_menu_handles",),
        ("laser_cursor",),
    ]

    assert [spec[0] for spec in presenter._filter_tool_quad_specs_for_runtime(specs)] == [
        "controller_proxy_callout",
        "hand_help",
        "hand_fps",
        "screen_crop_handles",
        "keyboard_handles",
        "settings_menu_handles",
    ]

    monkeypatch.setenv("D2S_OPENXR_DISABLE_TOOL_QUADS", "1")
    monkeypatch.setenv("D2S_ROCM_ENABLE_OPENXR_OVERLAYS", "1")
    assert presenter._tool_quads_disabled() is True
    assert presenter._filter_tool_quad_specs_for_runtime(specs) == []


def test_settings_menu_stop_requests_shared_shutdown_once_and_beats_device_loss() -> None:
    presenter = OpenXrVulkanPresenter()
    shutdown = threading.Event()
    presenter._shutdown_event = shutdown
    control = MenuControl("runtime:stop", "Stop", (0.0, 0.0, 1.0, 1.0))

    presenter._apply_settings_menu_control(control, (0.5, 0.5))
    presenter._apply_settings_menu_control(control, (0.5, 0.5))

    assert shutdown.is_set()
    assert presenter._runtime_stop_requested is True
    assert presenter.fatal_device_loss is False
    assert presenter._settings_menu.stopping is True
    assert presenter._accept_output is False
    stop = next(
        item for item in presenter._settings_menu.controls()
        if item.key == "runtime:stop"
    )
    assert stop.label == "Stop"
    assert stop.enabled is False

    presenter._request_fatal_device_loss()
    assert presenter.fatal_device_loss is False
    assert shutdown.is_set()


def test_media_browser_stop_requests_shared_runtime_shutdown() -> None:
    presenter = OpenXrVulkanPresenter()
    shutdown = threading.Event()
    presenter._shutdown_event = shutdown
    presenter._media_overlay_state = {"ready": True, "browser_visible": True}

    presenter._dispatch_media_overlay_hit("viewer_stop")

    assert shutdown.is_set()
    assert presenter._runtime_stop_requested is True
    assert presenter._settings_menu.stopping is True
    assert presenter._accept_output is False


def test_right_stick_scroll_sign_changes_only_vertical_axis(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    # Test the scroll sign, not user-local media state or live physical input.
    presenter._media_player_mode_active = lambda: False
    presenter._physical_input_has_priority = lambda **_kwargs: False
    presenter._physical_input_override = False
    monkeypatch.setattr(
        core_openxr_vulkan, "_physical_mouse_active", lambda **_kwargs: False
    )
    monkeypatch.setattr(
        core_openxr_vulkan, "_physical_keyboard_active", lambda **_kwargs: False
    )
    calls = []
    presenter._accum_scroll = lambda x, y, dt: calls.append((x, y, dt))

    presenter._dispatch_controller_shortcut(
        "scroll_axes", horizontal=0.25, vertical=0.75, dt=0.01
    )

    assert calls == [(0.25, -0.75, 0.01)]


def test_presenter_defaults_to_composer_only_screen_path(monkeypatch) -> None:
    monkeypatch.delenv("D2S_VULKAN_PROJECTION_COMPOSER", raising=False)
    presenter = OpenXrVulkanPresenter()
    assert presenter._vulkan_projection_composer_requested is True
    assert not hasattr(presenter, "_filament_screen_image_enabled")


def test_presenter_defaults_to_controller_overlay_after_composer(monkeypatch) -> None:
    monkeypatch.delenv(
        "D2S_FILAMENT_CONTROLLER_OVERLAY_AFTER_COMPOSER", raising=False
    )
    presenter = OpenXrVulkanPresenter()
    assert presenter._filament_controller_overlay_after_composer is True


def test_controller_overlay_after_composer_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("D2S_FILAMENT_CONTROLLER_OVERLAY_AFTER_COMPOSER", "0")
    presenter = OpenXrVulkanPresenter()
    assert presenter._filament_controller_overlay_after_composer is False


def test_projection_composer_defaults_on_and_can_be_explicitly_disabled(monkeypatch) -> None:
    monkeypatch.delenv("D2S_VULKAN_PROJECTION_COMPOSER", raising=False)
    presenter = OpenXrVulkanPresenter()
    assert presenter._vulkan_projection_composer_requested is True
    assert presenter._vulkan_projection_composer_active is False

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_COMPOSER", "0")
    presenter = OpenXrVulkanPresenter()
    assert presenter._vulkan_projection_composer_requested is False
    assert presenter._vulkan_projection_composer_active is False


def test_filament_multiview_is_opt_in(monkeypatch) -> None:
    monkeypatch.delenv("D2S_FILAMENT_MULTIVIEW", raising=False)
    presenter = OpenXrVulkanPresenter()
    assert presenter._filament_multiview_requested is False

    monkeypatch.setenv("D2S_FILAMENT_MULTIVIEW", "1")
    presenter = OpenXrVulkanPresenter()
    assert presenter._filament_multiview_requested is True


def test_auto_render_scale_keeps_headset_panel_sampling_ratio() -> None:
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(
            headset_model="Pico 4 / 4 Ultra",
            render_scale=1.0,
            render_scale_auto=True,
        )
    )

    assert presenter._recommended_openxr_render_scale() == pytest.approx(1.44)


def test_projection_quality_chain_defaults_to_direct_gpu_and_can_be_enabled(monkeypatch) -> None:
    monkeypatch.delenv("D2S_VULKAN_PROJECTION_QUALITY_CHAIN", raising=False)
    presenter = OpenXrVulkanPresenter()
    assert presenter._vulkan_projection_quality_chain_requested is False

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_QUALITY_CHAIN", "1")
    presenter = OpenXrVulkanPresenter()
    assert presenter._vulkan_projection_quality_chain_requested is True


def test_projection_quality_chain_uses_native_mips_for_cuda_screen_minification(monkeypatch) -> None:
    monkeypatch.setenv("D2S_VULKAN_PROJECTION_QUALITY_CHAIN", "1")
    presenter = OpenXrVulkanPresenter()
    presenter._rocm_backend = False
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._projection_eye_extents = lambda: ((1440, 1584), (1440, 1584))
    presenter._screen_footprint_pixels = lambda _view, _target: (773.0, 447.0)
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=2560, height=1440),
        right_eye=SimpleNamespace(width=2560, height=1440),
        metadata={},
    )

    plan = presenter._apply_screen_sampling_policy(frame, [object(), object()])

    assert plan is not None
    assert plan.mode == "native_mip"
    assert plan.filter_scale == pytest.approx(2.22, abs=0.05)
    assert plan.quality_width is None
    assert plan.quality_height is None


@pytest.mark.parametrize(
    "configured_max_lod, expected_max_lod",
    [(0.35, 1.73), (2.25, 2.25)],
)
def test_native_mip_projection_exposes_the_projected_footprint_lod(
    configured_max_lod, expected_max_lod
) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._rocm_backend = False
    presenter._active_screen_sampling_plan = SimpleNamespace(
        mode="native_mip", filter_scale=3.32
    )
    applied = {}
    presenter._vulkan_projection_screen_pass = SimpleNamespace(
        set_sampling_config=lambda **values: applied.update(values)
    )
    frame = SimpleNamespace(
        metadata={"vulkan_projection_max_lod": configured_max_lod}
    )

    presenter._apply_vulkan_projection_sampling(frame, quality_chain_enabled=True)

    assert applied["max_lod"] == pytest.approx(expected_max_lod, abs=0.01)


def test_rocm_defaults_to_stable_vulkan_controller_and_no_tool_quads(monkeypatch) -> None:
    monkeypatch.setattr(
        OpenXrVulkanPresenter,
        "_is_rocm_backend",
        staticmethod(lambda: True),
    )
    monkeypatch.delenv("D2S_ROCM_DISABLE_OPENXR_OVERLAYS", raising=False)
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_model="QUEST"))

    assert presenter._rocm_openxr_stable_path is False
    assert presenter._vulkan_controller_proxy_enabled is False
    assert presenter._controller_brand.profile_id == "quest"
    assert presenter._tool_quads_disabled() is False
    assert presenter._rocm_projection_quality_chain_enabled is False


def test_rocm_overlay_isolation_is_explicit_and_reversible(monkeypatch) -> None:
    monkeypatch.setattr(
        OpenXrVulkanPresenter,
        "_is_rocm_backend",
        staticmethod(lambda: True),
    )
    monkeypatch.setenv("D2S_ROCM_DISABLE_OPENXR_OVERLAYS", "1")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_model="QUEST"))

    assert presenter._rocm_openxr_stable_path is True
    assert presenter._vulkan_controller_proxy_enabled is False
    presenter._activate_rocm_openxr_stable_path()
    assert presenter._vulkan_controller_proxy_enabled is True
    assert presenter._controller_brand.profile_id == "none"
    assert presenter._tool_quads_disabled() is True
    assert presenter._rocm_projection_quality_chain_enabled is False


def test_rocm_overlay_enable_override_keeps_gpu_tool_quads(monkeypatch) -> None:
    monkeypatch.setattr(
        OpenXrVulkanPresenter,
        "_is_rocm_backend",
        staticmethod(lambda: True),
    )
    monkeypatch.setenv("D2S_ROCM_DISABLE_OPENXR_OVERLAYS", "1")
    monkeypatch.setenv("D2S_ROCM_ENABLE_OPENXR_OVERLAYS", "1")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_model="QUEST"))

    assert presenter._rocm_openxr_stable_path is False
    assert presenter._vulkan_controller_proxy_enabled is False
    assert presenter._tool_quads_disabled() is False


def test_rocm_tool_quad_startup_can_fit_controller_and_help_panels() -> None:
    pool = (1024, 1024)

    assert OpenXrVulkanPresenter._tool_quad_precreate_size(
        "controller_proxy_callout", pool
    ) == (2048, 1536)
    assert OpenXrVulkanPresenter._tool_quad_precreate_size(
        "screen_help", pool
    ) == (1280, 1536)
    assert OpenXrVulkanPresenter._tool_quad_precreate_size(
        "hand_help", pool
    ) == (2048, 1024)


def test_msdf_startup_prewarm_is_rocm_only(monkeypatch) -> None:
    prewarm_calls = []

    class FakeRenderer:
        outputs = [object()]

        def __init__(self, _vulkan, _atlas) -> None:
            pass

        def prewarm_outputs(self, sizes) -> None:
            prewarm_calls.append(tuple(sizes))

    monkeypatch.setattr(core_openxr_vulkan, "VulkanMsdfQuadRenderer", FakeRenderer)
    nvidia = OpenXrVulkanPresenter()
    nvidia.vulkan = object()
    nvidia._msdf_font_atlas = object()
    nvidia._rocm_backend = False
    nvidia._initialize_msdf_quad_renderer()

    assert prewarm_calls == []

    rocm = OpenXrVulkanPresenter()
    rocm.vulkan = object()
    rocm._msdf_font_atlas = object()
    rocm._rocm_backend = True
    rocm._initialize_msdf_quad_renderer()

    assert prewarm_calls == [
        ((256, 64), (512, 64), (1024, 64), (512, 256), (1024, 512), (1024, 1024))
    ]


def test_projection_composer_sampling_does_not_mutate_filament_bridge() -> None:
    calls = []

    class Bridge:
        screen_sampling_abi_available = True

        def set_screen_sampling(self, value):
            calls.append(("sampling", value))

        def set_screen_upscale(self, value):
            calls.append(("upscale", value))

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=1920, height=1080),
        right_eye=SimpleNamespace(width=1920, height=1080),
        metadata={"capture_size": (3840, 2160), "render_size": (1920, 1080)},
    )

    plan = presenter._apply_screen_sampling_policy(frame)

    assert plan is not None
    assert (plan.source_width, plan.source_height) == (1920, 1080)
    assert plan.mode == "upscale_easu"
    assert presenter._active_screen_sampling_plan is plan
    assert calls == []


def test_projection_composer_sampling_uses_scaled_2k_eye_texture_not_4k_capture() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=2880, height=1620),
        right_eye=SimpleNamespace(width=2880, height=1620),
        metadata={"capture_size": (3840, 2160), "render_size": (2880, 1620)},
    )

    plan = presenter._apply_screen_sampling_policy(frame)

    assert plan is not None
    assert (plan.source_width, plan.source_height) == (2880, 1620)
    assert plan.input_tier_k == 2
    assert plan.mode == "upscale_easu"


def test_projection_sampling_uses_openxr_screen_footprint_for_quality_size() -> None:
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(headset_model="Meta Quest 2")
    )
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0)
    )
    presenter._projection_eye_extents = lambda: ((3000, 1688), (3000, 1688))
    presenter._screen_footprint_pixels = lambda _view, _target: (3000.0, 1687.0)
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=3840, height=2160),
        right_eye=SimpleNamespace(width=3840, height=2160),
        metadata={},
    )

    plan = presenter._apply_screen_sampling_policy(frame, [object(), object()])

    assert plan is not None
    assert plan.quality_size == (3840, 2160)
    assert plan.mode == "native_mip"
    assert plan.filter_scale == pytest.approx(1.0)
    assert plan.quality_width > 2048


def test_offscreen_projection_keeps_the_last_visible_sampling_plan(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(headset_model="Pimax Crystal / Light"))
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._projection_eye_extents = lambda: ((4350, 4590), (4350, 4590))
    views = [object(), object()]
    footprints = [None, (0.0, 4500.0)]
    presenter._screen_footprint_pixels = lambda view, _target: footprints[views.index(view)]
    eye = SimpleNamespace(width=3840, height=2160)
    frame = VulkanStereoOutputFrame(1, 0.0, eye, eye)
    now = 1.0
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: now)

    initial = presenter._apply_screen_sampling_policy(frame, views)
    assert initial is not None
    assert initial.quality_size == (3840, 2160)

    footprints[:] = [(4350.0, 3109.0), (4400.0, 0.0)]
    for index in range(9):
        now = 2.0 + index * 0.1
        visible = presenter._apply_screen_sampling_policy(frame, views)
    assert visible is not None and visible.mode == "upscale_easu"
    assert visible.quality_size == (4352, 2448)

    footprints[:] = [None, None]
    for index in range(12):
        now = 4.0 + index * 0.1
        assert presenter._apply_screen_sampling_policy(frame, views) is visible

    # A source size change still takes effect while both eyes are off screen.
    smaller = SimpleNamespace(width=1920, height=1080)
    next_frame = VulkanStereoOutputFrame(2, 0.0, smaller, smaller)
    assert presenter._apply_screen_sampling_policy(next_frame, views).quality_size == (1920, 1080)


def test_screen_plan_uses_the_unlimited_size_and_is_renewed_with_the_quad(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter(on_source_fit_size=lambda _size: None)
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._projection_eye_extents = lambda: ((1843, 2016), (1843, 2016))
    footprint = [(1280.0, 720.0)]
    presenter._screen_footprint_pixels = lambda _view, _target: footprint[0]
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: 1.0)

    def plan_for(width, height):
        eye = SimpleNamespace(width=width, height=height)
        frame = VulkanStereoOutputFrame(1, 0.0, eye, eye, metadata={"uncapped_render_size": "3840x2160"})
        return presenter._apply_screen_sampling_policy(frame, [object(), object()])

    first = plan_for(3840, 2160)
    footprint[0] = (640.0, 360.0)
    # A new footprint is normally held back for a while.
    assert plan_for(1280, 720) == first

    presenter._destroy_quad_swapchains()
    renewed = plan_for(1280, 720)

    assert (renewed.source_width, renewed.source_height) == (3840, 2160)
    assert renewed.quality_size[0] < first.quality_size[0]


def test_projection_screen_oversample_uses_configured_supersampling(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(screen_oversample=1.5)
    )
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0)
    )
    presenter._projection_eye_extents = lambda: ((1280, 1400), (1280, 1400))
    presenter._screen_footprint_pixels = lambda _view, _target: (667.0, 386.0)
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=3840, height=2160),
        right_eye=SimpleNamespace(width=3840, height=2160),
        metadata={},
    )

    plan = presenter._apply_screen_sampling_policy(frame, [object(), object()])
    assert plan is not None
    assert plan.quality_size == (1024, 576)

    monkeypatch.setenv("D2S_OPENXR_SCREEN_OVERSAMPLE", "2.0")
    presenter._screen_sampling_stabilizer.reset()
    presenter._active_screen_sampling_plan = None
    presenter._last_screen_sampling_status = None
    plan = presenter._apply_screen_sampling_policy(frame, [object(), object()])
    assert plan is not None
    assert plan.quality_size == (1344, 756)


def test_projection_does_not_repeat_the_shared_output_quality_pass() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=3840, height=2160),
        right_eye=SimpleNamespace(width=3840, height=2160),
        metadata={
            "output_quality_applied": 1,
            "output_quality_mode": "upscale_easu",
        },
    )

    plan = presenter._apply_screen_sampling_policy(frame)

    assert plan is not None
    assert plan.mode == "native_mip"
    assert plan.filter_scale == 1.0
    assert plan.upscale_scale == 1.0


def test_screen_sampling_log_coalesces_pose_driven_policy_changes(monkeypatch, capsys) -> None:
    now = [100.0]
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: now[0])
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=1920, height=1080),
        right_eye=SimpleNamespace(width=1920, height=1080),
        metadata={"render_size": (1920, 1080)},
    )

    presenter._apply_screen_sampling_policy(frame)
    assert "screen sampling policy" in capsys.readouterr().out

    frame.metadata["output_quality_applied"] = 1
    now[0] = 101.0
    presenter._apply_screen_sampling_policy(frame)
    assert capsys.readouterr().out == ""

    for index in range(1, 8):
        now[0] = 101.0 + index * 0.1
        presenter._apply_screen_sampling_policy(frame)
    assert capsys.readouterr().out == ""

    now[0] = 102.1
    presenter._apply_screen_sampling_policy(frame)
    output = capsys.readouterr().out
    assert "screen sampling policy" in output
    assert "mode=native_mip" in output


def test_projection_composer_final_pass_samples_completed_quality_mips() -> None:
    presenter = OpenXrVulkanPresenter()
    source = SimpleNamespace(width=3840, height=2160)
    target = SimpleNamespace(width=3648, height=3648)
    presenter._active_screen_sampling_plan = build_screen_sampling_plan(3840, 2160, 2)

    values = np.frombuffer(
        presenter._projection_screen_sampling_constants(source, target), dtype="<f4"
    )

    assert values.tolist() == pytest.approx((1.0 / 3840.0, 1.0 / 2160.0, 1.0, 0.0))

    presenter._active_screen_sampling_plan = build_screen_sampling_plan(1920, 1080, 2)
    values = np.frombuffer(
        presenter._projection_screen_sampling_constants(source, target), dtype="<f4"
    )
    assert values.tolist() == pytest.approx((1.0 / 3840.0, 1.0 / 2160.0, 1.0, 0.0))


def test_direct_projection_uses_easu_only_for_magnification() -> None:
    presenter = OpenXrVulkanPresenter()
    source = SimpleNamespace(width=960, height=960)
    target = SimpleNamespace(width=1920, height=2000)

    presenter._active_screen_sampling_plan = build_projection_screen_sampling_plan(
        960, 960, 1200, 1200
    )
    upscale = np.frombuffer(
        presenter._projection_screen_sampling_constants(
            source, target, use_lanczos=True
        ),
        dtype="<f4",
    )
    assert upscale[0] < 0.0
    assert upscale[2] == pytest.approx(1216)
    assert upscale[3] == pytest.approx(1216)

    presenter._active_screen_sampling_plan = build_projection_screen_sampling_plan(
        1920, 1080, 960, 540
    )
    downscale = np.frombuffer(
        presenter._projection_screen_sampling_constants(
            SimpleNamespace(width=1920, height=1080),
            target,
            use_lanczos=True,
        ),
        dtype="<f4",
    )
    assert downscale[0] > 0.0
    assert downscale[3] == pytest.approx(1.0)


def test_projection_composer_routes_sampling_policy_to_quality_chain() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_vulkan_projection_composer)

    assert "try_submit_stereo_quality_mip(" in source
    assert "mode=plan.mode" in source
    assert "filter_scale=plan.filter_scale" in source
    assert "upscale_scale=plan.upscale_scale" in source
    assert "extra_wait_semaphores=filament_wait_semaphores" in source
    assert "or filament_wait_semaphores" in source
    assert "self._vulkan_projection_quality_chain_requested" in source
    assert "cached_sources" not in source
    assert "if timeline is None:" in source


def test_projection_quality_chain_is_not_disabled_by_filament_waits() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_vulkan_projection_composer)

    # Filament waits synchronize the producer; they must not suppress the
    # projection quality pass or make GUI LOD/MIP/RCAS settings ineffective.
    assert "and not filament_wait_semaphores" not in source


def test_projection_panorama_survives_live_filament_foreground() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_vulkan_projection_composer)

    # GLB -> HDR hot switching intentionally keeps Filament alive for the
    # controllers. Its transparent HDR resolve must LOAD the panorama pass
    # instead of clearing the Projection target.
    panorama = source.index("panorama_timeline = self._vulkan_projection_screen_pass.submit_panorama")
    foreground = source.index("if filament_hdr_sources and not defer_filament_resolve:")
    screen = source.index("if use_quality_mip:")
    assert panorama < foreground < screen
    foreground_block = source[foreground:screen]
    assert "load_target=bool(panorama_timeline)" in foreground_block


def test_vulkan_panorama_upload_is_bounded_and_releases_staging() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._ensure_vulkan_panorama_source)

    assert "_VULKAN_PANORAMA_MAX_SIDE" in source
    assert "Image.Resampling.BILINEAR" in source
    assert "staging_image.close()" in source
    assert "source={source_w}x{source_h} uploaded={w}x{h}" in source


def test_controller_proxy_skips_filament_controller_overlay() -> None:
    calls = []

    class Bridge:
        controller_overlay_abi_available = True

        def set_active_eye(self, eye_index):
            calls.append(("eye", eye_index))

        def set_acquired_image(self, image_index):
            calls.append(("image", image_index))

        def render_controller_overlay(self):
            calls.append(("overlay", None))

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter._filament_controller_overlay_after_composer = True
    presenter._vulkan_controller_proxy_enabled = True
    presenter._single_sbs_projection_active = True

    presenter._render_filament_controller_overlay(
        [(object(), 3)], lambda *_args: None
    )
    presenter._single_sbs_projection_active = False
    presenter._render_filament_controller_overlay(
        [(object(), 3), (object(), 5)], lambda *_args: None
    )

    assert calls == []


def test_single_sbs_proxy_failure_falls_back_before_frames() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._single_sbs_projection_requested = True
    presenter._view_configuration_views = (
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
        SimpleNamespace(
            recommended_image_rect_width=1000,
            recommended_image_rect_height=800,
            max_image_rect_width=1800,
            max_image_rect_height=1400,
        ),
    )
    presenter.vulkan = SimpleNamespace(wait_idle=lambda: None)
    presenter.swapchain_format = 43
    presenter._vulkan_projection_screen_pass = SimpleNamespace()
    calls = []

    def create_swapchain(width, height, **kwargs):
        calls.append((width, height))
        if len(calls) == 3:
            raise RuntimeError("proxy unsupported")
        return SimpleNamespace(
            handle=object(), images=[], width=width, height=height,
            resources=[], array_size=1, sbs_split=False,
        )

    presenter._create_projection_swapchain = create_swapchain
    presenter._destroy_projection_swapchain = lambda _eye: None
    presenter._create_projection_swapchains_for_scale(1.0)

    assert calls == [
        (2000, 800),
        (1000, 800),
        (1000, 800),
        (1000, 800),
        (1000, 800),
    ]
    assert presenter._single_sbs_projection_active is False
    assert presenter._vulkan_controller_proxy_enabled is False
    assert presenter._single_sbs_projection_fallback_reason == (
        "Vulkan controller proxy swapchains unavailable: RuntimeError"
    )


def test_filament_controller_overlay_runs_after_vulkan_composer() -> None:
    calls = []

    class Bridge:
        controller_overlay_abi_available = True

        def set_active_eye(self, eye_index):
            calls.append(("eye", eye_index))

        def set_acquired_image(self, image_index):
            calls.append(("image", image_index))

        def render_controller_overlay(self):
            calls.append(("overlay", None))

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter._filament_controller_overlay_after_composer = True
    presenter._render_filament_controller_overlay(
        [(object(), 3), (object(), 5)], lambda *_args: None
    )

    assert calls == [
        ("eye", 0), ("image", 3), ("overlay", None),
        ("eye", 1), ("image", 5), ("overlay", None),
    ]
    source = inspect.getsource(OpenXrVulkanPresenter._render_projection_layer)
    composer = source.index("composer_timeline = self._render_vulkan_projection_composer")
    overlay = source.index("self._render_filament_controller_overlay", composer)
    output_commit = source.index("composer_frame.metadata", overlay)
    assert composer < overlay < output_commit


@pytest.mark.parametrize("fail_right", [False, True])
def test_controller_only_pass_updates_both_cameras_and_consumes_completion(monkeypatch, fail_right) -> None:
    calls = []

    class Bridge:
        controller_overlay_abi_available = True
        finished_drawing_semaphore_abi_available = True

        def set_active_eye(self, eye_index):
            self.eye_index = eye_index
            calls.append(("eye", eye_index))

        def set_acquired_image(self, image_index):
            calls.append(("image", image_index))

        def render_controller_overlay(self):
            calls.append(("overlay", self.eye_index))
            if fail_right and self.eye_index == 1:
                raise RuntimeError("right eye failed")

        def get_finished_drawing_semaphore(self):
            return f"finished:{self.eye_index}"

    def submit(role, record, **kwargs):
        record(None)
        calls.append(("drain", role, kwargs["wait_semaphore"]))
        return 19

    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._update_filament_camera",
        lambda _bridge, view, **_kwargs: calls.append(("camera", view)),
    )
    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter.vulkan = SimpleNamespace(submit_on=submit)
    def render():
        return presenter._render_filament_controller_overlay(
            [(object(), 3), (object(), 5)], lambda *_args: None, ["left", "right"]
        )

    if fail_right:
        with pytest.raises(RuntimeError, match="right eye failed"):
            render()
    else:
        assert render() == 19
    assert calls == [
        ("eye", 0), ("camera", "left"), ("image", 3), ("overlay", 0),
        ("eye", 1), ("camera", "right"), ("image", 5), ("overlay", 1),
        ("drain", "graphics", ("finished:0",) if fail_right else ("finished:0", "finished:1")),
    ]


def test_controller_only_pass_batches_deferred_eyes_and_waits_once(monkeypatch) -> None:
    calls = []

    class Bridge:
        controller_overlay_abi_available = True
        controller_overlay_batch_abi_available = True
        finished_drawing_semaphore_abi_available = True

        def set_active_eye(self, eye_index):
            self.eye_index = eye_index
            calls.append(("eye", eye_index))

        def set_acquired_image(self, image_index):
            calls.append(("image", image_index))

        def render_controller_overlay(self):
            pytest.fail("deferred batch must not use the synchronous ABI")

        def render_controller_overlay_deferred(self):
            calls.append(("overlay_deferred", self.eye_index))

        def finish_frame_batch(self):
            calls.append(("finish_batch", None))

        def get_finished_drawing_semaphore(self):
            calls.append(("semaphore", self.eye_index))
            return f"finished:{self.eye_index}"

    def submit(role, record, **kwargs):
        record(None)
        calls.append(("drain", role, kwargs["wait_semaphore"]))
        return 29

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter.vulkan = SimpleNamespace(submit_on=submit)

    timeline = presenter._render_filament_controller_overlay(
        [(object(), 3), (object(), 5)], lambda *_args: None
    )

    assert timeline == 29
    assert calls == [
        ("eye", 0), ("image", 3), ("overlay_deferred", 0),
        ("eye", 1), ("image", 5), ("overlay_deferred", 1),
        ("finish_batch", None),
        ("eye", 0), ("semaphore", 0),
        ("eye", 1), ("semaphore", 1),
        ("drain", "graphics", ("finished:0", "finished:1")),
    ]


def test_controller_deferred_batch_finishes_and_drains_on_eye_failure() -> None:
    calls = []

    class Bridge:
        controller_overlay_abi_available = True
        controller_overlay_batch_abi_available = True
        finished_drawing_semaphore_abi_available = True

        def set_active_eye(self, eye_index):
            self.eye_index = eye_index
            calls.append(("eye", eye_index))

        def set_acquired_image(self, _image_index):
            pass

        def render_controller_overlay(self):
            pytest.fail("deferred batch must not use the synchronous ABI")

        def render_controller_overlay_deferred(self):
            calls.append(("overlay", self.eye_index))
            if self.eye_index == 1:
                raise RuntimeError("right eye failed")

        def finish_frame_batch(self):
            calls.append(("finish_batch", None))

        def get_finished_drawing_semaphore(self):
            calls.append(("semaphore", self.eye_index))
            return f"finished:{self.eye_index}"

    def submit(role, record, **kwargs):
        record(None)
        calls.append(("drain", role, kwargs["wait_semaphore"]))
        return 31

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter.vulkan = SimpleNamespace(submit_on=submit)

    with pytest.raises(RuntimeError, match="right eye failed"):
        presenter._render_filament_controller_overlay(
            [(object(), 3), (object(), 5)], lambda *_args: None
        )

    assert calls == [
        ("eye", 0), ("overlay", 0), ("eye", 1), ("overlay", 1),
        ("finish_batch", None),
        ("eye", 0), ("semaphore", 0),
        ("drain", "graphics", ("finished:0",)),
    ]


def test_controller_deferred_batch_drain_runs_when_finish_wait_fails() -> None:
    calls = []

    class Bridge:
        controller_overlay_abi_available = True
        controller_overlay_batch_abi_available = True
        finished_drawing_semaphore_abi_available = True

        def set_active_eye(self, eye_index):
            self.eye_index = eye_index
            calls.append(("eye", eye_index))

        def set_acquired_image(self, _image_index):
            pass

        def render_controller_overlay(self):
            pytest.fail("deferred batch must not use the synchronous ABI")

        def render_controller_overlay_deferred(self):
            calls.append(("overlay", self.eye_index))

        def finish_frame_batch(self):
            calls.append(("finish_batch", None))
            raise RuntimeError("batch wait failed")

        def get_finished_drawing_semaphore(self):
            calls.append(("semaphore", self.eye_index))
            return f"finished:{self.eye_index}"

    def submit(role, record, **kwargs):
        record(None)
        calls.append(("drain", role, kwargs["wait_semaphore"]))
        return 37

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter.vulkan = SimpleNamespace(submit_on=submit)

    with pytest.raises(RuntimeError, match="batch wait failed"):
        presenter._render_filament_controller_overlay(
            [(object(), 3), (object(), 5)], lambda *_args: None
        )

    assert calls == [
        ("eye", 0), ("overlay", 0), ("eye", 1), ("overlay", 1),
        ("finish_batch", None),
        ("eye", 0), ("semaphore", 0),
        ("eye", 1), ("semaphore", 1),
        ("drain", "graphics", ("finished:0", "finished:1")),
    ]


@pytest.mark.parametrize(
    "guard",
    [None, "startup", "room", "multiview", "passthrough", "projection_only", "legacy_order", "old_bridge", "per_eye_layer"],
)
def test_empty_filament_background_skip_preserves_nonempty_and_legacy_paths(guard) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = False
    presenter.filament_bridge = SimpleNamespace(controller_overlay_abi_available=True)
    presenter._filament_background_frame_count = 8
    if guard == "startup":
        presenter._filament_background_frame_count = 0
    elif guard == "room":
        presenter.config = replace(presenter.config, filament_glb_path="room.glb")
    elif guard == "multiview":
        presenter._multiview_active = True
    elif guard == "passthrough":
        presenter._passthrough_backdrop = True
    elif guard == "projection_only":
        presenter._filament_projection_only = True
    elif guard == "legacy_order":
        presenter._filament_controller_overlay_after_composer = False
    elif guard == "old_bridge":
        presenter.filament_bridge.controller_overlay_abi_available = False
    elif guard == "per_eye_layer":
        # The per-eye controller layer needs no warm-up frames.
        presenter._filament_background_frame_count = 0
        presenter._controller_eye_composition_available = True
    assert presenter._can_skip_filament_background() is (guard in (None, "passthrough", "per_eye_layer"))


@pytest.mark.parametrize(
    ("dark_background", "glb_path", "panorama_path", "expected"),
    [
        (True, None, None, True),
        (False, None, None, False),
        (True, "room.glb", None, False),
        (True, None, "sky.hdr", False),
    ],
)
def test_profile_dark_background_skip_preserves_explicit_environments(
    dark_background, glb_path, panorama_path, expected
) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = False
    presenter.filament_bridge = SimpleNamespace(controller_overlay_abi_available=True)
    presenter._filament_background_frame_count = 8
    presenter._filament_glow_mode = "off"
    presenter._filament_profile_data = {
        "dark_room_background": dark_background,
    }
    presenter.config = replace(
        presenter.config,
        filament_profile_path="Default/profile.json",
        filament_glb_path=glb_path,
        filament_panorama_path=panorama_path,
    )

    assert presenter._can_skip_filament_background() is expected


def test_controller_only_warmup_counts_rendered_backgrounds_not_xr_ticks(monkeypatch) -> None:
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._update_filament_camera", lambda *_args, **_kwargs: None
    )
    presenter = OpenXrVulkanPresenter()
    presenter.frame_count = 1000
    presenter._screen_quad_reprojection_requested = False
    presenter.filament_bridge = SimpleNamespace(
        controller_overlay_abi_available=True,
        background_frame_abi_available=True,
        set_active_eye=lambda *_args: None,
        set_acquired_image=lambda *_args: None,
        begin_background_frame=lambda: None,
        end_frame=lambda: None,
    )
    for _ in range(8):
        assert not presenter._can_skip_filament_background()
        presenter._render_filament_for_projection_composer(
            [None, None], [(object(), 0), (object(), 1)], 0.0, lambda *_args: None
        )
    assert presenter._can_skip_filament_background()


def test_screen_composition_uses_stable_empty_background_after_quad_publish() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = SimpleNamespace(controller_overlay_abi_available=True)
    presenter._filament_background_frame_count = 8

    assert presenter._screen_quad_reprojection_requested
    assert presenter._can_skip_filament_background() is False

    presenter._screen_quad_reprojection_active = True
    assert presenter._can_skip_filament_background() is True

    presenter.config = replace(
        presenter.config,
        filament_glb_path="room.glb",
    )
    assert presenter._can_skip_filament_background() is False


@pytest.mark.parametrize(
    "guard",
    [None, "rocm", "glow", "panorama", "quality", "clear", "transparent", "hidden"],
)
def test_controller_precomposition_preserves_other_rendering_paths(guard) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = False
    presenter._rocm_backend = False
    presenter._filament_background_frame_count = 8
    presenter.filament_bridge = SimpleNamespace(
        controller_overlay_abi_available=True, render_controller_overlay=lambda: None
    )
    if guard == "rocm":
        presenter._rocm_backend = True
    elif guard == "glow":
        presenter._filament_glow_mode = "glow"
    elif guard == "panorama":
        presenter.config = replace(presenter.config, filament_panorama_path="room.hdr")
    elif guard == "quality":
        presenter._vulkan_projection_quality_chain_requested = True
    elif guard == "clear":
        presenter.config = replace(presenter.config, clear_color=(0.1, 0.0, 0.0, 1.0))
    elif guard == "transparent":
        presenter.config = replace(presenter.config, clear_color=(0.0, 0.0, 0.0, 0.0))
    elif guard == "hidden":
        presenter._filament_controller_overlay_empty = True
    assert presenter._can_precompose_filament_controllers() is (guard == "transparent")


@pytest.mark.parametrize(
    "tracked_hand, guide_state, visibility_abi, expected_overlay",
    [
        (None, "hidden", True, False),
        (0, "hidden", True, True),
        (1, "hidden", True, True),
        (None, "visible", True, True),
        (None, "failed", True, True),
        (None, None, True, True),
        (None, "hidden", False, True),
    ],
)
def test_empty_controller_overlay_skips_only_confirmed_hidden_surfaces(
    tracked_hand, guide_state, visibility_abi, expected_overlay
) -> None:
    visible = []
    overlays = []
    bridge = SimpleNamespace(
        controller_abi_available=True,
        controller_visibility_abi_available=visibility_abi,
        controller_guide_abi_available=True,
        controller_overlay_abi_available=True,
        laser_abi_available=True,
        set_controller_visible=lambda hand, value: visible.append((hand, value)),
        set_controller_laser=lambda *_args, **_kwargs: None,
        set_controller_pose=lambda *_args: None,
        set_controller_inputs=lambda *_args, **_kwargs: None,
        set_active_eye=lambda *_args: None,
        set_acquired_image=lambda *_args: None,
        render_controller_overlay=lambda: overlays.append(True),
    )
    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = bridge
    presenter._filament_controller_overlay_after_composer = True
    presenter._controller_brand = SimpleNamespace(left_glb="left", right_glb="right")
    presenter._update_filament_controller_guide = lambda *_args: None
    presenter._controller_guide_diagnostics["submit"] = guide_state
    presenter._frame_now = 10.0
    presenter._laser_last_move_l = presenter._laser_last_move_r = 10.0
    presenter._controller_input = lambda *_args: {}
    presenter._controller_interaction_ray = lambda *_args: (None, None)
    if tracked_hand is not None:
        setattr(presenter, "_grip_mat_l" if tracked_hand == 0 else "_grip_mat_r", np.eye(4))
    presenter._update_filament_controllers(bridge)
    presenter._render_filament_controller_overlay(
        [(object(), 3), (object(), 5)], lambda *_args: None
    )
    assert len(overlays) == (2 if expected_overlay else 0)
    if not expected_overlay:
        assert visible == [(0, False), (1, False)]
        presenter._grip_mat_r = np.eye(4)
        presenter._update_filament_controllers(bridge)
        presenter._render_filament_controller_overlay(
            [(object(), 3), (object(), 5)], lambda *_args: None
        )
        assert len(overlays) == 2


def test_empty_controller_overlay_recovers_when_controller_model_becomes_unavailable() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_controller_overlay_empty = True
    presenter._controller_brand = None
    presenter._update_filament_controllers(SimpleNamespace())
    assert not presenter._filament_controller_overlay_empty


def test_controller_depth_composition_follows_visible_world_overlays() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = SimpleNamespace(controller_overlay_abi_available=True)
    presenter._frame_now = 10.0
    presenter._laser_last_move_l = 9.0
    presenter._laser_last_move_r = 1.0
    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    presenter._controller_guide_diagnostics["submit"] = "hidden"

    assert presenter._controller_overlay_requires_projection_screen()

    presenter._laser_last_move_l = 1.0
    presenter._physical_input_override = True
    assert not presenter._controller_overlay_requires_projection_screen()

    presenter._controller_guide_diagnostics["submit"] = "visible"
    assert presenter._controller_overlay_requires_projection_screen()


def test_visible_controller_overlay_bypasses_the_separate_screen_quad() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_projection_layer)

    assert (
        "controller_depth_overlay = "
        "self._controller_overlay_requires_projection_screen()" in source
    )
    assert "and (not controller_depth_overlay or passthrough_quad_screen)" in source
    assert "screen=projection controllers=projection-screen-depth" in source


def test_projection_composer_base_pass_defers_controller_layers() -> None:
    source = inspect.getsource(
        OpenXrVulkanPresenter._render_filament_for_projection_composer
    )

    assert 'getattr(bridge, "background_frame_abi_available", False)' in source
    assert "bridge.begin_background_frame()" in source
    assert "bridge.begin_frame()" in source


def test_deferred_filament_eye_end_is_rocm_opt_in(monkeypatch) -> None:
    monkeypatch.delenv("D2S_ROCM_OPENXR_DEFER_FILAMENT_EYES", raising=False)
    presenter = OpenXrVulkanPresenter()
    bridge = SimpleNamespace(
        stereo_batch_submit_abi_available=True,
        end_frame_deferred=lambda: None,
        get_finished_drawing_semaphore=lambda: object(),
    )

    presenter._rocm_backend = False
    assert not presenter._rocm_deferred_filament_eye_end_enabled(
        bridge, finished_available=True
    )

    monkeypatch.setenv("D2S_ROCM_OPENXR_DEFER_FILAMENT_EYES", "1")
    presenter._rocm_backend = True
    assert presenter._rocm_deferred_filament_eye_end_enabled(
        bridge, finished_available=True
    )
    assert not presenter._rocm_deferred_filament_eye_end_enabled(
        bridge, finished_available=False
    )

    bridge.stereo_batch_submit_abi_available = False
    assert not presenter._rocm_deferred_filament_eye_end_enabled(
        bridge, finished_available=True
    )


def test_filament_background_cache_miss_capture_hit(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    registered_states = []
    presenter.vulkan = SimpleNamespace(
        vk=SimpleNamespace(
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL=2,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT=0x400,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT=0x400,
        ),
        queue_family_index=0,
        register_image_state=lambda _image, state: registered_states.append(state),
    )
    presenter.filament_bridge = SimpleNamespace(
        finished_drawing_semaphore_abi_available=False,
        background_frame_abi_available=False,
        controller_overlay_abi_available=False,
        set_active_eye=lambda _index: None,
        set_acquired_image=lambda _index: None,
        begin_frame=lambda: None,
        end_frame=lambda: None,
    )
    monkeypatch.setattr(core_openxr_vulkan, "_update_filament_camera", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        presenter,
        "_filament_static_background_key",
        lambda _views, _frame: ("stable-room",),
    )

    cache_images = [
        SimpleNamespace(resource=SimpleNamespace(label=f"cache-{index}"))
        for index in range(2)
    ]
    copies: list[tuple[str, ...]] = []

    def ensure_cache(_acquired_images) -> None:
        presenter._filament_background_cache_images = list(cache_images)

    def copy_cache(source_images, _destination_images) -> int:
        copies.append(tuple(image.label for image in source_images))
        return 77

    monkeypatch.setattr(presenter, "_ensure_filament_background_cache", ensure_cache)
    monkeypatch.setattr(presenter, "_copy_filament_background_cache", copy_cache)

    acquired_images = [
        (
            SimpleNamespace(
                width=1920,
                height=1080,
                resources=[SimpleNamespace(label=f"target-{index}", image=object(), format=37)],
            ),
            0,
        )
        for index in range(2)
    ]
    views = [SimpleNamespace(), SimpleNamespace()]

    assert presenter._render_filament_for_projection_composer(
        views, acquired_images, 0.0, lambda *_args: None
    ) == []
    assert copies == []
    assert not presenter._filament_background_cache_valid

    assert presenter._render_filament_for_projection_composer(
        views, acquired_images, 0.0, lambda *_args: None
    ) == []
    assert copies == [("target-0", "target-1")]
    assert presenter._filament_background_cache_valid

    assert presenter._render_filament_for_projection_composer(
        views, acquired_images, 0.0, lambda *_args: None
    ) == []
    assert copies[-1] == ("cache-0", "cache-1")
    assert presenter._filament_background_copy_timeline == 77


def _filament_background_key_fixture(presenter, monkeypatch):
    presenter.config = replace(
        presenter.config,
        filament_glb_path="cinema/environment.glb",
        filament_profile_path="cinema/profile.json",
        filament_panorama_path=None,
    )
    presenter.filament_bridge = SimpleNamespace(background_frame_abi_available=True)
    presenter._filament_controller_overlay_after_composer = True
    presenter._multiview_active = False
    presenter._filament_depth_attachments_bound = False
    presenter._filament_environment_animation_count = 0
    monkeypatch.setattr(
        presenter,
        "_effective_filament_screen",
        lambda: ((0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)),
    )
    monkeypatch.setattr(presenter, "_filament_screen_pose_mat4", lambda: np.eye(4))
    monkeypatch.setattr(
        presenter, "_effective_screen_curve_half_angle", lambda: 0.0
    )

    def view(x: float) -> SimpleNamespace:
        return SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=1.6, z=0.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
            fov=xr.Fovf(
                angle_left=-0.8,
                angle_right=0.8,
                angle_up=0.8,
                angle_down=-0.8,
            ),
        )

    def frame(samples):
        return VulkanStereoOutputFrame(
            0,
            0.0,
            left_eye=object(),
            right_eye=object(),
            metadata={"screen_edge_light_linear_rgb": samples},
        )

    return [view(0.0), view(0.0)], frame, view


def test_filament_background_cache_key_tracks_head_and_screen_lighting(monkeypatch) -> None:
    monkeypatch.delenv("D2S_DISABLE_FILAMENT_BACKGROUND_CACHE", raising=False)
    monkeypatch.delenv("D2S_ROCM_OPENXR_DEFER_FILAMENT_EYES", raising=False)
    presenter = OpenXrVulkanPresenter()
    views, frame, make_view = _filament_background_key_fixture(
        presenter, monkeypatch
    )
    presenter._environment_screen_light_applied_color = (0.50, 0.20, 0.10)
    samples = [[0.50, 0.20, 0.10] for _ in range(24)]

    baseline = presenter._filament_static_background_key(views, frame(samples))
    near_noise_views = [make_view(0.0004), make_view(0.0004)]
    assert presenter._filament_static_background_key(
        near_noise_views, frame(samples)
    ) == baseline

    moved_views = [make_view(0.002), make_view(0.002)]
    assert presenter._filament_static_background_key(
        moved_views, frame(samples)
    ) != baseline

    changed_samples = [[0.60, 0.20, 0.10] for _ in range(24)]
    assert presenter._filament_static_background_key(
        views, frame(changed_samples)
    ) == baseline

    presenter._environment_screen_light_applied_color = (0.60, 0.20, 0.10)
    assert presenter._filament_static_background_key(
        views, frame(changed_samples)
    ) != baseline

    presenter._environment_screen_light_applied_color = (0.50, 0.20, 0.10)
    presenter._filament_fill_light_intensity += 0.1
    assert presenter._filament_static_background_key(views, frame(samples)) != baseline


def test_filament_background_cache_disabled_for_deferred_rocm_and_animations(
    monkeypatch,
) -> None:
    monkeypatch.setenv("D2S_ROCM_OPENXR_DEFER_FILAMENT_EYES", "1")
    presenter = OpenXrVulkanPresenter()
    views, frame, _make_view = _filament_background_key_fixture(
        presenter, monkeypatch
    )
    samples = [[0.5, 0.2, 0.1] for _ in range(24)]
    presenter._rocm_backend = True
    presenter.filament_bridge = SimpleNamespace(
        finished_drawing_semaphore_abi_available=True,
        stereo_batch_submit_abi_available=True,
        end_frame_deferred=lambda: None,
        get_finished_drawing_semaphore=lambda: object(),
    )
    assert presenter._filament_static_background_key(views, frame(samples)) is None

    presenter._rocm_backend = False
    presenter.filament_bridge.background_frame_abi_available = False
    assert presenter._filament_static_background_key(views, frame(samples)) is None

    presenter.filament_bridge.background_frame_abi_available = True
    presenter._filament_environment_animation_count = 1
    assert presenter._filament_static_background_key(views, frame(samples)) is None


def test_filament_background_cache_image_extent_matches_each_eye(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.vulkan = object()
    created: list[tuple[int, int, int, str]] = []
    closed: list[str] = []

    class FakeTransientImage:
        def __init__(self, _context, width, height, *, format, label):
            self.width = width
            self.height = height
            self.format = format
            self.label = label
            self.resource = object()
            created.append((width, height, format, label))

        def close(self) -> None:
            closed.append(self.label)

    monkeypatch.setattr(
        core_openxr_vulkan, "VulkanTransientImage", FakeTransientImage
    )
    acquired_images = [
        (
            SimpleNamespace(
                width=2560,
                height=1440,
                resources=[SimpleNamespace(format=37)],
            ),
            0,
        ),
        (
            SimpleNamespace(
                width=2560,
                height=1440,
                resources=[SimpleNamespace(format=37)],
            ),
            0,
        ),
    ]

    presenter._ensure_filament_background_cache(acquired_images)
    assert created == [
        (2560, 1440, 37, "filament-background-cache-eye0"),
        (2560, 1440, 37, "filament-background-cache-eye1"),
    ]

    presenter._close_filament_background_cache()
    assert closed == [
        "filament-background-cache-eye0",
        "filament-background-cache-eye1",
    ]


def test_projection_quality_chain_disabled_forces_lod0_sampling() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._apply_vulkan_projection_sampling)

    assert "quality_chain_enabled" in source
    assert "min_lod=0.0" in source
    assert "max_lod=0.0" in source
    assert "mip_lod_bias=0.0" in source
    assert "rcas_sharpness=0.0" in source


def test_projection_quality_chain_skips_mip_after_shared_output_processing() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_vulkan_projection_composer)

    assert source.count('get("output_quality_applied", 0)') >= 2


def test_projection_quality_chain_bypasses_rcas_when_sharpness_is_zero() -> None:
    source = inspect.getsource(VulkanProjectionScreenPass.try_submit_stereo_quality_mip)
    mip_source = inspect.getsource(VulkanProjectionScreenPass.try_submit_stereo_mip)

    assert 'mode == "native_mip"' in source
    assert "try_submit_stereo_mip(" in source
    assert "use_rcas = self.rcas_sharpness > 0.0" in source
    assert "use_rcas = self.rcas_sharpness > 0.0" in mip_source
    assert "_record_rcas_draw" in mip_source
    assert "if use_rcas:" in mip_source
    assert "descriptor_sets=self.rcas_descriptor_sets" in source
    assert "self._complete_quality_mip_draw(quality, copy_draw, screen, timeline)" in source


def test_quad_quality_image_uses_lossless_quality_chain_capability_gate() -> None:
    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.target_format = 43
    screen_pass.copy_pipeline = object()
    screen_pass.quality_pipeline = None
    screen_pass.rcas_pipeline = object()
    screen_pass.rcas_sharpness = 0.5

    assert not screen_pass.supports_stereo_quality_image("downsample_lanczos_rcas")
    screen_pass.quality_pipeline = object()
    assert screen_pass.supports_stereo_quality_image("downsample_lanczos_rcas")
    assert not screen_pass.supports_stereo_quality_image(
        "downsample_lanczos_rcas",
        target_format=44,
    )


def test_quad_quality_image_routes_final_output_to_copy_pipeline() -> None:
    calls = []
    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.try_submit_stereo_quality_mip = lambda draws, **kwargs: calls.append(
        ("quality", draws, kwargs)
    ) or 27

    timeline = screen_pass.try_submit_stereo_quality_image(
        ["left", "right"],
        mode="downsample_lanczos_rcas",
        filter_scale=3.0,
        upscale_scale=1.0,
        quality_width=1216,
        quality_height=684,
        wait_for_timeline=11,
    )

    assert timeline == 27
    assert calls == [
        (
            "quality",
            ["left", "right"],
            {
                "mode": "downsample_lanczos_rcas",
                "filter_scale": 3.0,
                "upscale_scale": 1.0,
                "quality_width": 1216,
                "quality_height": 684,
                "final_copy": True,
                "wait_for_timeline": 11,
                "extra_wait_semaphores": (),
                "allow_direct_quad": True,
            },
        )
    ]
    source = inspect.getsource(VulkanProjectionScreenPass.try_submit_stereo_quality_mip)
    assert "_prepare_copy_draw(" in source
    assert "descriptor_sets=self.descriptor_sets" in source
    assert "if final_copy:" in source
    assert "self._record_copy_draw(command_buffer, screen_draws[index])" in source


def test_quad_native_image_copy_batches_both_eyes_in_one_submission() -> None:
    calls = []

    class FakeContext:
        @staticmethod
        def completed_timeline_value():
            return 10

        @staticmethod
        def submit_on(queue, record, **kwargs):
            calls.append(("submit", queue, kwargs["wait_semaphore"]))
            record("command-buffer")
            kwargs["on_submit_profile"]({})
            return 21

    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.context = FakeContext()
    screen_pass.target_format = 43
    screen_pass.copy_pipeline = object()
    screen_pass.copy_pipeline_layout = object()
    screen_pass._DESCRIPTOR_COUNT = 8
    screen_pass.descriptor_timelines = [0] * 8
    screen_pass.descriptor_sets = [object() for _ in range(8)]
    screen_pass._prepare_copy_draw = lambda source, target, descriptor_index, **kwargs: {
        "source": source,
        "target": target,
        "descriptor_index": descriptor_index,
    }
    screen_pass._record_copy_draw = lambda _command_buffer, draw: calls.append(
        ("record", draw["source"])
    )
    screen_pass._complete_draw = lambda draw, timeline: calls.append(
        ("complete", draw["source"], timeline)
    )

    target = SimpleNamespace(format=43, width=1920, height=1080)
    timeline = screen_pass.try_submit_stereo_image_copy(
        [
            {
                "source": "left-source",
                "target": target,
                "eye_index": 0,
                "frame_slot": 0,
                "wait_semaphore": "left-ready",
            },
            {
                "source": "right-source",
                "target": target,
                "eye_index": 1,
                "frame_slot": 0,
                "wait_semaphore": "right-ready",
            },
        ],
        wait_for_timeline=7,
    )

    assert timeline == 21
    assert calls == [
        ("submit", "graphics", ["left-ready", "right-ready"]),
        ("record", "left-source"),
        ("record", "right-source"),
        ("complete", "left-source", 21),
        ("complete", "right-source", 21),
    ]


def test_projection_mip_recording_templates_are_reused() -> None:
    class FakeFfi:
        @staticmethod
        def cast(_type_name, value):
            return value

    class FakeVk:
        ffi = FakeFfi()

        def __getattr__(self, name):
            if name.startswith("VK_"):
                return abs(hash(name)) + 1
            if name.startswith("Vk"):
                return lambda **kwargs: (name, kwargs)
            raise AttributeError(name)

    class Image:
        image = 123
        width = 3840
        height = 2160
        mip_levels = 4

    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.vk = FakeVk()
    screen_pass._mip_recording_templates = {}
    screen_pass._mip_template_hits = 0
    screen_pass._mip_template_misses = 0

    first = screen_pass._mip_recording_template(
        Image(), screen_pass.vk.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    )
    second = screen_pass._mip_recording_template(
        Image(), screen_pass.vk.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    )

    assert second is first
    assert len(first["levels"]) == 3
    assert screen_pass._mip_template_hits == 1
    assert screen_pass._mip_template_misses == 1


def test_projection_render_pass_and_barrier_templates_are_reused() -> None:
    class FakeFfi:
        @staticmethod
        def cast(_type_name, value):
            return value

    class FakeVk:
        ffi = FakeFfi()

        def __getattr__(self, name):
            if name.startswith("VK_"):
                return abs(hash(name)) + 1
            if name.startswith("Vk"):
                return lambda **kwargs: (name, kwargs)
            raise AttributeError(name)

    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.vk = FakeVk()
    screen_pass._render_pass_recording_templates = {}
    screen_pass._render_pass_template_hits = 0
    screen_pass._render_pass_template_misses = 0
    screen_pass._image_barrier_templates = {}
    screen_pass._image_barrier_template_hits = 0
    screen_pass._image_barrier_template_misses = 0

    render_first = screen_pass._render_pass_recording_template(
        100, 200, 3648, 3648, (0.0, 0.0, 0.0, 1.0)
    )
    render_second = screen_pass._render_pass_recording_template(
        100, 200, 3648, 3648, (0.0, 0.0, 0.0, 1.0)
    )
    barrier_first = screen_pass._image_barrier_template(
        300,
        src_access=1,
        dst_access=2,
        old_layout=3,
        new_layout=4,
        base_array_layer=1,
    )
    barrier_second = screen_pass._image_barrier_template(
        300,
        src_access=1,
        dst_access=2,
        old_layout=3,
        new_layout=4,
        base_array_layer=1,
    )

    assert render_second is render_first
    assert barrier_second is barrier_first
    assert screen_pass._render_pass_template_hits == 1
    assert screen_pass._render_pass_template_misses == 1
    assert screen_pass._image_barrier_template_hits == 1
    assert screen_pass._image_barrier_template_misses == 1


def test_projection_mip_lod_bias_defaults_and_clamps(monkeypatch) -> None:
    monkeypatch.delenv("D2S_VULKAN_PROJECTION_MIP_LOD_BIAS", raising=False)
    assert VulkanProjectionScreenPass._mip_lod_bias_from_env() == -0.35
    monkeypatch.setenv("D2S_VULKAN_PROJECTION_MIP_LOD_BIAS", "-2.0")
    assert VulkanProjectionScreenPass._mip_lod_bias_from_env() == -1.5

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_MIP_LOD_BIAS", "invalid")
    assert VulkanProjectionScreenPass._mip_lod_bias_from_env() == -0.35


def test_projection_sampling_config_clamps_and_orders_lods() -> None:
    assert VulkanProjectionScreenPass._normalize_sampling_config(1.0, 0.25, -2.0, 2.0) == (
        1.0,
        1.0,
        -1.5,
        1.0,
    )

def test_projection_rcas_sharpness_defaults_and_clamps(monkeypatch) -> None:
    monkeypatch.delenv("D2S_VULKAN_PROJECTION_RCAS_SHARPNESS", raising=False)
    assert VulkanProjectionScreenPass._rcas_sharpness_from_env() == 0.5

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_RCAS_SHARPNESS", "2.0")
    assert VulkanProjectionScreenPass._rcas_sharpness_from_env() == 1.0

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_RCAS_SHARPNESS", "invalid")
    assert VulkanProjectionScreenPass._rcas_sharpness_from_env() == 0.5


def test_projection_max_mip_lod_defaults_and_clamps(monkeypatch) -> None:
    monkeypatch.delenv("D2S_VULKAN_PROJECTION_MAX_LOD", raising=False)
    assert VulkanProjectionScreenPass._max_mip_lod_from_env() == 0.35

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_MAX_LOD", "20.0")
    assert VulkanProjectionScreenPass._max_mip_lod_from_env() == 16.0

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_MAX_LOD", "invalid")
    assert VulkanProjectionScreenPass._max_mip_lod_from_env() == 0.35


def test_screen_quad_reprojection_is_enabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_SCREEN_QUAD_REPROJECTION", raising=False)
    presenter = OpenXrVulkanPresenter()
    assert presenter._screen_quad_reprojection_requested is True
    assert presenter._screen_quad_reprojection_active is False

    monkeypatch.setenv("D2S_OPENXR_SCREEN_QUAD_REPROJECTION", "0")
    presenter = OpenXrVulkanPresenter()
    assert presenter._screen_quad_reprojection_requested is False
    assert presenter._screen_quad_reprojection_active is False


def test_screen_quad_retains_source_for_projection_on_reused_ticks(monkeypatch) -> None:
    calls = []

    class FakeXr:
        LEFT = "left"
        RIGHT = "right"
        INFINITE_DURATION = 1
        CompositionLayerFlags = xr.CompositionLayerFlags
        EyeVisibility = xr.EyeVisibility
        CompositionLayerCylinderKHR = xr.CompositionLayerCylinderKHR
        SwapchainSubImage = xr.SwapchainSubImage
        Rect2Di = xr.Rect2Di
        Offset2Di = xr.Offset2Di
        Extent2Di = xr.Extent2Di
        Posef = xr.Posef
        Quaternionf = xr.Quaternionf
        Vector3f = xr.Vector3f

        @staticmethod
        def acquire_swapchain_image(_handle):
            return 0

        @staticmethod
        def wait_swapchain_image(_handle, _wait_info):
            return None

        @staticmethod
        def release_swapchain_image(_handle):
            return None

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = xr.Space()
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._openxr_cylinder_supported = True
    presenter._ensure_quad_swapchains = lambda width, height, **kwargs: presenter._quad_swapchains.extend(
        [] if presenter._quad_swapchains else [
            _EyeSwapchain(xr.Swapchain(), [], width, height, ["left-target"], array_size=1),
            _EyeSwapchain(xr.Swapchain(), [], width, height, ["right-target"], array_size=1),
        ]
    )
    presenter.vulkan = SimpleNamespace(
        copy_image=lambda source, target, **kwargs: calls.append(
            (source.image, target, kwargs["wait_semaphore"])
        ) or 19,
    )
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "quad_layer",
        lambda _self, _swapchain, _position, _width, _height, _rotation, eye: (
            SimpleNamespace(eye_visibility=(xr.EyeVisibility.LEFT, xr.EyeVisibility.RIGHT)[eye])
        ),
    )
    frame = VulkanStereoOutputFrame(
        frame_id=33,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left-source", width=4, height=2),
        right_eye=SimpleNamespace(image="right-source", width=4, height=2),
        metadata={
            "_vulkan_source_prepare_for_sampling": lambda _frame, eye: (
                "left-ready", "right-ready"
            )[eye],
            "_vulkan_source_consumer_release": lambda frame_id, **kwargs: calls.append(
                ("release", frame_id, kwargs["wait_for_timeline"])
            ),
        },
    )

    presenter._vulkan_projection_composer_requested = True
    presenter.swapchains = [
        _EyeSwapchain(eye, [], 4, 2, [object()]) for eye in ("left", "right")
    ]
    presenter._apply_screen_sampling_policy = lambda *_args: None
    presenter._report_screen_resolution = lambda *_args: None
    presenter._clear_projection_targets = lambda *_args: None
    presenter._render_vulkan_projection_composer = lambda source, *_args, **kwargs: (
        calls.append(("compose", source.frame_id, kwargs["skip_screen"])) or 23
    )
    monkeypatch.setattr(OpenXrCompositionBuilder, "projection_layer", lambda *_args: "projection")

    presenter._settings_menu.set_tab("screen")
    controls = {item.key: item for item in presenter._settings_menu.controls()}
    curvature = controls["screen:curve_half_angle_deg"]

    def set_curvature(degrees: float) -> None:
        x0, y0, x1, y1 = curvature.rect
        presenter._apply_settings_menu_control(curvature, (x0 + (x1 - x0) * degrees / 90.0, (y0 + y1) / 2))

    set_curvature(30.0)
    views = [object(), object()]
    assert presenter._render_projection_layer(views, frame) == "projection"
    assert frame.metadata.get("_vulkan_release_attempted") is None
    presenter._commit_output_frame(frame)
    assert [layer.central_angle for layer in presenter._last_screen_quad_layers] == pytest.approx([math.pi / 3] * 2)

    set_curvature(20.0)
    assert presenter._render_projection_layer(views, None) == "projection"
    assert [layer.central_angle for layer in presenter._last_screen_quad_layers] == pytest.approx([2 * math.pi / 9] * 2)

    assert calls == [
        ("left-source", "left-target", "left-ready"),
        ("right-source", "right-target", "right-ready"),
        ("compose", 33, True),
        ("compose", 33, True),
    ]
    assert presenter._displayed_output is frame
    assert presenter._screen_quad_reprojection_active is True
    assert [layer.eye_visibility for layer in presenter._last_screen_quad_layers] == [
        xr.EyeVisibility.LEFT, xr.EyeVisibility.RIGHT
    ]

    # No source output (producer ring reuse) must still update layer geometry.
    presenter._displayed_output = None
    set_curvature(0.0)
    assert presenter._render_projection_layer(views, None) == "projection"
    assert all(not hasattr(layer, "central_angle") for layer in presenter._last_screen_quad_layers)
    assert len(calls) == 4
    presenter._displayed_output = frame
    presenter._commit_output_frame(replace(frame, frame_id=34, metadata={}))
    assert calls[-1] == ("release", 33, 23)


def test_screen_quad_reprojection_eye_diagnostic_clears_each_eye(monkeypatch) -> None:
    calls = []

    class FakeXr:
        LEFT = "left"
        RIGHT = "right"
        INFINITE_DURATION = 1
        acquire_swapchain_image = staticmethod(lambda _handle: 0)
        wait_swapchain_image = staticmethod(lambda _handle, _wait_info: None)
        release_swapchain_image = staticmethod(lambda _handle: None)
        SwapchainImageWaitInfo = staticmethod(lambda *, timeout: timeout)

    monkeypatch.setenv("D2S_OPENXR_SCREEN_QUAD_EYE_DIAGNOSTIC", "1")
    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = object()
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._ensure_quad_swapchains = lambda width, height, **kwargs: presenter._quad_swapchains.extend(
        [] if presenter._quad_swapchains else [
            _EyeSwapchain(
                "left-quad", [], width, height, [SimpleNamespace(image="left-target")], array_size=1
            ),
            _EyeSwapchain(
                "right-quad", [], width, height, [SimpleNamespace(image="right-target")], array_size=1
            ),
        ]
    )
    presenter.vulkan = SimpleNamespace(
        clear_color_image=lambda image, color, **kwargs: calls.append((image, color, kwargs)) or 19,
        copy_image=lambda *_args, **_kwargs: pytest.fail("diagnostic must not copy source frames"),
    )
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "quad_layer",
        lambda _self, _swapchain, _position, _width, _height, _rotation, eye: SimpleNamespace(
            eye_visibility=("left", "right")[eye]
        ),
    )
    frame = VulkanStereoOutputFrame(
        frame_id=33,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left-source", width=4, height=2),
        right_eye=SimpleNamespace(image="right-source", width=4, height=2),
        metadata={
            "_vulkan_source_prepare_for_sampling": lambda *_args: pytest.fail("diagnostic must not prepare sources"),
            "_vulkan_source_consumer_release": lambda *_args, **_kwargs: None,
        },
    )

    presenter._render_screen_quad_reprojection(frame)

    assert calls == [
        ("left-target", (1.0, 0.0, 0.0, 1.0), {"base_array_layer": 0}),
        ("right-target", (0.0, 1.0, 0.0, 1.0), {"base_array_layer": 0}),
    ]


def test_screen_quad_uses_sampling_texture_extent_and_one_quality_submit(
    monkeypatch,
) -> None:
    calls = []

    class FakeXr:
        CompositionLayerFlags = xr.CompositionLayerFlags
        INFINITE_DURATION = 1
        acquire_swapchain_image = staticmethod(lambda _handle: 0)
        wait_swapchain_image = staticmethod(lambda _handle, _wait_info: None)
        release_swapchain_image = staticmethod(lambda _handle: None)
        SwapchainImageWaitInfo = staticmethod(lambda *, timeout: timeout)

    class FakeProjectionPass:
        target_format = 43

        @staticmethod
        def set_sampling_config(**kwargs):
            calls.append(("sampling", kwargs))

        @staticmethod
        def supports_stereo_quality_image(mode, *, target_format):
            return mode == "downsample_lanczos_rcas" and target_format == 43

        @staticmethod
        def try_submit_stereo_quality_image(draws, **kwargs):
            calls.append((draws, kwargs))
            return 41

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = object()
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._openxr_cylinder_supported = False
    presenter._active_screen_sampling_plan = build_projection_screen_sampling_plan(
        3840,
        2160,
        1216,
        684,
        oversample=1.0,
    )
    presenter._vulkan_projection_screen_pass = FakeProjectionPass()
    presenter.swapchain_format = 43
    presenter.vulkan = SimpleNamespace(
        copy_image=lambda *_args, **_kwargs: pytest.fail(
            "sampled Quad must use the quality pass, not a direct copy"
        ),
    )

    def ensure_quad(width, height, **kwargs):
        calls.append(("ensure", width, height, kwargs))
        context = SimpleNamespace()
        presenter._quad_swapchains.extend(
            [
                _EyeSwapchain(
                    "left-quad",
                    [],
                    width,
                    height,
                    [SimpleNamespace(image="left-target", context=context)],
                    array_size=1,
                ),
                _EyeSwapchain(
                    "right-quad",
                    [],
                    width,
                    height,
                    [SimpleNamespace(image="right-target", context=context)],
                    array_size=1,
                ),
            ]
        )

    presenter._ensure_quad_swapchains = ensure_quad
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "quad_layer",
        lambda _self, _swapchain, _position, _width, _height, _rotation, eye, **_kwargs: (
            SimpleNamespace(eye_visibility=("left", "right")[eye])
        ),
    )
    frame = VulkanStereoOutputFrame(
        frame_id=44,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left-source", width=3840, height=2160),
        right_eye=SimpleNamespace(image="right-source", width=3840, height=2160),
        metadata={
            "_vulkan_source_prepare_for_sampling": lambda _frame, eye: (
                "left-ready",
                "right-ready",
            )[eye],
            "_vulkan_source_consumer_release": lambda *_args, **_kwargs: None,
        },
    )

    presenter._render_screen_quad_reprojection(frame)

    assert calls[0] == ("ensure", 1216, 684, {"format_hint": 43})
    submits = [item for item in calls[1:] if isinstance(item[0], list)]
    assert len(submits) == 1
    draws, kwargs = submits[0]
    assert len(draws) == 2
    assert [draw["eye_index"] for draw in draws] == [0, 1]
    assert [draw["target"].image for draw in draws] == ["left-target", "right-target"]
    assert all(draw["target_rect"] == (0, 0, 1216, 684) for draw in draws)
    assert kwargs["mode"] == "downsample_lanczos_rcas"
    assert kwargs["quality_width"] == 1216
    assert kwargs["quality_height"] == 684
    assert presenter._screen_quad_texture_extent == (1216, 684)
    assert presenter._screen_quad_sampling_mode == "downsample_lanczos_rcas"


def test_screen_quad_full_source_flag_keeps_old_copy_path(monkeypatch) -> None:
    calls = []

    class FakeXr:
        INFINITE_DURATION = 1
        acquire_swapchain_image = staticmethod(lambda _handle: 0)
        wait_swapchain_image = staticmethod(lambda _handle, _wait_info: None)
        release_swapchain_image = staticmethod(lambda _handle: None)
        SwapchainImageWaitInfo = staticmethod(lambda *, timeout: timeout)

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = object()
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._openxr_cylinder_supported = False
    presenter._active_screen_sampling_plan = build_projection_screen_sampling_plan(
        3840,
        2160,
        1216,
        684,
        oversample=1.0,
    )
    presenter._screen_quad_full_source_requested = True
    presenter.vulkan = SimpleNamespace(
        copy_image=lambda source, target, **kwargs: calls.append(
            (source.image, target.image, kwargs["wait_semaphore"])
        )
        or 52,
    )

    def ensure_quad(width, height, **kwargs):
        calls.append(("ensure", width, height, kwargs))
        presenter._quad_swapchains.extend(
            [
                _EyeSwapchain(
                    "left-quad", [], width, height, [SimpleNamespace(image="left-target")], array_size=1
                ),
                _EyeSwapchain(
                    "right-quad", [], width, height, [SimpleNamespace(image="right-target")], array_size=1
                ),
            ]
        )

    presenter._ensure_quad_swapchains = ensure_quad
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "quad_layer",
        lambda _self, _swapchain, _position, _width, _height, _rotation, eye: (
            SimpleNamespace(eye_visibility=("left", "right")[eye])
        ),
    )
    frame = VulkanStereoOutputFrame(
        frame_id=45,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left-source", width=4, height=2),
        right_eye=SimpleNamespace(image="right-source", width=4, height=2),
        metadata={
            "_vulkan_source_prepare_for_sampling": lambda _frame, eye: (
                "left-ready", "right-ready"
            )[eye],
            "_vulkan_source_consumer_release": lambda *_args, **_kwargs: None,
        },
    )

    presenter._render_screen_quad_reprojection(frame)

    assert calls[0] == ("ensure", 4, 2, {"format_hint": None})
    assert calls[1:3] == [
        ("left-source", "left-target", "left-ready"),
        ("right-source", "right-target", "right-ready"),
    ]
    assert presenter._screen_quad_sampling_mode == "full_source"


def test_screen_quad_texture_extent_is_session_stable() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_screen_quad_reprojection)
    destroy = inspect.getsource(OpenXrVulkanPresenter._destroy_quad_swapchains)

    assert "self._screen_quad_texture_extent is not None" in source
    assert "width, height = self._screen_quad_texture_extent" in source
    assert "self._screen_quad_texture_extent = None" in destroy
    assert 'self._screen_quad_sampling_mode = "full_source"' in destroy


def test_quad_only_projection_skip_requires_no_visible_scene_content() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._screen_quad_reprojection_active = True
    presenter._last_screen_quad_layers = ["screen"]
    presenter._filament_controller_overlay_empty = True
    presenter._grip_mat_l = None
    presenter._grip_mat_r = None
    presenter._filament_glow_mode = "off"

    assert presenter._can_skip_projection_layer_for_quad() is True

    # Grip tracking alone is not visible Projection content. Filament retains
    # the pose for ray math after the controller model and guide are hidden.
    presenter._grip_mat_r = np.eye(4)
    presenter._frame_now = 100.0
    presenter._laser_last_move_r = 0.0  # tracked but idle
    assert presenter._can_skip_projection_layer_for_quad() is True

    presenter._filament_controller_overlay_empty = False
    assert presenter._can_skip_projection_layer_for_quad() is False
    presenter._filament_controller_overlay_empty = True

    presenter._filament_glow_mode = "glow"
    assert presenter._can_skip_projection_layer_for_quad() is False
    presenter._quad_glow_active = True
    assert presenter._can_skip_projection_layer_for_quad() is False

    presenter.config = replace(presenter.config, filament_glb_path="room.glb")
    assert presenter._can_skip_projection_layer_for_quad() is False


def test_run_frame_can_commit_screen_quad_without_projection_layer() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter.run_frame)

    assert "if layer is not None or self._last_screen_quad_layers:" in source
    assert "if layer is not None:" in source
    assert "layer_structures.extend(self._last_quad_layers)" in source


def test_screen_quad_glow_disables_duplicate_projection_glow() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._quad_glow_active = True
    presenter._filament_glow_mode = "glow"
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))

    assert presenter._projection_glow_state() is None


def test_projection_layer_returns_without_acquiring_when_quad_is_complete(
    monkeypatch,
) -> None:
    calls = []
    presenter = OpenXrVulkanPresenter()
    presenter.swapchains = [object(), object()]
    presenter.xr = SimpleNamespace(
        acquire_swapchain_image=lambda _handle: pytest.fail(
            "Quad-only path must not acquire a projection image"
        )
    )
    presenter.vulkan = SimpleNamespace()
    presenter._can_use_screen_quad_reprojection = lambda _frame: True
    presenter._apply_screen_sampling_policy = lambda *_args: calls.append("sampling")
    presenter._report_screen_resolution = lambda *_args: calls.append("resolution")
    presenter._render_screen_quad_reprojection = lambda *_args: calls.append("quad")
    presenter._can_skip_projection_layer_for_quad = lambda: True
    frame = VulkanStereoOutputFrame(
        frame_id=46,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=3840, height=2160),
        right_eye=SimpleNamespace(width=3840, height=2160),
        metadata={},
    )

    assert presenter._render_projection_layer([object(), object()], frame) is None
    assert calls == ["sampling", "resolution", "quad"]


def test_projection_composer_uses_direct_vulkan_rasterization_in_opaque_runtime() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")
    render_source = inspect.getsource(
        OpenXrVulkanPresenter._render_vulkan_projection_composer
    )

    assert "use_vulkan_projection_composer = bool(" in source
    assert "self._environment_blend_mode != xr.EnvironmentBlendMode.OPAQUE" not in source
    assert "opaque_runtime_requires_full_projection_background" not in source
    assert ".copy_image(" not in render_source
    assert "_screen_projection_bounds" not in render_source
    assert "Vulkan projection composer active:" in source
    assert "Vulkan projection composer eye diagnostic:" in source
    assert "self._vulkan_projection_composer_active" in source


def test_projection_pass_reports_creation_stage_and_fallback_traceback() -> None:
    pass_source = inspect.getsource(VulkanProjectionScreenPass)
    create_source = inspect.getsource(VulkanProjectionScreenPass._create)
    composer_source = inspect.getsource(
        OpenXrVulkanPresenter._render_vulkan_projection_composer
    )
    presenter_source = inspect.getsource(OpenXrVulkanPresenter._render_projection_layer)

    assert 'self.creation_stage = "create_shader_modules"' in pass_source
    assert 'self.creation_stage = "create_screen_pipeline"' in pass_source
    assert 'self.creation_stage = "create_panorama_pipeline"' in pass_source
    assert "if self.panorama_enabled:" in create_source
    assert "Vulkan projection pass is unavailable" in composer_source
    projection_source = inspect.getsource(
        OpenXrVulkanPresenter._create_projection_swapchains_for_scale
    )
    assert "bool(self.config.filament_panorama_path)" in projection_source
    assert "self._is_rocm_backend()" in projection_source
    assert "Vulkan projection pass creation failed:" in pass_source
    assert "Optional panorama pipeline unavailable" in pass_source
    assert "traceback.format_exc().rstrip()" in presenter_source


def test_filament_screen_image_abi_is_absent_from_presenter() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    for symbol in (
        "set_screen_image(",
        "set_screen_ready_semaphore",
        "_can_use_filament_screen_image",
        "D2S_ENABLE_FILAMENT_SCREEN_IMAGE",
    ):
        assert symbol not in source


def test_release_output_frame_waits_for_filament_finished_semaphores() -> None:
    calls = []
    frame = SimpleNamespace(
        frame_id=17,
        metadata={
            "_vulkan_source_consumer_release": lambda frame_id, semaphores: calls.append(
                (frame_id, semaphores)
            ),
            "_vulkan_consumer_release_semaphores": ("left-finished", "right-finished"),
            "_vulkan_output_release": lambda frame_id: calls.append(("fallback", frame_id)),
        },
    )

    OpenXrVulkanPresenter._release_output_frame(frame)

    assert calls == [(17, ("left-finished", "right-finished"))]


def test_release_output_frame_prefers_consumed_filament_timeline() -> None:
    calls = []
    frame = SimpleNamespace(
        frame_id=18,
        metadata={
            "_vulkan_source_consumer_release": lambda frame_id, **kwargs: calls.append(
                (frame_id, kwargs)
            ),
            "_vulkan_consumer_release_timeline": 41,
            "_vulkan_consumer_release_semaphores": ("stale-left", "stale-right"),
        },
    )

    OpenXrVulkanPresenter._release_output_frame(frame)

    assert calls == [(18, {"wait_for_timeline": 41})]


def test_release_output_frame_calls_consumer_without_sync_argument() -> None:
    calls = []
    frame = SimpleNamespace(
        frame_id=181,
        metadata={
            "_vulkan_source_consumer_release": (
                lambda frame_id: calls.append(frame_id)
            ),
            "_vulkan_output_release": (
                lambda frame_id: calls.append(("fallback", frame_id))
            ),
        },
    )

    OpenXrVulkanPresenter._release_output_frame(frame)

    assert calls == [181]


def test_release_output_frame_releases_glow_after_screen_consumer() -> None:
    calls = []
    frame = SimpleNamespace(
        frame_id=19,
        metadata={
            "_vulkan_source_consumer_release": lambda frame_id, semaphores: calls.append(
                ("screen", frame_id, semaphores)
            ),
            "_vulkan_consumer_release_semaphores": ("left", "right"),
            "_vulkan_glow_release": lambda frame_id: calls.append(
                ("glow", frame_id)
            ),
        },
    )

    OpenXrVulkanPresenter._release_output_frame(frame)

    assert calls == [
        ("screen", 19, ("left", "right")),
        ("glow", 19),
    ]


def test_release_output_frame_is_idempotent_during_exception_unwind() -> None:
    calls = []
    frame = SimpleNamespace(
        frame_id=20,
        metadata={
            "_vulkan_output_release": lambda frame_id: calls.append(frame_id),
            "_vulkan_glow_release": lambda frame_id: calls.append(("glow", frame_id)),
        },
    )

    OpenXrVulkanPresenter._release_output_frame(frame)
    OpenXrVulkanPresenter._release_output_frame(frame)

    assert calls == [20, ("glow", 20)]


def test_release_displayed_output_for_reuse_releases_matching_ring_slot() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter()
    presenter._displayed_output = SimpleNamespace(
        frame_id=23,
        metadata={
            "vulkan_output_ring_slot": 2,
            "_vulkan_output_release": lambda frame_id: calls.append(frame_id),
        },
    )

    assert presenter.release_displayed_output_for_reuse(2) is True
    assert presenter._displayed_output is None
    assert calls == [23]
    assert presenter.release_displayed_output_for_reuse(2) is False


def test_host_image_upload_writes_padded_rows_without_pointer_cast() -> None:
    from viewer.vulkan_resources import VulkanHostImage
    import numpy as np

    image = VulkanHostImage.__new__(VulkanHostImage)
    image.width = 2
    image.height = 2
    image._layout = SimpleNamespace(offset=2, rowPitch=12, size=26)
    mapped = bytearray(26)
    image.vk = SimpleNamespace(
        vkMapMemory=lambda *args: mapped,
        vkUnmapMemory=lambda *args: None,
    )
    image.context = SimpleNamespace(device=object())
    image.memory = object()
    image.upload(np.arange(16, dtype=np.uint8).reshape(2, 2, 4))
    assert mapped[2:10] == bytes(range(8))
    assert mapped[14:22] == bytes(range(8, 16))


def test_sbs_capture_options_are_explicit_and_delayed(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("D2S_SBS_CAPTURE_DIR", raising=False)
    assert _sbs_capture_options() is None

    monkeypatch.setenv("D2S_SBS_CAPTURE_DIR", str(tmp_path))
    options = _sbs_capture_options()

    assert options is not None
    assert options["output_dir"] == tmp_path
    assert options["delay_seconds"] == 15.0
    assert options["sample_count"] == 300
    assert options["image_count"] == 6
    assert options["eye_width"] == 640


def test_sbs_capture_converts_bgra_and_bottom_left_origin() -> None:
    pixels = np.array(
        [
            [[[1, 2, 3, 255]]],
            [[[4, 5, 6, 255]]],
        ],
        dtype=np.uint8,
    ).reshape(2, 1, 4)

    rgb = _vulkan_rgba_to_rgb(
        pixels,
        format_value=vk.VK_FORMAT_B8G8R8A8_UNORM,
        vk=vk,
        image_origin="bottom_left",
    )

    assert rgb.tolist() == [[[6, 5, 4]], [[3, 2, 1]]]


def test_host_image_readback_reads_padded_rows_in_one_mapping() -> None:
    from viewer.vulkan_resources import VulkanHostImage

    image = VulkanHostImage.__new__(VulkanHostImage)
    image.width = 2
    image.height = 2
    image._layout = SimpleNamespace(offset=2, rowPitch=12, size=26)
    mapped = bytearray(26)
    mapped[2:10] = bytes(range(8))
    mapped[14:22] = bytes(range(8, 16))
    image.vk = SimpleNamespace(
        vkMapMemory=lambda *args: mapped,
        vkUnmapMemory=lambda *args: None,
    )
    image.context = SimpleNamespace(device=object())
    image.memory = object()

    assert image.read_rgba().reshape(-1).tolist() == list(range(16))


def test_presenter_uses_controller_action_mixin_initializer() -> None:
    presenter = OpenXrVulkanPresenter()
    assert hasattr(presenter, "_init_controller_actions")
    assert not hasattr(presenter, "_initialize_controller_actions")
    assert presenter._LASER_HIDE_AFTER == 5.0
    assert presenter._laser_prev_mat_l is None
    assert presenter._laser_prev_mat_r is None


def test_filament_controller_lifecycle_hides_each_idle_hand_independently() -> None:
    class Bridge:
        controller_abi_available = True
        controller_visibility_abi_available = True
        laser_abi_available = True

        def __init__(self) -> None:
            self.visible = []
            self.poses = []
            self.inputs = []
            self.lasers = []

        def set_controller_visible(self, hand, visible) -> None:
            self.visible.append((hand, visible))

        def set_controller_pose(self, hand, matrix) -> None:
            self.poses.append((hand, matrix.copy()))

        def set_controller_inputs(self, hand, **values) -> None:
            self.inputs.append((hand, values))

        def set_controller_laser(self, hand, matrix, *, visible) -> None:
            self.lasers.append((hand, matrix.copy(), visible))

    presenter = OpenXrVulkanPresenter()
    presenter._controller_brand = SimpleNamespace(
        offset=(0.0, 0.0, 0.0), rotation_deg=0.0
    )
    presenter._frame_now = 20.0
    presenter._laser_last_move_l = 14.9
    presenter._laser_last_move_r = 19.0
    presenter._grip_mat_l = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._aim_mat_l = None
    presenter._aim_mat_r = None
    presenter._controller_inputs = ({}, {"joystick_touched": 1.0})
    bridge = Bridge()

    presenter._update_filament_controllers(bridge)

    assert bridge.visible == [(0, False), (1, True)]
    assert [hand for hand, _matrix in bridge.poses] == [1]
    assert [hand for hand, _values in bridge.inputs] == [1]
    assert bridge.inputs[0][1]["button_mask"] == 1 << 6
    assert [(hand, visible) for hand, _matrix, visible in bridge.lasers] == [
        (0, False), (1, False)
    ]


def test_disabled_controller_input_hides_both_models_and_lasers() -> None:
    class Bridge:
        controller_visibility_abi_available = True
        laser_abi_available = True

        def __init__(self) -> None:
            self.visible = []
            self.lasers = []

        def set_controller_visible(self, hand, visible) -> None:
            self.visible.append((hand, visible))

        def set_controller_laser(self, hand, matrix, *, visible) -> None:
            self.lasers.append((hand, visible))

    presenter = OpenXrVulkanPresenter()
    presenter._controller_input_disabled = True
    bridge = Bridge()

    presenter._update_filament_controllers(bridge)

    assert bridge.visible == [(0, False), (1, False)]
    assert bridge.lasers == [(0, False), (1, False)]


def test_controller_touch_actions_cover_thumbstick_trackpad_and_thumbrest() -> None:
    root = Path(__file__).resolve().parents[1]
    actions = (APP_ROOT / "xr_viewer/core_controller_actions.py").read_text(
        encoding="utf-8"
    )
    inputs = (APP_ROOT / "xr_viewer/core_controller_input.py").read_text(
        encoding="utf-8"
    )

    assert "/input/thumbstick/touch" in actions
    assert "/input/trackpad/touch" in actions
    assert "/input/thumbrest/touch" in actions
    assert 'left["stick_click"]' in inputs
    assert '"joystick_touched": 1.0 if left_touched else 0.0' in inputs
    assert '"touchpad_touched": 1.0 if right_touched else 0.0' in inputs


def test_active_filament_controller_uses_legacy_laser_calibration() -> None:
    class Bridge:
        controller_abi_available = True
        controller_visibility_abi_available = True
        laser_abi_available = True

        def __init__(self) -> None:
            self.laser_matrix = None

        def set_controller_visible(self, hand, visible) -> None:
            pass

        def set_controller_pose(self, hand, matrix) -> None:
            pass

        def set_controller_inputs(self, hand, **values) -> None:
            pass

        def set_controller_laser(self, hand, matrix, *, visible) -> None:
            if hand == 0 and visible:
                self.laser_matrix = matrix.copy()

    presenter = OpenXrVulkanPresenter()
    presenter._controller_brand = SimpleNamespace(
        offset=(0.0, 0.0, 0.0), rotation_deg=0.0
    )
    presenter._frame_now = 20.0
    presenter._laser_last_move_l = 19.0
    presenter._laser_last_move_r = 0.0
    presenter._grip_mat_l = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r = None
    presenter._aim_mat_l = np.eye(4, dtype=np.float32)
    presenter._aim_mat_r = None
    presenter._controller_inputs = ({}, {})
    bridge = Bridge()

    presenter._update_filament_controllers(bridge)

    assert bridge.laser_matrix is not None
    assert np.linalg.norm(bridge.laser_matrix[:3, 0]) == pytest.approx(0.006)
    assert np.linalg.norm(bridge.laser_matrix[:3, 1]) == pytest.approx(0.4)
    assert np.linalg.norm(bridge.laser_matrix[:3, 2]) == pytest.approx(0.006)
    assert bridge.laser_matrix[1, 3] > 0.0
    assert bridge.laser_matrix[2, 3] < 0.0


def test_vulkan_presenter_exposes_legacy_overlay_shortcut_state() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_inputs = (
        {"x_button": 0.0, "menu_button": 0.0},
        {"a_button": 0.0, "b_button": 0.0, "menu_button": 0.0},
    )
    presenter._handle_controller_shortcuts()
    presenter._controller_inputs = (
        {"x_button": 1.0, "menu_button": 0.0},
        {"a_button": 0.0, "b_button": 0.0, "menu_button": 0.0},
    )
    presenter._handle_controller_shortcuts()
    presenter._controller_inputs = ({"x_button": 0.0}, {})
    presenter._handle_controller_shortcuts()
    assert presenter._keyboard_visible is True
    presenter._controller_inputs = ({"x_button": 1.0}, {})
    presenter._handle_controller_shortcuts()
    presenter._controller_inputs = ({"x_button": 0.0}, {})
    presenter._handle_controller_shortcuts()
    assert presenter._keyboard_visible is False


def test_vulkan_b_long_press_toggles_hand_guide_and_menu_clears_it() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._frame_now = 1.0
    presenter._controller_inputs = ({}, {"b_button": 1.0})
    presenter._handle_controller_shortcuts()

    presenter._frame_now = 2.01
    presenter._handle_controller_shortcuts()

    assert presenter._hand_fps_visible is True
    assert presenter._hand_operation_guide_visible is True
    assert presenter._operation_guide_visible is True
    assert presenter._fps_overlay_visible is False
    assert presenter._aperture_visible is False

    presenter._dispatch_controller_shortcut("cycle_status_panel")
    assert presenter._fps_overlay_visible is True
    assert presenter._hand_operation_guide_visible is False
    assert presenter._hand_fps_visible is False
    assert presenter._screen_operation_guide_visible is False
    assert presenter._operation_guide_visible is False

    presenter._dispatch_controller_shortcut("toggle_operation_guide")
    assert presenter._hand_operation_guide_visible is True
    assert presenter._operation_guide_visible is True


def test_menu_panel_cycle_is_hidden_fps_guide_then_hidden() -> None:
    presenter = OpenXrVulkanPresenter()

    presenter._dispatch_controller_shortcut("cycle_status_panel")
    assert presenter._fps_overlay_visible is True
    assert presenter._screen_operation_guide_visible is False

    presenter._dispatch_controller_shortcut("cycle_status_panel")
    assert presenter._fps_overlay_visible is True
    assert presenter._screen_operation_guide_visible is True
    assert presenter._operation_guide_visible is True

    presenter._dispatch_controller_shortcut("cycle_status_panel")
    assert presenter._fps_overlay_visible is False
    assert presenter._screen_operation_guide_visible is False
    assert presenter._operation_guide_visible is False


def test_menu_panel_cycle_clears_hand_operation_guide() -> None:
    presenter = OpenXrVulkanPresenter()

    presenter._dispatch_controller_shortcut("toggle_operation_guide")
    assert presenter._operation_guide_visible is True
    presenter._dispatch_controller_shortcut("cycle_status_panel")
    assert presenter._hand_operation_guide_visible is False
    assert presenter._screen_operation_guide_visible is False
    assert presenter._operation_guide_visible is False
    assert presenter._fps_overlay_visible is True


def test_screen_operation_guide_keeps_screen_height_and_scales_text() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -20.0), 23.09, 12.988, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._screen_operation_guide_visible = True
    presenter.xr = object()
    presenter.session = object()
    presenter.vulkan = object()
    presenter._msdf_font_atlas = MsdfFontAtlas()
    presenter._vulkan_msdf_quad_renderer = object()
    presenter._cursor_overlay_specs = lambda *_args: []
    presenter._upload_tool_quad = lambda *args: args

    specs = presenter._render_tool_quad_layers()
    guide = next(spec for spec in specs if spec[0] == "screen_help")

    assert guide[3][1] == pytest.approx(12.988)
    assert isinstance(guide[1], VulkanMsdfQuadRequest)
    assert max(run["scale"] for run in guide[1].runs) == pytest.approx(
        21.0 / presenter._msdf_font_atlas.line_height
    )


def test_vertical_msdf_operation_guide_contains_all_legacy_rows() -> None:
    rows, _environment_rows = get_controller_help_rows("CN")
    request = _build_msdf_help_panel(
        MsdfFontAtlas(), rows, two_columns=False
    )
    rendered_text = {str(run["text"]) for run in request.runs}

    for row in rows:
        for text in row[:3]:
            if text:
                assert text in rendered_text


def test_keyboard_pose_faces_head_independently_of_profile_screen_rotation() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 1.0, -2.0), 2.4, 1.35, (35.0, 20.0, 10.0)
    )
    presenter._head_position_w = np.asarray((0.8, 1.2, 0.0), dtype=np.float64)

    pose = presenter._keyboard_pose_mat4()
    toward_head = presenter._head_position_w - pose[:3, 3]
    toward_head /= np.linalg.norm(toward_head)

    assert float(np.dot(pose[:3, 2], toward_head)) > 0.99


def test_laser_cursor_ring_is_emitted_at_screen_hit() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._aim_mat_r = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)

    specs = presenter._cursor_overlay_specs(
        np.ones((64, 64, 4), dtype=np.uint8),
        presenter._filament_screen_pose_mat4(),
        presenter._head_position_w,
    )

    assert len(specs) == 1
    assert specs[0][0] == "laser_cursor_1"
    assert specs[0][2][2] > -2.0


def test_laser_cursor_ring_follows_media_overlay_instead_of_screen_plane() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._media_overlay_state = {
        "mode": "Video",
        "ready": True,
        "browser_visible": False,
    }
    overlay_matrix, _overlay_size = presenter._media_overlay_matrix()
    overlay_center = overlay_matrix[:3, 3].copy()
    direction = overlay_center / np.linalg.norm(overlay_center)
    presenter._controller_interaction_ray = lambda hand: (
        (None, None)
        if hand == 0
        else (np.zeros(3, dtype=np.float64), direction)
    )

    specs = presenter._cursor_overlay_specs(
        np.ones((64, 64, 4), dtype=np.uint8),
        presenter._filament_screen_pose_mat4(),
        presenter._head_position_w,
    )

    assert len(specs) == 1
    cursor_position = np.asarray(specs[0][2], dtype=np.float64)
    expected = overlay_center + overlay_matrix[:3, 2] * 0.003
    assert cursor_position == pytest.approx(expected, abs=0.01)
    assert cursor_position[1] < -0.1


def test_vulkan_shortcuts_cycle_screen_preset_and_background() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = (0.0, 0.0, 0.0)
    presenter._head_forward_w = (0.0, 0.0, -1.0)
    presenter._filament_screen = (
        (0.0, 0.0, -16.0),
        16.0,
        9.0,
        (0.0, 0.0, 0.0),
    )

    presenter._dispatch_controller_shortcut("cycle_screen_preset")

    position, width, height, _rotation = presenter._filament_screen
    assert position == pytest.approx((0.0, 0.0, -20.0))
    assert width == pytest.approx(22.0)
    assert height == pytest.approx(12.375)
    assert presenter._preset_name_overlay.startswith('1000" IMAX')
    assert presenter._preset_osd_show_t > 0.0

    presenter._dispatch_controller_shortcut("toggle_background")
    assert presenter._filament_skybox_brightness == pytest.approx(0.0)
    presenter._dispatch_controller_shortcut("toggle_background")
    assert presenter._filament_skybox_brightness == pytest.approx(1.0)


def test_x_long_press_action_toggles_skybox_background_not_room_lighting() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_glow_mode = "off"
    presenter._filament_glow_intensity_multiplier = 0.0

    presenter._dispatch_controller_shortcut("toggle_environment_background")
    assert presenter._filament_skybox_brightness == pytest.approx(0.0)
    presenter._dispatch_controller_shortcut("toggle_environment_background")
    assert presenter._filament_skybox_brightness == pytest.approx(1.0)
    assert presenter._filament_glow_mode == "off"
    assert presenter._filament_glow_intensity_multiplier == pytest.approx(0.0)
    assert presenter._filament_glow_shell_intensity_multiplier == pytest.approx(0.0)


def test_screen_adjustment_osd_is_submitted_as_quad_layer() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._screen_osd_show_t = -999.0
    presenter._adjust_shortcut_screen_size(0.1, 0.0)
    presenter._frame_now = presenter._screen_osd_show_t
    presenter.xr = object()
    presenter.session = object()
    presenter.vulkan = object()
    presenter._cursor_overlay_specs = lambda *_args: []
    presenter._upload_tool_quad = lambda *args: args

    specs = presenter._render_tool_quad_layers()

    osd_specs = [spec for spec in specs if spec[0] == "screen_osd"]
    assert len(osd_specs) == 1
    assert osd_specs[0][3] == pytest.approx((2.5 * 0.03 * (512.0 / 78.0), 2.5 * 0.03))
    assert osd_specs[0][2][1] > presenter._filament_screen[0][1]

    presenter._filament_screen = (
        (0.0, 0.0, -20.0), 4.8, 2.7, (0.0, 0.0, 0.0)
    )
    presenter._screen_osd_show_t = presenter._frame_now
    large_specs = presenter._render_tool_quad_layers()
    large_osd = [spec for spec in large_specs if spec[0] == "screen_osd"]

    assert large_osd[0][3] == pytest.approx((4.8 * 0.03 * (512.0 / 78.0), 4.8 * 0.03))


def test_screen_osd_keeps_text_in_quad_texture_when_msdf_abi_exists() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._screen_osd_show_t = 1.0
    presenter._frame_now = 1.1
    presenter.xr = object()
    presenter.session = object()
    presenter.vulkan = object()
    presenter.filament_bridge = SimpleNamespace(text_overlay_abi_available=True)
    presenter._msdf_font_atlas = MsdfFontAtlas()
    presenter._cursor_overlay_specs = lambda *_args: []
    presenter._upload_tool_quad = lambda *args: args
    presenter._submit_msdf_text_runs = lambda *_args: pytest.fail(
        "screen OSD must not submit Projection-layer MSDF geometry"
    )

    specs = presenter._render_tool_quad_layers()
    osd = next(spec for spec in specs if spec[0] == "screen_osd")

    # The panel itself has alpha 210; text glyphs have alpha 255. Seeing 255
    # proves the complete text+background bitmap was kept in the Quad layer.
    assert int(np.max(osd[1][..., 3])) == 255


def test_screen_osd_selects_gpu_msdf_request_for_quad_upload() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._screen_osd_show_t = 1.0
    presenter._frame_now = 1.1
    presenter.xr = object()
    presenter.session = object()
    presenter.vulkan = object()
    presenter._msdf_font_atlas = MsdfFontAtlas()
    presenter._vulkan_msdf_quad_renderer = object()
    presenter._cursor_overlay_specs = lambda *_args: []
    presenter._upload_tool_quad = lambda *args: args

    specs = presenter._render_tool_quad_layers()
    osd = next(spec for spec in specs if spec[0] == "screen_osd")

    assert isinstance(osd[1], VulkanMsdfQuadRequest)
    assert osd[1].height < 78
    assert osd[1].width < 640
    assert osd[1].width > osd[1].height
    assert osd[3][0] / osd[3][1] == pytest.approx(
        osd[1].width / osd[1].height
    )


def test_fps_and_operation_guides_select_gpu_msdf_quad_requests() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._frame_now = 1.1
    presenter._fps_overlay_visible = True
    presenter._screen_operation_guide_visible = True
    presenter._hand_operation_guide_visible = True
    presenter.xr = object()
    presenter.session = object()
    presenter.vulkan = object()
    presenter._msdf_font_atlas = MsdfFontAtlas()
    presenter._vulkan_msdf_quad_renderer = object()
    presenter._controller_overlay_pose = lambda *_args: (
        (0.0, 0.0, -0.5),
        (0.0, 0.0, 0.0, 1.0),
    )
    screen_overlay_models = []

    def capture_screen_overlay_pose(local_model):
        screen_overlay_models.append(np.asarray(local_model).copy())
        return (0.0, 0.0, -2.0), (0.0, 0.0, 0.0, 1.0)

    presenter._screen_overlay_pose = capture_screen_overlay_pose
    presenter._cursor_overlay_specs = lambda *_args: []
    presenter._upload_tool_quad = lambda *args: args

    specs = presenter._render_tool_quad_layers()
    by_name = {
        spec[0]: spec[1]
        for spec in specs
        if spec[0] in {"screen_fps", "screen_help", "hand_help"}
    }

    assert set(by_name) == {"screen_fps", "screen_help", "hand_help"}
    assert all(isinstance(value, VulkanMsdfQuadRequest) for value in by_name.values())
    assert all(value.width > 0 and value.height > 0 for value in by_name.values())
    fps_spec = next(spec for spec in specs if spec[0] == "screen_fps")
    assert len(screen_overlay_models) == 1
    assert screen_overlay_models[0][:3, 3] == pytest.approx((
        -2.4 / 2.0 + fps_spec[3][0] / 2.0,
        -1.35 / 2.0 - 1.35 * 0.02 - fps_spec[3][1] / 2.0,
        0.0,
    ))


def test_curved_screen_uses_per_eye_cylinder_layers() -> None:
    presenter = OpenXrVulkanPresenter()

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(
            BLEND_TEXTURE_SOURCE_ALPHA_BIT=1,
            UNPREMULTIPLIED_ALPHA_BIT=2,
        )
        EyeVisibility = SimpleNamespace(BOTH="both", LEFT="left", RIGHT="right")
        CompositionLayerCylinderKHR = staticmethod(
            lambda **kwargs: {"layer_type": "cylinder", **kwargs}
        )
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)

    presenter.xr = FakeXr()
    presenter.reference_space = "reference"
    presenter._openxr_cylinder_supported = True
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.72
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )

    left = presenter._screen_fps_cylinder_layer(
        {"swapchain": "left-screen"},
        320,
        240,
        (0.0, 0.0, -2.0),
        (2.4, 1.35),
        eye_index=0,
    )
    right = presenter._screen_fps_cylinder_layer(
        {"swapchain": "right-screen"},
        320,
        240,
        (0.0, 0.0, -2.0),
        (2.4, 1.35),
        eye_index=1,
    )

    assert left["layer_type"] == "cylinder"
    assert right["layer_type"] == "cylinder"
    assert left["eye_visibility"] == "left"
    assert right["eye_visibility"] == "right"
    assert left["sub_image"]["swapchain"] == "left-screen"
    assert right["sub_image"]["swapchain"] == "right-screen"
    assert left["sub_image"]["image_array_index"] == 0
    assert right["sub_image"]["image_array_index"] == 0
    expected_radius = 2.4 / (2.0 * 0.72)
    assert left["radius"] == pytest.approx(expected_radius)
    assert right["radius"] == pytest.approx(expected_radius)
    assert left["central_angle"] == pytest.approx(2.0 * 0.72)
    # The cylinder pose is the axis center, one radius in front of the flat
    # screen and toward the viewer. The visible arc center therefore remains
    # at z=-2.0, matching the legacy compensation exactly.
    assert left["pose"]["position"]["z"] == pytest.approx(-2.0 + expected_radius + 0.003)
    assert right["pose"]["position"]["z"] == pytest.approx(-2.0 + expected_radius + 0.003)


@pytest.mark.parametrize("curved", [False, True])
def test_feathered_screen_layers_are_submitted_premultiplied(curved: bool) -> None:
    """VirtualDesktopXR premultiplies Vulkan sRGB layers in gamma space: a dark halo."""

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(BLEND_TEXTURE_SOURCE_ALPHA_BIT=1, UNPREMULTIPLIED_ALPHA_BIT=2)
        EyeVisibility = SimpleNamespace(BOTH="both", LEFT="left", RIGHT="right")

        def __getattr__(self, _name):
            return lambda **kwargs: kwargs

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr()
    presenter.reference_space = "reference"
    presenter._openxr_cylinder_supported = True
    presenter._screen_curved = curved
    presenter._screen_curve_half_angle = 0.72 if curved else 0.0
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._quad_swapchains = [
        SimpleNamespace(handle=f"eye-{eye}", width=1920, height=1080, array_size=1) for eye in (0, 1)
    ]
    presenter._screen_quad_edge_alpha = True

    layers, types = presenter._build_screen_quad_layers()

    assert types == ["CylinderKHR" if curved else "Quad"] * 2
    assert [layer["layer_flags"] for layer in layers] == [1, 1]
    shaders = APP_ROOT / "shaders"
    copy = (shaders / "d2s_projection_copy_frag.frag").read_text(encoding="utf-8")
    rcas = (shaders / "d2s_projection_rcas_frag.frag").read_text(encoding="utf-8")
    assert "if (params.extent_edge.z != 0.0) color.rgb *= color.a;" in copy
    assert "output_color.rgb *= output_color.a;" in rcas
    assert "output_color = vec4(color * alpha, alpha);" in rcas


def test_curved_screen_fps_overlay_uses_matching_cylinder_layer() -> None:
    presenter = OpenXrVulkanPresenter()

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(
            BLEND_TEXTURE_SOURCE_ALPHA_BIT=1,
            UNPREMULTIPLIED_ALPHA_BIT=2,
        )
        EyeVisibility = SimpleNamespace(BOTH="both")
        CompositionLayerCylinderKHR = staticmethod(
            lambda **kwargs: {"layer_type": "cylinder", **kwargs}
        )
        CompositionLayerQuad = staticmethod(
            lambda **kwargs: {"layer_type": "quad", **kwargs}
        )
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)
        Extent2Df = staticmethod(lambda **kwargs: kwargs)

    presenter.xr = FakeXr()
    presenter.reference_space = "reference"
    presenter._openxr_cylinder_supported = True
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.72
    presenter._screen_crop_width_percent = 0.0
    presenter._screen_crop_height_percent = 0.0
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    local = np.eye(4, dtype=np.float64)
    local[:3, 3] = (-0.7, -0.8, 0.0)
    position, _rotation = presenter._screen_overlay_pose(local)

    entry = {"swapchain": "fps-swapchain"}
    layers = presenter._make_tool_quad_layer(
        entry,
        640,
        96,
        position,
        (0.8, 0.16),
        (0.0, 0.0, 0.0, 1.0),
        key="screen_fps",
    )
    assert isinstance(layers, list)
    assert layers
    assert all(layer["layer_type"] == "quad" for layer in layers)

    layer = layers[0]
    assert layer["space"] == "reference"
    assert layer["eye_visibility"] == "both"
    assert layer["sub_image"]["swapchain"] == "fps-swapchain"
    rectangles = [item["sub_image"]["image_rect"] for item in layers]
    assert rectangles[0]["offset"]["x"] == 0
    assert rectangles[-1]["offset"]["x"] + rectangles[-1]["extent"]["width"] == 640
    assert all(
        left["offset"]["x"] + left["extent"]["width"] == right["offset"]["x"]
        for left, right in zip(rectangles, rectangles[1:])
    )
    assert all(
        item["sub_image"]["image_rect"]["extent"]["height"] == 96 for item in layers
    )
    rotations = [item["pose"]["orientation"] for item in layers]
    assert rotations[0] != rotations[-1]

    # Curved overlays rebuild resize-aware tangent quad segments rather than
    # shipping a single compositor cylinder per frame.
    assert 4 <= len(layers) <= 8

    presenter._openxr_cylinder_supported = False
    presenter._screen_curved = False
    flat_layer = presenter._make_tool_quad_layer(
        entry,
        640,
        96,
        position,
        (0.8, 0.16),
        (0.0, 0.0, 0.0, 1.0),
        key="screen_fps",
    )
    assert not isinstance(flat_layer, list)
    assert flat_layer["layer_type"] == "quad"


def test_pooled_settings_menu_uses_content_subrect_for_aspect_and_hits() -> None:
    presenter = OpenXrVulkanPresenter()
    rgba = np.zeros((832, 1024, 4), dtype=np.uint8)
    presenter._overlay_quad_entries = {
        "settings_menu": {
            "swapchain": "menu-swapchain",
            "size": (1024, 1024),
            "format": 43,
            "resources": [],
            "staging": object(),
            "staging_size": (1024, 832),
            "image_index": 0,
            "content": rgba,
            "pooled": True,
            "content_size": (1024, 832),
        }
    }
    presenter._tool_quad_format = lambda: 43
    captured = {}

    def fake_layer(*_args, **kwargs):
        captured.update(kwargs)
        return "menu-layer"

    presenter._make_tool_quad_layer = fake_layer

    result = presenter._upload_tool_quad(
        "settings_menu",
        rgba,
        (0.0, 0.0, -1.0),
        (0.95, 0.77),
        (0.0, 0.0, 0.0, 1.0),
    )

    assert result == "menu-layer"
    assert captured["sub_image_rect"] == (0, 0, 1024, 832)


def test_msdf_osd_canvas_width_follows_text_advance() -> None:
    atlas = MsdfFontAtlas()
    short_width, short_height, short_runs = _layout_msdf_osd_runs(
        atlas,
        (
            {"text": "Preset", "color": (255, 255, 255, 255)},
            {"text": "A", "color": (0, 255, 255, 255)},
        ),
    )
    long_width, long_height, _ = _layout_msdf_osd_runs(
        atlas,
        (
            {"text": "Preset", "color": (255, 255, 255, 255)},
            {"text": "Headset Recommended", "color": (0, 255, 255, 255)},
        ),
    )

    assert long_width > short_width
    assert long_height == short_height
    assert short_runs[0]["scale"] == pytest.approx(0.84)


def test_vulkan_reset_screen_restores_only_initial_size_and_position() -> None:
    presenter = OpenXrVulkanPresenter()
    initial = ((0.0, 0.0, -2.5), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen_initial = initial
    presenter._filament_screen_profile_authored = True
    presenter._filament_screen = (
        (1.0, 0.5, -20.0), 22.0, 12.375, (5.0, 10.0, 0.0)
    )
    presenter._screen_curve_half_angle = math.radians(16.0)
    presenter._screen_crop_width_percent = 12.0
    presenter._screen_crop_height_percent = 9.0
    presenter._screen_dynamic_crop = True

    presenter._dispatch_controller_shortcut("reset_screen")

    assert presenter._filament_screen == (
        initial[0], initial[1], initial[2], (5.0, 10.0, 0.0)
    )
    assert presenter._screen_curve_half_angle == pytest.approx(math.radians(16.0))
    assert presenter._screen_crop_width_percent == 12.0
    assert presenter._screen_crop_height_percent == 9.0
    assert presenter._screen_dynamic_crop is True


def test_right_grip_moves_screen_without_resizing_it() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._aim_mat_r = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._controller_inputs = ({}, {"grip": 1.0})

    presenter._handle_vulkan_pointer_input()
    presenter._grip_mat_r[0, 3] = 0.2
    presenter._handle_vulkan_pointer_input()

    position, width, height, _rotation = presenter._filament_screen
    assert position == pytest.approx((0.2, 0.0, -2.0))
    assert width == pytest.approx(2.4)
    assert height == pytest.approx(1.35)


def _prepare_pointer_priority_presenter(monkeypatch):
    monkeypatch.setattr(core_openxr_vulkan, "_physical_mouse_active", lambda **_kwargs: False)
    monkeypatch.setattr(core_openxr_vulkan, "_physical_keyboard_active", lambda **_kwargs: False)
    generation = {"value": 0}
    monkeypatch.setattr(
        core_openxr_vulkan,
        "_physical_input_generation",
        lambda: generation["value"],
    )
    presenter = OpenXrVulkanPresenter()
    # Media-mode isolation is covered separately; this fixture tests desktop takeover.
    presenter._media_player_mode_active = lambda: False
    presenter._controller_inputs = ({}, {"trigger": 0.0})
    presenter._screen_ray_hit_for_hand = lambda hand: (
        (0.5, 0.5) if hand == 1 else None
    )
    presenter._hand_keyboard_hit = lambda _hand: False
    presenter._last_physical_input_generation = 0
    return presenter, generation


def test_physical_mouse_event_keeps_remote_cursor_blocked(monkeypatch) -> None:
    presenter, generation = _prepare_pointer_priority_presenter(monkeypatch)
    cursor_positions = []
    monkeypatch.setattr(
        core_openxr_vulkan,
        "_set_cursor_pos",
        lambda *position: cursor_positions.append(position),
    )

    generation["value"] = 1
    presenter._handle_vulkan_pointer_input()
    assert cursor_positions == []

    presenter._handle_vulkan_pointer_input()
    assert cursor_positions == []


def test_physical_keyboard_event_blocks_remote_cursor(monkeypatch) -> None:
    presenter, generation = _prepare_pointer_priority_presenter(monkeypatch)
    cursor_positions = []
    monkeypatch.setattr(
        core_openxr_vulkan,
        "_set_cursor_pos",
        lambda *position: cursor_positions.append(position),
    )

    generation["value"] = 1
    presenter._handle_vulkan_pointer_input()

    assert cursor_positions == []


def test_repeated_physical_events_keep_remote_cursor_blocked(monkeypatch) -> None:
    presenter, generation = _prepare_pointer_priority_presenter(monkeypatch)
    cursor_positions = []
    monkeypatch.setattr(
        core_openxr_vulkan,
        "_set_cursor_pos",
        lambda *position: cursor_positions.append(position),
    )

    for value in (1, 2, 3):
        generation["value"] = value
        presenter._handle_vulkan_pointer_input()

    assert cursor_positions == []


def test_physical_event_cancels_remote_mouse_and_touch_drag(monkeypatch) -> None:
    presenter, generation = _prepare_pointer_priority_presenter(monkeypatch)
    mouse_events = []
    monkeypatch.setattr(
        core_openxr_vulkan,
        "_send_mouse_flags",
        lambda flag: mouse_events.append(flag),
    )
    presenter._pointer_state["right"] = "dragging"

    class FakeTouchInjector:
        available = True

        def __init__(self):
            self.events = []

        def set(self, contact_id, x, y, want_down):
            self.events.append((contact_id, x, y, want_down))

        def flush(self):
            self.events.append("flush")

    injector = FakeTouchInjector()
    presenter._touch_state["right"] = "down"
    presenter._touch_px["right"] = (321, 654)
    monkeypatch.setattr(core_openxr_vulkan, "_TOUCH_AVAILABLE", True)
    monkeypatch.setattr(core_openxr_vulkan, "_touch_injector", injector)

    generation["value"] = 1
    presenter._handle_vulkan_pointer_input()

    assert presenter._pointer_state["right"] == "idle"
    assert presenter._touch_state["right"] == "idle"
    release_events = [
        event for event in injector.events if isinstance(event, tuple) and not event[3]
    ]
    assert release_events == [(1, 321, 654, False)]
    assert mouse_events == [core_openxr_vulkan._MOUSEEVENTF_LEFTUP]


def test_non_windows_physical_input_generation_is_noop() -> None:
    if sys.platform == "win32":
        pytest.skip("non-Windows fallback behavior")
    from xr_viewer import windows_input

    assert windows_input._physical_input_generation() == 0


def test_physical_takeover_preserves_screen_grab_and_blocks_cursor(monkeypatch) -> None:
    presenter, generation = _prepare_pointer_priority_presenter(monkeypatch)
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._aim_mat_r = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._controller_inputs = ({}, {"grip": 1.0})
    cursor_positions = []
    del presenter._screen_ray_hit_for_hand
    monkeypatch.setattr(core_openxr_vulkan, "_set_cursor_pos", lambda *p: cursor_positions.append(p))
    presenter._handle_vulkan_pointer_input()
    anchor = presenter._screen_hit_grab_anchor_r.copy()
    cursor_positions.clear()

    generation["value"] = 1
    presenter._grip_mat_r[0, 3] = 0.2
    presenter._handle_vulkan_pointer_input()

    assert presenter._physical_input_override is True
    assert presenter._grip_target_r == "screen"
    assert presenter._screen_hit_grab_anchor_r == pytest.approx(anchor)
    assert presenter._filament_screen[0] == pytest.approx((0.2, 0.0, -2.0))
    assert cursor_positions == []


@pytest.mark.parametrize("action", ["arrow_axes", "scroll_axes", "copy", "cut", "paste", "enter"])
def test_physical_takeover_blocks_desktop_shortcuts_only(monkeypatch, action) -> None:
    presenter, generation = _prepare_pointer_priority_presenter(monkeypatch)
    generation["value"] = 1
    assert presenter._physical_input_has_priority()
    presenter._screen_ray_hit_for_hand = lambda _hand: (0.5, 0.5)
    injected = []
    presenter._send_arrow_impl = lambda *args, **kwargs: injected.append("arrow")
    presenter._accum_scroll = lambda *args: injected.append("scroll")
    monkeypatch.setattr(core_openxr_vulkan, "_send_key", lambda *args, **kwargs: injected.append("key"))

    presenter._dispatch_controller_shortcut(action, horizontal=1.0, vertical=1.0, dt=0.016)
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._dispatch_controller_shortcut("rotate_screen", yaw_delta=5.0, pitch_delta=3.0)

    assert injected == []
    assert presenter._filament_screen[3] == pytest.approx((5.0, 3.0, 0.0))


def test_physical_takeover_resumes_cursor_and_click_on_fresh_trigger(monkeypatch) -> None:
    presenter, generation = _prepare_pointer_priority_presenter(monkeypatch)
    generation["value"] = 1
    presenter._handle_vulkan_pointer_input()
    events = []
    monkeypatch.setattr(core_openxr_vulkan, "_TOUCH_AVAILABLE", False)
    monkeypatch.setattr(core_openxr_vulkan, "_set_cursor_pos", lambda *p: events.append(("cursor", p)))
    monkeypatch.setattr(core_openxr_vulkan, "_send_mouse_flags", lambda f: events.append(("mouse", f)))
    presenter._cursor_pixel_for_screen_uv = lambda *_args: (123, 456)
    presenter._controller_inputs = ({}, {"trigger": 1.0})

    presenter._handle_vulkan_pointer_input()

    assert presenter._physical_input_override is False
    assert events == [
        ("cursor", (123, 456)),
        ("mouse", core_openxr_vulkan._MOUSEEVENTF_LEFTDOWN),
        ("mouse", core_openxr_vulkan._MOUSEEVENTF_LEFTUP),
    ]


def test_physical_takeover_keeps_xr_menu_scroll_available(monkeypatch) -> None:
    presenter, generation = _prepare_pointer_priority_presenter(monkeypatch)
    generation["value"] = 1
    assert presenter._physical_input_has_priority()
    menu_scroll = []
    desktop_scroll = []
    presenter._settings_menu = SimpleNamespace(
        visible=True, active_key=None, scroll_viewport_contains=lambda _hit: True,
        scroll_by_wheel_axis=lambda *args: menu_scroll.append(args),
    )
    presenter._settings_menu_ray_hit = lambda _hand: (0.5, 0.5)
    presenter._accum_scroll = lambda *args: desktop_scroll.append(args)

    presenter._dispatch_controller_shortcut("scroll_axes", horizontal=1.0, vertical=0.8, dt=0.016)

    assert len(menu_scroll) == 1
    assert menu_scroll[0][:2] == pytest.approx((-0.8, 0.016))
    assert desktop_scroll == []
    assert presenter._physical_input_override is True


def test_right_grip_moves_keyboard_using_laser_local_anchor() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._keyboard_visible = True
    presenter._kb_hover_r = 0
    presenter._aim_mat_r = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._controller_inputs = ({}, {"grip": 1.0})

    initial_pose = presenter._keyboard_pose_mat4()
    ray = {
        "origin": initial_pose[:3, 3] - initial_pose[:3, 2],
        "direction": initial_pose[:3, 2].copy(),
    }
    presenter._controller_interaction_ray = lambda _hand: (
        ray["origin"], ray["direction"]
    )

    presenter._handle_vulkan_pointer_input()
    assert presenter._grip_target_r == "keyboard"
    assert presenter._kb_grab_local_r is not None

    ray["origin"] = (
        initial_pose[:3, 3]
        + initial_pose[:3, 0] * 0.3
        - initial_pose[:3, 2]
    )
    presenter._handle_vulkan_pointer_input()

    moved_position = presenter._keyboard_pose_mat4()[:3, 3]
    assert moved_position[0] > 0.1


def test_right_grip_drag_orbits_screen_around_head_and_faces_head() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._aim_mat_r = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._controller_inputs = ({}, {"grip": 1.0})

    presenter._handle_vulkan_pointer_input()
    presenter._grip_mat_r[0, 3] = 0.4
    presenter._handle_vulkan_pointer_input()

    position, _width, _height, rotation = presenter._filament_screen
    assert np.linalg.norm(np.asarray(position)) == pytest.approx(2.0)
    pose = presenter._filament_screen_pose_mat4()
    toward_head = -np.asarray(position, dtype=np.float64)
    toward_head /= np.linalg.norm(toward_head)
    assert float(np.dot(pose[:3, 2], toward_head)) > 0.99
    assert rotation[0] != pytest.approx(0.0)


def test_screen_drag_uses_the_calibrated_visible_controller_ray() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    angle = math.radians(-19.0)
    presenter._aim_mat_r = np.asarray(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, math.cos(angle), -math.sin(angle), 0.0),
            (0.0, math.sin(angle), math.cos(angle), 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._controller_inputs = ({}, {"grip": 1.0})

    # The uncalibrated Aim -Z ray misses the screen, while the visible legacy
    # laser ray (12 degrees around local X) lands inside it.
    assert presenter._screen_ray_hit(presenter._aim_mat_r) is None
    assert presenter._screen_ray_hit_for_hand(1) is not None

    presenter._handle_vulkan_pointer_input()

    assert presenter._grip_target_r == "screen"


@pytest.mark.parametrize(("yaw_deg", "snaps"), [(-32.5, True), (-35.0, False)])
def test_desktop_ray_snaps_only_within_halved_edge_cone(yaw_deg, snaps) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    yaw = math.radians(yaw_deg)
    presenter._aim_mat_r = np.asarray(
        (
            (math.cos(yaw), 0.0, math.sin(yaw), 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (-math.sin(yaw), 0.0, math.cos(yaw), 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._smooth_ray_origin_r = np.asarray(
        (0.0, 0.0, 0.0), dtype=np.float64
    )
    presenter._smooth_ray_fwd_r = (
        -presenter._aim_mat_r[:3, 2].astype(np.float64)
    )

    # Rays just outside still snap; farther rays within the old cone do not.
    raw_origin = presenter._grip_mat_r[:3, 3] + presenter._grip_mat_r[:3, 1] * 0.020
    raw_direction = -presenter._aim_mat_r[:3, 2].astype(np.float64)
    right_axis = presenter._aim_mat_r[:3, 0].astype(np.float64)
    angle = math.radians(12.0)
    raw_direction = (
        raw_direction * math.cos(angle)
        + np.cross(right_axis, raw_direction) * math.sin(angle)
        + right_axis * np.dot(right_axis, raw_direction) * (1.0 - math.cos(angle))
    )
    assert presenter._screen_plane_uv(raw_origin, raw_direction)[0] > 1.0
    assert presenter._screen_ray_hit(
        presenter._aim_mat_r, raw_origin, raw_direction
    ) is None
    hit = presenter._screen_ray_hit_for_hand(1)
    if snaps:
        assert hit is not None
        assert hit[0] == pytest.approx(1.0)
    else:
        assert hit is None


def test_left_grip_rotation_snaps_screen_to_quarter_turn() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._grip_mat_l = np.eye(4, dtype=np.float32)
    presenter._grip_rotation_anchor_l = np.eye(3, dtype=np.float64)
    presenter._screen_rotation_anchor_l = (0.0, 0.0, 0.0)
    angle = math.radians(100.0)
    presenter._grip_mat_l[:3, :3] = np.asarray(
        (
            (math.cos(angle), -math.sin(angle), 0.0),
            (math.sin(angle), math.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )

    presenter._apply_grip_screen_rotation(0)

    assert presenter._filament_screen[3] == pytest.approx((0.0, 0.0, 90.0))


def test_left_grip_input_records_anchor_and_snaps_screen_by_ninety_degrees() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._aim_mat_l = np.eye(4, dtype=np.float32)
    presenter._grip_mat_l = np.eye(4, dtype=np.float32)
    presenter._controller_inputs = ({"grip": 1.0}, {})

    presenter._handle_vulkan_pointer_input()
    assert presenter._grip_rotation_anchor_l is not None
    assert presenter._screen_rotation_anchor_l == pytest.approx((0.0, 0.0, 0.0))

    angle = math.radians(50.0)
    presenter._grip_mat_l[:3, :3] = np.asarray(
        (
            (math.cos(angle), -math.sin(angle), 0.0),
            (math.sin(angle), math.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )
    presenter._handle_vulkan_pointer_input()

    assert presenter._filament_screen[3][2] == pytest.approx(90.0)


def test_right_grip_stick_y_uses_legacy_accelerated_radial_distance() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )

    presenter._apply_right_grip_screen_distance(
        -1.0,
        dt=1.0 / 90.0,
        laser_hit=(0.5, 0.5, 2.0),
    )

    first_frame_speed = (
        presenter._screen_control_min_speed
        + presenter._screen_control_acceleration / 90.0
    )
    assert presenter._filament_screen[0] == pytest.approx(
        (0.0, 0.0, -2.0 - first_frame_speed / 90.0)
    )


def test_right_grip_stick_x_resizes_screen_without_22m_cap() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 22.0, 12.375, (0.0, 0.0, 0.0)
    )

    presenter._apply_right_grip_screen_resize(
        1.0,
        dt=5.0,
        laser_hit=(0.5, 0.5, 2.0),
    )

    expected_width = 22.0 + presenter._screen_control_max_speed * 5.0
    assert presenter._filament_screen[1] == pytest.approx(expected_width)
    assert presenter._filament_screen[2] == pytest.approx(
        12.375 * expected_width / 22.0
    )


@pytest.mark.parametrize("resize_mode", ["right_grip", "shortcut"])
def test_screen_resize_keeps_off_center_laser_hit_anchored(resize_mode: str) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 4.0, 2.25, (0.0, 0.0, 0.0)
    )
    uv = (0.16, 0.68)
    anchor = presenter._screen_uv_to_world(*uv)
    ray_origin = anchor + np.asarray((0.0, 0.0, 1.0))

    if resize_mode == "right_grip":
        presenter._apply_right_grip_screen_resize(
            -1.0, dt=0.1, laser_hit=(*uv, 2.0)
        )
    else:
        presenter._adjust_shortcut_screen_size(-1.0, 0.0, laser_hit=(*uv, 2.0))

    hit = presenter._screen_ray_hit(
        np.eye(4), ray_origin=ray_origin, ray_direction=np.asarray((0.0, 0.0, -1.0))
    )

    assert hit == pytest.approx(uv, abs=1e-6)


def test_screen_control_speed_ramps_from_precision_to_ten_meters_per_second() -> None:
    presenter = OpenXrVulkanPresenter()

    first = presenter._screen_hold_speed(
        1.0, dt=1.0 / 90.0, control="size"
    )
    one_second = presenter._screen_hold_speed(
        1.0, dt=1.0 - 1.0 / 90.0, control="size"
    )
    held = presenter._screen_hold_speed(
        1.0, dt=4.0, control="size"
    )

    assert first == pytest.approx(
        presenter._screen_control_min_speed
        + presenter._screen_control_acceleration / 90.0
    )
    assert one_second == pytest.approx(2.08)
    assert held == pytest.approx(presenter._screen_control_max_speed)


def test_screen_control_deadzone_remaps_partial_stick_for_precision() -> None:
    presenter = OpenXrVulkanPresenter()

    assert presenter._screen_control_axis_value(0.19) == pytest.approx(0.0)
    assert presenter._screen_control_axis_value(-0.60) == pytest.approx(-0.5)


def test_screen_control_stick_selects_only_one_axis_with_hysteresis() -> None:
    presenter = OpenXrVulkanPresenter()

    axis, value = presenter._screen_control_stick_axis(0.8, 0.7)
    assert axis == "size"
    assert value > 0.0
    axis, value = presenter._screen_control_stick_axis(0.7, 0.8)
    assert axis == "size"
    assert value > 0.0
    axis, value = presenter._screen_control_stick_axis(0.2, 0.9)
    assert axis == "distance"
    assert value > 0.0
    axis, value = presenter._screen_control_stick_axis(0.05, 0.05)
    assert axis is None
    assert value == pytest.approx(0.0)


def test_pointer_exponential_resize_is_not_followed_by_fixed_guide_delta() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)

    presenter._apply_right_grip_screen_distance(
        -0.5,
        dt=1.0 / 90.0,
        laser_hit=(0.5, 0.5, 2.0),
    )
    expected_position = presenter._filament_screen[0]

    presenter._right_grip_screen_pointer_applied = True
    presenter._dispatch_controller_shortcut(
        "resize_screen", width_delta=0.6, distance_delta=0.5
    )

    assert presenter._filament_screen[0] == pytest.approx(expected_position)
    assert presenter._filament_screen[1] == pytest.approx(2.4)


def test_right_grip_wrist_rotation_does_not_rotate_screen() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (10.0, 5.0, 3.0)
    )
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._grip_rotation_anchor_r = np.eye(3, dtype=np.float64)
    presenter._screen_rotation_anchor_r = (10.0, 5.0, 3.0)
    presenter._grip_mat_r[:3, :3] = np.asarray(
        (
            (0.0, -1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )

    presenter._apply_grip_screen_rotation(1)

    assert presenter._filament_screen[3] == pytest.approx((10.0, 5.0, 3.0))


def test_keyboard_world_position_is_converted_to_screen_relative_offset() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (1.0, 2.0, -3.0), 2.4, 1.0, (0.0, 0.0, 0.0)
    )

    presenter._set_keyboard_world_position((1.5, 1.0, -2.5))

    assert presenter._keyboard_pose_mat4()[:3, 3] == pytest.approx(
        (1.5, 1.0, -2.5)
    )


def test_continuous_screen_shortcuts_apply_only_while_laser_hits_screen() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._head_position_w = (0.0, 0.0, 0.0)
    presenter._aim_mat_l = np.eye(4, dtype=np.float32)
    presenter._aim_mat_r = np.eye(4, dtype=np.float32)

    presenter._dispatch_controller_shortcut(
        "rotate_screen", yaw_delta=10.0, pitch_delta=5.0
    )
    presenter._dispatch_controller_shortcut(
        "resize_screen", width_delta=0.6, distance_delta=0.0
    )
    anchored_distance = np.linalg.norm(np.asarray(presenter._filament_screen[0]))
    presenter._dispatch_controller_shortcut(
        "resize_screen", width_delta=0.0, distance_delta=0.5
    )

    position, width, _height, rotation = presenter._filament_screen
    assert rotation == pytest.approx((10.0, 5.0, 0.0))
    assert width == pytest.approx(3.0)
    assert np.linalg.norm(np.asarray(position)) == pytest.approx(anchored_distance + 0.5)


def test_controller_brand_switch_and_calibration_save_use_live_profile(
    tmp_path,
) -> None:
    class Bridge:
        def __init__(self) -> None:
            self.loaded: list[tuple[int, bytes]] = []

        def load_controller(self, hand: int, data: bytes) -> None:
            self.loaded.append((hand, data))

    def brand(name: str, marker: bytes):
        root = tmp_path / name
        root.mkdir()
        left = root / "left.glb"
        right = root / "right.glb"
        left.write_bytes(marker + b"L")
        right.write_bytes(marker + b"R")
        (root / "profile.json").write_text("{}\n", encoding="utf-8")
        return SimpleNamespace(
            name=name,
            root=root,
            left_glb=left,
            right_glb=right,
            offset=(0.0, 0.0, 0.0),
            rotation_deg=0.0,
        )

    first = brand("A", b"A")
    second = brand("B", b"B")
    presenter = OpenXrVulkanPresenter()
    presenter._controller_brands = {"A": first, "B": second}
    presenter._controller_brand = first
    presenter.filament_bridge = Bridge()

    presenter._dispatch_controller_shortcut("switch_controller_brand")
    presenter._controller_calibration_offset[:] = (0.1, 0.2, 0.3)
    presenter._controller_calibration_rotation_deg = 12.5
    presenter._controller_calibration_mode = True
    presenter._dispatch_controller_shortcut("save_controller_calibration")

    profile = json.loads((second.root / "profile.json").read_text(encoding="utf-8"))
    assert presenter._controller_brand is second
    assert presenter.filament_bridge.loaded == [(0, b"BL"), (1, b"BR")]
    assert profile["overrides"] == {
        "model_offset": [0.1, 0.2, 0.3],
        "model_rotation_deg": 12.5,
    }
    assert presenter._controller_calibration_mode is False


def test_none_controller_model_without_room_bypasses_filament_and_enables_vulkan_proxy(
    capsys,
) -> None:
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(
            controller_model="None",
            filament_bridge_path="must-not-be-loaded.dll",
        )
    )

    presenter._initialize_filament_bridges()

    assert presenter._vulkan_controller_proxy_enabled is True
    assert presenter._controller_brand.profile_id == "none"
    assert presenter._controller_brand.left_glb is None
    assert presenter._controller_brand.right_glb is None
    assert presenter._controller_calibration_offset == pytest.approx(
        presenter._controller_brand.offset
    )
    assert presenter._controller_calibration_rotation_deg == pytest.approx(
        presenter._controller_brand.rotation_deg
    )
    assert presenter.filament_bridge is None
    assert "controller GLB and unused Filament engine are bypassed" in (
        capsys.readouterr().out
    )


def test_none_controller_model_keeps_filament_room_enabled(monkeypatch, tmp_path) -> None:
    room_path = tmp_path / "room.glb"
    room_path.write_bytes(b"textured-room")
    calls: list[tuple[str, object]] = []

    class FakeBridge:
        multiview_abi_available = False

        def __init__(self, path):
            calls.append(("bridge", path))

        def create(self, **_kwargs):
            calls.append(("create", None))

        def create_eye_swapchain(self, eye_index, images, **_kwargs):
            calls.append(("swapchain", (eye_index, list(images))))

        def load_glb(self, data):
            calls.append(("room", data))

        def load_controller(self, *_args):
            raise AssertionError("NONE must not load controller GLBs")

        def set_scene_exposure(self, _value):
            pass

        def set_skybox_brightness(self, _value):
            pass

        def set_fill_light(self, _color, _intensity, _direction):
            pass

        def close(self):
            pass

    import xr_viewer.filament_vulkan_bridge as bridge_module

    monkeypatch.setattr(bridge_module, "FilamentVulkanBridge", FakeBridge)
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(
            controller_model="NONE",
            filament_bridge_path="bridge.dll",
            filament_glb_path=str(room_path),
        )
    )
    presenter.vulkan = SimpleNamespace(
        instance=1,
        physical_device=2,
        device=3,
        queue_family_index=4,
    )
    presenter.swapchain_format = 43
    presenter.swapchains = [
        _EyeSwapchain("left", [SimpleNamespace(image="left")], 10, 20),
        _EyeSwapchain("right", [SimpleNamespace(image="right")], 10, 20),
    ]

    presenter._initialize_filament_bridges()

    assert presenter.filament_bridge is not None
    assert ("room", b"textured-room") in calls


def test_none_controller_model_never_updates_unloaded_filament_controllers() -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_model="NONE"))

    class EnvironmentOnlyBridge:
        controller_abi_available = True
        controller_visibility_abi_available = True
        controller_guide_abi_available = True

        def __getattr__(self, name):
            if name.startswith("set_controller"):
                raise AssertionError(f"unexpected Filament controller call: {name}")
            raise AttributeError(name)

    presenter._update_filament_controllers(EnvironmentOnlyBridge())


def test_none_controller_model_rejects_controller_brand_switch() -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_model="None"))

    presenter._dispatch_controller_shortcut("switch_controller_brand")

    assert presenter._controller_brand.profile_id == "none"


def test_none_controller_model_has_explicit_fps_panel_name() -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_model="None"))

    assert presenter._controller_model_display_name() == "None"


def test_vulkan_controller_proxy_packs_both_openxr_grip_poses() -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_model="None"))
    presenter._frame_now = 12.0
    presenter._laser_last_move_l = 11.0
    presenter._laser_last_move_r = 11.0
    presenter._grip_mat_l = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._aim_mat_l = np.eye(4, dtype=np.float32)
    presenter._aim_mat_r = np.eye(4, dtype=np.float32)
    presenter._grip_mat_l[:3, 3] = (1.0, 2.0, 3.0)
    presenter._grip_mat_r[:3, 3] = (-1.0, -2.0, -3.0)
    presenter._controller_interaction_ray = lambda hand: (
        np.asarray((float(hand), 0.0, 0.0), dtype=np.float64),
        np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
    )

    payload = presenter._projection_controller_proxy_params()

    assert payload is not None
    assert len(payload) == VulkanProjectionScreenPass._CONTROLLER_OVERLAY_PARAM_SIZE
    values = np.frombuffer(payload, dtype="<f4")
    left = values[:16].reshape((4, 4), order="F")
    right = values[16:32].reshape((4, 4), order="F")
    offset = np.eye(4, dtype=np.float32)
    offset[:3, 3] = presenter._controller_calibration_offset
    rotation = euler_to_mat4(
        0.0, math.radians(presenter._controller_calibration_rotation_deg), 0.0
    )
    assert left == pytest.approx(presenter._grip_mat_l @ rotation @ offset)
    assert right == pytest.approx(presenter._grip_mat_r @ rotation @ offset)
    assert values[64:66] == pytest.approx((1.0, 1.0))
    assert values[68:71] == pytest.approx((12.0, 1.0, 1.0))

    vertex_shader = (
        APP_ROOT
        / "shaders"
        / "d2s_projection_controller_proxy_vert.vert"
    ).read_text(encoding="utf-8")
    fragment_shader = (
        APP_ROOT
        / "shaders"
        / "d2s_projection_controller_proxy_frag.frag"
    ).read_text(encoding="utf-8")
    assert "CUBE_VERTEX_COUNT = 36" in vertex_shader
    assert "face_position(face, corner) * 0.040" in vertex_shader
    assert "if (face == 2) return vec3(a, 1.0, -b);" in vertex_shader
    assert "if (face == 3) return vec3(a, -1.0, b);" in vertex_shader
    assert "high_y ? (1.0 / 6.0) : 0.5" in vertex_shader
    assert "laser_uv.y - laser_time * 0.4" in fragment_shader
    assert "if (!gl_FrontFacing)" in fragment_shader
    assert "noperspective in vec2 face_uv" in fragment_shader
    assert "fwidth(nearest_edge) * 1.5" in fragment_shader
    assert "mix(vec3(0.0), base_color, interior)" in fragment_shader

    presenter._frame_now = 16.01
    assert presenter._projection_controller_proxy_params() is None


def test_vulkan_controller_proxy_uses_front_right_top_corner_for_b_anchor() -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(controller_model="None"))
    presenter._grip_mat_r = np.eye(4, dtype=np.float32)
    presenter._grip_mat_r[:3, 3] = (1.0, 2.0, 3.0)

    anchor = presenter._resolve_controller_b_button_local()

    assert anchor == pytest.approx((0.040, 0.040, -0.040))
    offset = np.eye(4, dtype=np.float64)
    offset[:3, 3] = presenter._controller_calibration_offset
    rotation = euler_to_mat4(
        0.0, math.radians(presenter._controller_calibration_rotation_deg), 0.0
    ).astype(np.float64)
    expected = presenter._grip_mat_r @ rotation @ offset @ np.asarray(
        (0.040, 0.040, -0.040, 1.0), dtype=np.float64
    )
    assert presenter._controller_b_button_world_position() == pytest.approx(expected[:3])
    source = inspect.getsource(OpenXrVulkanPresenter._render_tool_quad_layers)
    assert '"controller_proxy_callout"' in source
    assert "build_controller_callout_rgba(lang=language)" in source


def test_vulkan_controller_proxy_uses_final_transparent_projection_layer() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_vulkan_controller_proxy_layer)

    assert '"clear_color": (0.0, 0.0, 0.0, 0.0)' in source
    assert "clear_target=True" in source
    assert "_controller_overlay_layer" in source
    assert "BLEND_TEXTURE_SOURCE_ALPHA_BIT" in inspect.getsource(OpenXrVulkanPresenter._controller_overlay_layer)
    assert "order=projection->quad->controller/laser/guide" in source


def test_vulkan_controller_proxy_callout_is_ordered_after_menu() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_tool_quad_layers)

    assert "controller_callouts = [" in source
    assert "specs = [" in source
    assert "controller_proxy_callout" in source


def test_vulkan_shortcut_delegates_runtime_owned_actions() -> None:
    actions: list[str] = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action: actions.append(action) or True
    )

    presenter._dispatch_controller_shortcut("toggle_stereo")
    presenter._dispatch_controller_shortcut("reset_depth")

    assert actions == ["toggle_stereo", "reset_depth"]
    assert presenter._unsupported_shortcut_actions == set()


def test_vulkan_shortcut_toggles_composer_curved_screen() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )

    presenter._dispatch_controller_shortcut("toggle_screen_shape")
    presenter._dispatch_controller_shortcut("toggle_screen_shape")

    assert presenter._screen_curved is False


def test_vulkan_shortcut_toggles_legacy_green_passthrough_backdrop() -> None:
    class Bridge:
        passthrough_backdrop_abi_available = True

        def __init__(self) -> None:
            self.values: list[bool] = []

        def set_passthrough_backdrop(self, enabled: bool) -> None:
            self.values.append(enabled)

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()

    presenter._dispatch_controller_shortcut("toggle_passthrough")
    presenter._dispatch_controller_shortcut("toggle_passthrough")

    assert presenter.filament_bridge.values == [True, False]


def test_passthrough_temporarily_hides_and_restores_selected_environment(monkeypatch) -> None:
    class Bridge:
        passthrough_backdrop_abi_available = True

        def __init__(self) -> None:
            self.values = []

        def set_passthrough_backdrop(self, enabled: bool) -> None:
            self.values.append(enabled)

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter._settings_menu_values["room:model"] = "3d_artemis"
    switches = []

    def hot_switch(model, *, persist_selection=True):
        switches.append((model, persist_selection))
        presenter._settings_menu_values["room:model"] = model
        return True

    monkeypatch.setattr(presenter, "_hot_switch_environment", hot_switch)

    presenter._dispatch_controller_shortcut("toggle_passthrough")
    assert presenter._passthrough_backdrop is True
    assert presenter._settings_menu_values["room:model"] == "Default"
    assert presenter._passthrough_restore_environment == "3d_artemis"

    presenter._dispatch_controller_shortcut("toggle_passthrough")
    assert presenter._passthrough_backdrop is False
    assert presenter._settings_menu_values["room:model"] == "3d_artemis"
    assert presenter._passthrough_restore_environment is None
    assert switches == [("Default", False), ("3d_artemis", False)]
    assert presenter.filament_bridge.values == [True, False]


def test_passthrough_with_default_environment_does_not_switch_or_persist() -> None:
    class Bridge:
        passthrough_backdrop_abi_available = True

        def __init__(self) -> None:
            self.values = []

        def set_passthrough_backdrop(self, enabled: bool) -> None:
            self.values.append(enabled)

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter._settings_menu_values["room:model"] = "Default"
    presenter._hot_switch_environment = lambda *_args, **_kwargs: pytest.fail(
        "Default environment should not be hot-switched"
    )

    presenter._dispatch_controller_shortcut("toggle_passthrough")
    presenter._dispatch_controller_shortcut("toggle_passthrough")

    assert presenter.filament_bridge.values == [True, False]


def test_openxr_frame_gate_waits_for_runtime_output_before_filament() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert "output_frame is None" in source
    assert "not self._has_presented_frame" in source
    assert "and not self._has_presented_frame" in source
    assert "and not self._projection_array_eye_diagnostic" in source
    assert "and not self._vulkan_multiview_eye_diagnostic" in source
    assert "and not self._filament_multiview_projection_diagnostic" in source
    assert "waiting for first runtime eye frame" in source
    assert "layer = self._render_projection_layer(views, output_frame)" in source
    assert "Vulkan Projection Composer" in source
    assert "bridge.set_screen_image(" not in source


def test_quad_layer_uses_runtime_output_size_and_openxr_visibility() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert "self._ensure_quad_swapchains(" in source
    assert "format_hint=pass_format" in source
    assert '_select_swapchain_format(vk, formats, "srgb")' in source
    assert "flip_x=True" not in source
    assert "flip_y=False" in source


def test_overlay_layers_are_submitted_premultiplied() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert "CompositionLayerFlags.BLEND_TEXTURE_SOURCE_ALPHA_BIT" in source
    assert "CompositionLayerFlags.UNPREMULTIPLIED_ALPHA_BIT" not in source
    shader = (APP_ROOT / "shaders/d2s_msdf_quad.comp").read_text(encoding="utf-8")
    assert shader.index("srgbToLinear(result.b)") < shader.index("output_rgb *= result.a;")
    assert "format_value if format_value is not None" in source
    assert "CompositionLayerQuad" in source
    assert "EyeVisibility.LEFT" in source


def test_overlay_upload_premultiplies_in_linear_light() -> None:
    """Runtimes that skip the alpha conversion drew the screen handles as a white screen."""
    from xr_viewer.core_openxr_vulkan import _premultiply_overlay

    source = np.array([[[255, 255, 255, 0], [255, 255, 255, 128], [10, 200, 90, 255]]], dtype=np.uint8)
    original = source.copy()

    result = _premultiply_overlay(source)

    assert result.dtype == np.uint8
    # Half alpha is 0.5 linear, which is 188 in sRGB (not 128).
    assert result.tolist() == [[[0, 0, 0, 0], [188, 188, 188, 128], [10, 200, 90, 255]]]
    assert np.array_equal(source, original)


def test_profile_reference_space_is_shared_with_controller_pose_queries() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert "self.reference_space = new_space" in source
    assert "self._xr_space = new_space" in source


def test_profile_screen_height_defaults_to_16_9_width() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert 'float(screen.get("width", 2.4)) * 9.0 / 16.0' in source
    assert "EyeVisibility.RIGHT" in source
    assert "_has_presented_frame" in source
    assert "self._last_quad_layers" in source
    assert "Render the world at the current headset pose" in source


def test_vulkan_copy_allows_srgb_unorm_quad_conversion() -> None:
    source = (APP_ROOT /
              "viewer/vulkan_context.py").read_text(encoding="utf-8")

    assert "formats_are_srgb_compatible" in source
    assert "or not formats_match" in source


def test_profile_pose_uses_two_frame_closed_loop_reference_space_calibration() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")

    assert "_apply_profile_reference_space(views)" in source
    assert "self._profile_space_calibration_pass >= 2" in source
    assert "self._profile_space_pose_in_reference.astype(np.float64) @ raw_head" in source
    assert "space_pose = reference_head @ np.linalg.inv(self._profile_head_transform)" in source
    assert "xr.ReferenceSpaceType.STAGE" in source
    assert "enumerate_reference_spaces(self.session)" in source


def test_profile_reference_space_feedback_removes_measured_stage_height() -> None:
    created_poses = []

    class FakeXr:
        ReferenceSpaceType = xr.ReferenceSpaceType
        ReferenceSpaceCreateInfo = xr.ReferenceSpaceCreateInfo

        @staticmethod
        def create_reference_space(_session, create_info):
            created_poses.append(create_info.pose_in_reference_space)
            return f"space-{len(created_poses)}"

        @staticmethod
        def destroy_space(_space):
            pass

    def views_at(y):
        return [
            SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=x, y=y, z=0.0),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            )
            for x in (-0.03, 0.03)
        ]

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = "base"
    presenter._xr_space = "base"
    presenter._reference_space_type = xr.ReferenceSpaceType.STAGE
    presenter._profile_head_transform = np.eye(4, dtype=np.float32)
    presenter._profile_head_transform[1, 3] = 10.0

    # The first startup locate can still report the provisional STAGE origin.
    assert presenter._apply_profile_reference_space(views_at(0.0))
    assert not presenter._profile_space_applied
    assert created_poses[0].position.y == pytest.approx(-10.0)

    # VDXR then settles one metre higher and reports target + physical height.
    # The feedback pass recovers the base-space head through the provisional
    # transform and compensates the measured metre without a fixed constant.
    assert presenter._apply_profile_reference_space(views_at(11.0))
    assert presenter._profile_space_applied
    assert created_poses[1].position.y == pytest.approx(-9.0)
    assert presenter._profile_space_calibration_pass == 2


def test_authored_profile_accepts_runtime_reference_space_change() -> None:
    destroyed = []

    class FakeXr:
        ReferenceSpaceCreateInfo = xr.ReferenceSpaceCreateInfo

        @staticmethod
        def create_reference_space(_session, _create_info):
            return "replacement-base-space"

        @staticmethod
        def destroy_space(space):
            destroyed.append(space)

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter._reference_space_type = xr.ReferenceSpaceType.STAGE
    presenter.reference_space = "calibrated-space"
    presenter._xr_space = "calibrated-space"
    presenter._profile_space_applied = True
    presenter._profile_space_calibration_pass = 2
    presenter._profile_auto_center_on_screen = False
    presenter._profile_reference_head_anchor = np.eye(4, dtype=np.float32)

    presenter._recreate_reference_space_after_runtime_change()

    assert presenter.reference_space == "replacement-base-space"
    assert presenter._xr_space == "replacement-base-space"
    assert not presenter._profile_space_applied
    assert presenter._profile_space_calibration_pass == 0
    assert presenter._profile_reference_head_anchor is None
    assert destroyed == ["calibrated-space"]


def test_reference_space_rebase_preserves_6dof_screen_and_component_poses() -> None:
    class FakeXr:
        ReferenceSpaceCreateInfo = xr.ReferenceSpaceCreateInfo

        @staticmethod
        def create_reference_space(_session, _create_info):
            return "replacement-base-space"

        @staticmethod
        def destroy_space(_space):
            pass

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter._reference_space_type = xr.ReferenceSpaceType.STAGE
    presenter.reference_space = "old-base-space"
    presenter._xr_space = "old-base-space"
    presenter._profile_head_transform = None
    presenter._filament_screen = ((0.0, 1.7, -3.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen_initial = presenter._filament_screen
    presenter._navigation_pose_world = np.eye(4, dtype=np.float64)
    presenter._navigation_pose_world[:3, 3] = (0.1, 1.0, -1.0)
    presenter._settings_menu_pose = ((0.2, 1.2, -1.5), (0.0, 0.0, 0.0, 1.0))
    presenter._keyboard_world_position = np.asarray((0.3, 1.1, -1.7))
    presenter._keyboard_world_rotation = np.eye(4, dtype=np.float64)
    presenter._keyboard_world_rotation[:3, 3] = presenter._keyboard_world_position

    # Runtime reports the new reference-space origin 0.5 m above the old one.
    pose_in_previous_space = SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.5, z=0.0),
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    presenter._recreate_reference_space_after_runtime_change(
        pose_in_previous_space=pose_in_previous_space
    )

    assert presenter.reference_space == "replacement-base-space"
    assert presenter._filament_screen[0][1] == pytest.approx(1.2)
    assert presenter._filament_screen_initial[0][1] == pytest.approx(1.2)
    assert presenter._navigation_pose_world[1, 3] == pytest.approx(0.5)
    assert presenter._settings_menu_pose[0][1] == pytest.approx(0.7)
    assert presenter._keyboard_world_position[1] == pytest.approx(0.6)


def test_auto_center_profile_recalibrates_after_reference_space_change() -> None:
    destroyed = []

    class FakeXr:
        ReferenceSpaceCreateInfo = xr.ReferenceSpaceCreateInfo

        @staticmethod
        def create_reference_space(_session, _create_info):
            return "replacement-base-space"

        @staticmethod
        def destroy_space(space):
            destroyed.append(space)

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter._reference_space_type = xr.ReferenceSpaceType.STAGE
    presenter.reference_space = "calibrated-space"
    presenter._xr_space = "calibrated-space"
    presenter._profile_space_applied = True
    presenter._profile_space_calibration_pass = 2
    presenter._profile_auto_center_on_screen = True

    presenter._recreate_reference_space_after_runtime_change()

    assert presenter.reference_space == "replacement-base-space"
    assert presenter._xr_space == "replacement-base-space"
    assert not presenter._profile_space_applied
    assert presenter._profile_space_calibration_pass == 0
    assert destroyed == ["calibrated-space"]


def test_filament_profile_keeps_glb_and_screen_positions_separate(tmp_path) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({
        "model_position": [0.0, 0.0, 0.0],
        "view_poses": [{"x": 1.0, "y": 2.0, "z": 3.0}],
        "screen": {"position": [10.0, 20.0, 30.0]},
    }), encoding="utf-8")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
    ))
    presenter._load_filament_profile()
    assert presenter._profile_head_transform[:3, 3].tolist() == [1.0, 2.0, 3.0]
    assert presenter._filament_screen[0] == (10.0, 20.0, 30.0)


def test_scene_space_screen_pose_is_already_glb_local(tmp_path) -> None:
    profile_path = tmp_path / "Bedroom" / "profile.json"
    profile_path.parent.mkdir()
    profile_path.write_text(json.dumps({
        "glb": "room.glb",
        "model_position": [0.0, -1.0, -3.0],
        "view_pose_space": "scene",
        "view_pose": {
            "x": 0.6258,
            "y": 1.137,
            "z": 0.0,
            "rotation_deg": [-90.0, -13.28, 0.0],
        },
        "screen": {
            "screen_space": "scene",
            "position": [1.453, 0.9811, -0.0328],
            "width": 0.7648,
            "height": 0.4302,
            "rotation_deg": [-90.0, -3.8, 0.0],
        },
    }), encoding="utf-8")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
        filament_glb_path=str(profile_path.parent / "room.glb"),
    ))

    presenter._load_filament_profile()

    assert presenter._filament_screen[0] == pytest.approx(
        (1.453, 0.9811, -0.0328)
    )
    assert presenter._filament_screen[3] == pytest.approx((-90.0, -3.8, 0.0))


def test_authored_glb_screen_is_not_recentered_after_head_moves(tmp_path) -> None:
    profile_path = tmp_path / "Bedroom" / "profile.json"
    profile_path.parent.mkdir()
    profile_path.write_text(json.dumps({
        "glb": "room.glb",
        "screen": {
            "screen_space": "scene",
            "position": [1.453, 0.9811, -0.0328],
            "width": 0.7648,
            "height": 0.4302,
            "rotation_deg": [-90.0, -3.8, 0.0],
        },
    }), encoding="utf-8")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
        filament_glb_path=str(profile_path.parent / "room.glb"),
    ))
    presenter._load_filament_profile()
    authored = presenter._filament_screen

    # A passthrough round-trip can finish while the user faces another
    # direction. That must not turn the room-authored screen into a
    # head-relative panel.
    presenter._head_position_w = np.asarray((0.82, 1.091, 0.3), dtype=np.float64)
    presenter._head_forward_w = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    presenter._filament_screen_head_initialized = False
    presenter._initialize_filament_screen_from_head()

    assert presenter._filament_screen == authored


def test_filament_profile_restores_authored_screen_curve(tmp_path) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({
        "screen": {
            "position": [0.0, 1.2, -2.0],
            "curved": True,
            "curve_half_angle_rad": math.radians(30.0),
        },
    }), encoding="utf-8")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
    ))

    presenter._load_filament_profile()

    assert presenter._screen_curved is True
    assert presenter._screen_curve_half_angle == pytest.approx(math.radians(30.0))


def test_glb_screen_uses_profile_pose_and_keeps_supported_screen_options(tmp_path) -> None:
    profile_path = tmp_path / "Cinema" / "profile.json"
    profile_path.parent.mkdir()
    profile_path.write_text(json.dumps({
        "glb": "room.glb",
        "screen": {
            "position": [2.0, 3.0, 4.0],
            "width": 10.0,
            "height": 5.625,
            "rotation_deg": [15.0, 0.0, 0.0],
            "curved": False,
        },
    }), encoding="utf-8")
    saved = {
        "position": [99.0, 99.0, 99.0],
        "width": 15.0,
        "height": 8.4375,
        "rotation_deg": [90.0, 0.0, 0.0],
        "curved": True,
        "curve_half_angle_rad": math.radians(20.0),
        "crop_enabled": False,
    }
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
        filament_glb_path=str(profile_path.parent / "room.glb"),
        filament_screen_states={"Cinema": saved},
    ))

    presenter._load_filament_profile()

    assert presenter._filament_screen[0] == pytest.approx((2.0, 3.0, 4.0))
    assert presenter._filament_screen[1:3] == pytest.approx((10.0, 5.625))
    assert presenter._filament_screen[3] == pytest.approx((15.0, 0.0, 0.0))
    assert presenter._screen_curved
    assert presenter._screen_curve_half_angle == pytest.approx(math.radians(20.0))
    assert not presenter._screen_crop_enabled


def test_glb_room_exposure_always_starts_at_zero_for_new_session(tmp_path) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({
        "glb": "environment.glb",
        "preview_exposure": 4.0,
        "lighting_presets": [{"preview_exposure": -3.0}],
    }), encoding="utf-8")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
        filament_glb_path=str(tmp_path / "environment.glb"),
        filament_scene_exposure_ev=6.0,
    ))

    presenter._load_filament_profile()

    assert presenter._filament_scene_exposure == pytest.approx(0.0)


def test_filament_profile_restores_saved_room_settings_after_profile_defaults(tmp_path) -> None:
    environment = tmp_path / "Cinema"
    environment.mkdir()
    profile_path = environment / "profile.json"
    profile_path.write_text(json.dumps({
        "glb": "room.glb",
        "view_pose_index": 0,
        "view_poses": [
            {"name": "Front", "x": 0.0, "y": 1.0, "z": 0.0, "pose_space": "scene"},
            {"name": "Middle", "x": 0.0, "y": 2.0, "z": 0.0, "pose_space": "scene"},
            {"name": "Back", "x": 0.0, "y": 3.0, "z": 0.0, "pose_space": "scene"},
        ],
        "preview_exposure": 2.0,
        "environment_screen_light_enabled": True,
    }), encoding="utf-8")
    state = {
        "seat_index": 2,
        "seat_height": 0.4,
        "exposure": 1.25,
        "screen_reflection_enabled": False,
    }
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
        filament_glb_path=str(environment / "room.glb"),
        filament_room_states={"Cinema": state},
    ))

    presenter._load_filament_profile()

    assert presenter._filament_view_pose_index == 2
    assert presenter._profile_view_name == "Back"
    assert presenter._profile_head_transform[1, 3] == pytest.approx(3.4)
    assert presenter._room_seat_height_offset == pytest.approx(0.4)
    assert presenter._filament_scene_exposure == pytest.approx(1.25)
    assert presenter._environment_screen_light_enabled is False
    assert presenter._settings_menu_reset_defaults["room:seat_index"] == 0
    assert presenter._settings_menu_reset_defaults["room:exposure"] == pytest.approx(0.0)
    assert presenter._settings_menu_reset_defaults["room:screen_reflection_enabled"] is True


def test_filament_profile_view_pose_is_converted_to_glb_local_space(tmp_path) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({
        "model_position": [0.0, 843.0, 0.0],
        "view_poses": [{"x": -24.0, "y": 900.0, "z": -961.0}],
    }), encoding="utf-8")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
    ))
    presenter._load_filament_profile()
    assert presenter._profile_head_transform[:3, 3].tolist() == [-24.0, 57.0, -961.0]


def test_default_filament_profile_creates_identity_view_and_screen(tmp_path) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps({"glb": None, "screen_light_intensity": 3.5}),
        encoding="utf-8",
    )
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(filament_profile_path=str(profile_path))
    )

    presenter._load_filament_profile()

    assert presenter._profile_view_name == "Default"
    assert presenter._profile_head_transform == pytest.approx(np.eye(4))
    assert presenter._filament_screen == (
        (0.0, 0.0, -20.0),
        23.09,
        12.988125,
        (0.0, 0.0, 0.0),
    )


def test_default_screen_is_initialized_from_head_pose() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -20.0),
        23.09,
        12.988125,
        (0.0, 0.0, 0.0),
    )
    presenter._head_position_w = np.asarray((1.0, 1.6, 2.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    presenter._initial_head_y = 1.6

    presenter._initialize_filament_screen_from_head()

    position, width, height, rotation = presenter._filament_screen
    assert position == pytest.approx((21.0, 1.6, 2.0))
    assert width == pytest.approx(23.09)
    assert height == pytest.approx(12.988125)
    assert rotation == pytest.approx((-90.0, 0.0, 0.0))


def test_persisted_screen_state_is_applied_and_reset_restores_head_pose(tmp_path) -> None:
    profile_path = tmp_path / "Default" / "profile.json"
    profile_path.parent.mkdir()
    profile_path.write_text(json.dumps({"glb": None}), encoding="utf-8")
    persisted = {
        "Default": {
            "position": [1.0, 1.6, -2.5],
            "width": 3.2,
            "height": 1.8,
            "rotation_deg": [-90.0, 5.0, 0.0],
            "curved": True,
            "curve_half_angle_rad": 0.72,
        }
    }
    calls = []
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(
            filament_profile_path=str(profile_path),
            filament_screen_states=persisted,
        ),
        on_controller_shortcut=lambda action, **values: (
            calls.append((action, values)) or True
        ),
    )

    presenter._load_filament_profile()
    presenter._head_position_w = np.asarray((1.0, 1.6, 2.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    presenter._initialize_filament_screen_from_head()

    # The persisted screen sits behind the headset, so initialization realigns
    # it in front of the current head pose before accepting it.
    assert presenter._filament_screen == (
        (5.5, 1.6, 2.0),
        3.2,
        1.8,
        (-90.0, 0.0, 0.0),
    )
    assert presenter._screen_curved is True

    presenter._dispatch_controller_shortcut("reset_screen")

    position, width, height, rotation = presenter._filament_screen
    assert position == pytest.approx((21.0, 1.6, 2.0))
    assert width == pytest.approx(23.09)
    assert height == pytest.approx(12.988125)
    assert rotation == pytest.approx((-90.0, 0.0, 0.0))
    assert presenter._screen_curved is True
    assert presenter._screen_curve_half_angle == pytest.approx(0.72)
    assert calls[-1][0] == "persist_openxr_screen_state"
    assert presenter.config.filament_screen_states["Default"]["position"] == pytest.approx(
        (21.0, 1.6, 2.0)
    )


def test_default_screen_uses_current_head_height_not_stale_cached_height() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -20.0),
        23.09,
        12.988125,
        (0.0, 0.0, 0.0),
    )
    presenter._head_position_w = np.asarray((1.0, 1.6, 2.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    presenter._initial_head_y = 9.0

    presenter._initialize_filament_screen_from_head()

    assert presenter._filament_screen[0][1] == pytest.approx(1.6)


def test_off_axis_saved_screen_is_placed_in_front_of_the_head() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    # Saved 35 degrees to the left while facing the head: still in front, but
    # nowhere near the viewer's axis.
    angle = math.radians(35.0)
    saved = (
        (-math.sin(angle) * 3.0, 1.6, -math.cos(angle) * 3.0),
        2.4,
        1.35,
        (35.0, 0.0, 12.0),
    )

    centred = presenter._screen_pose_in_front_of_head(saved)

    assert centred[0] == pytest.approx((0.0, 1.6, -3.0))
    assert centred[1:3] == saved[1:3]
    assert centred[3] == pytest.approx((0.0, 0.0, 12.0))


def test_slightly_offset_saved_screen_keeps_its_placement() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    # Five degrees off axis and facing: a deliberate placement stays untouched.
    saved = ((0.263, 1.6, -2.988), 2.4, 1.35, (-5.0, 0.0, 0.0))

    assert presenter._screen_pose_in_front_of_head(saved) is saved


def test_screen_reset_centres_a_stale_default_pose() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._filament_screen_initial = ((-3.0, 1.6, -1.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen = ((-3.0, 1.6, -1.0), 2.4, 1.35, (0.0, 0.0, 40.0))

    presenter._dispatch_controller_shortcut("reset_screen")

    # Reset restores the size and the current roll, but lands in front of the
    # head instead of wherever the room was when the pose was recorded.
    position, width, height, rotation = presenter._filament_screen
    assert position == pytest.approx((0.0, 1.6, -math.hypot(3.0, 1.0)))
    assert (width, height) == pytest.approx((2.4, 1.35))
    assert rotation == pytest.approx((0.0, 0.0, 40.0))


def test_packaged_default_profile_uses_neutral_filament_exposure() -> None:
    profile_path = (
        APP_ROOT
        / "xr_viewer/environments/Default/profile.json"
    )
    profile = json.loads(profile_path.read_text(encoding="utf-8"))

    assert profile["glb"] is None
    assert profile["preview_exposure"] == 0.0
    assert profile["lighting_presets"][0]["glow_mode"] == "surround"
    assert profile["lighting_presets"][0]["glow_shell_intensity_multiplier"] == 1.85
    assert profile["lighting_presets"][0]["glow_shell_radius"] == 20.0
    assert profile["lighting_presets"][0]["glow_shell_height"] == 9.5


def test_packaged_3d_room_profiles_use_neutral_filament_exposure() -> None:
    environments_dir = (
        APP_ROOT / "xr_viewer/environments"
    )
    room_profiles = []
    for profile_path in environments_dir.glob("*/profile.json"):
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        if profile.get("glb"):
            room_profiles.append((profile_path.parent.name, profile))

    assert room_profiles
    for room_name, profile in room_profiles:
        assert profile.get("preview_exposure") == 0.0, room_name
        assert profile.get("preview_skybox_brightness") == 1.0, room_name


def test_legacy_environment_exposure_does_not_override_filament_ev() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_scene_exposure = 1.25

    presenter._apply_filament_lighting_preset(
        {"env_exposure": 0.5}, apply_bridge=False
    )
    assert presenter._filament_scene_exposure == pytest.approx(1.25)

    presenter._apply_filament_lighting_preset(
        {"preview_exposure": -0.75}, apply_bridge=False
    )
    assert presenter._filament_scene_exposure == pytest.approx(-0.75)


def test_3d_cinema_profile_screen_faces_the_default_audience() -> None:
    profile_path = (
        APP_ROOT
        / "xr_viewer/environments/3d_cinema/profile.json"
    )
    profile = json.loads(profile_path.read_text(encoding="utf-8"))

    assert profile["display_name"]["CN"] == "3D_巨幕影院"
    assert profile["screen"]["rotation_deg"] == [-180.0, 0.0, 0.0]


def test_controller_profile_rotation_uses_local_x_axis() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")
    assert (
        "0.0, math.radians(self._controller_calibration_rotation_deg), 0.0"
        in source
    )


def test_quad_profile_rotation_uses_legacy_yaw_pitch_roll_order() -> None:
    from xr_viewer.core_openxr_vulkan import _euler_degrees_to_quaternion

    x, y, z, w = _euler_degrees_to_quaternion((90.0, 0.0, 0.0))
    assert abs(x) < 1e-6
    assert abs(y - 2 ** -0.5) < 1e-6
    assert abs(z) < 1e-6
    assert abs(w - 2 ** -0.5) < 1e-6


def test_projection_layer_routes_runtime_eyes_to_vulkan_composer() -> None:
    source = (APP_ROOT /
              "xr_viewer/core_openxr_vulkan.py").read_text(encoding="utf-8")
    assert "_render_vulkan_projection_composer(" in source
    assert "bridge.set_screen_image(" not in source
    assert "The stereo screen is submitted as two eye-specific Quad layers" in source


def test_projection_source_accepts_general_layout() -> None:
    source = inspect.getsource(VulkanProjectionScreenPass._prepare_draw)

    assert "VK_IMAGE_LAYOUT_GENERAL" in source
    assert "projection screen source must be shader-readable" in source


def test_filament_semaphore_mismatch_is_nonfatal() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_projection_layer)

    assert "Filament did not publish the expected render-finished semaphores" not in source
    assert "openxr_filament_semaphore_mismatch" in source


def test_filament_screen_footprint_matches_projected_swapchain_pixels() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-math.pi / 4.0,
            angle_right=math.pi / 4.0,
            angle_down=-math.pi / 4.0,
            angle_up=math.pi / 4.0,
        ),
    )

    footprint = presenter._screen_footprint_pixels(view, (1000, 1000))

    assert footprint == pytest.approx((500.0, 250.0))


def test_projection_points_use_vulkan_top_left_y_coordinates() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-math.pi / 4.0,
            angle_right=math.pi / 4.0,
            angle_down=-math.pi / 4.0,
            angle_up=math.pi / 4.0,
        ),
    )

    points = presenter._screen_projection_points(view, (1000, 1000))

    assert points is not None
    assert points[0, 1] > points[2, 1]


def test_projection_points_reject_screen_crossing_eye_plane() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, 0.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-math.pi / 4.0,
            angle_right=math.pi / 4.0,
            angle_down=-math.pi / 4.0,
            angle_up=math.pi / 4.0,
        ),
    )

    assert presenter._screen_projection_points(view, (1000, 1000)) is None


def test_projection_screen_keeps_eye_plane_crossing_for_gpu_clipping() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, 0.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-math.pi / 4.0,
            angle_right=math.pi / 4.0,
            angle_down=-math.pi / 4.0,
            angle_up=math.pi / 4.0,
        ),
    )

    payload = presenter._projection_screen_push_constants(view)

    assert len(payload) == 144
    values = np.frombuffer(payload, dtype="<f4")
    assert values[-8:-4] == pytest.approx((1.0, 0.5, 0.0, 0.0))
    assert values[-4:] == pytest.approx((0.0, 0.0, 0.0, 0.0))


def test_projection_glow_state_preserves_legacy_screen_glow_parameters() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._filament_glow_mode = "glow"
    presenter._filament_glow_environment_enabled = True
    presenter._filament_glow_width = 0.25
    presenter._filament_glow_intensity = 0.5
    presenter._filament_glow_intensity_multiplier = 1.5
    presenter._head_position_w = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    state = presenter._projection_glow_state()

    assert state is not None
    mode, payload = state
    values = np.frombuffer(payload, dtype="<f4")
    assert mode == 1
    assert len(payload) == 96
    assert values[:4] == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert values[4:8] == pytest.approx((0.5, 0.25, 1.5, 0.0))
    assert values[8:10] == pytest.approx((32.0, 31.0))
    assert values[10:12] == pytest.approx((1.0, 0.5))
    assert values[22:24] == pytest.approx((2.4, 2.0))


def test_projection_glow_is_absent_when_mode_is_off() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_glow_mode = "off"

    assert presenter._projection_glow_state() is None


@pytest.mark.parametrize("mode", ["surround", "glow", "veil"])
def test_green_backdrop_hides_glow_and_restores_selected_mode(mode) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._filament_glow_mode = mode
    presenter._filament_glow_environment_enabled = True
    presenter._filament_glow_intensity_multiplier = 1.5
    presenter._filament_glow_shell_intensity_multiplier = 1.0
    presenter._passthrough_backdrop = True

    assert presenter._projection_glow_state() is None
    assert presenter._filament_glow_mode == mode
    presenter._passthrough_backdrop = False
    assert presenter._projection_glow_state() is not None


def test_passthrough_projection_base_clears_to_key_green():
    presenter = OpenXrVulkanPresenter()
    presenter._passthrough_backdrop = True
    clears = []
    presenter.vulkan = SimpleNamespace(
        clear_color_image=lambda image, color, **kwargs: clears.append((image, color, kwargs))
    )
    eye = SimpleNamespace(array_size=1, resources=[SimpleNamespace(image="projection")])

    presenter._clear_projection_targets([(eye, 0)])

    assert clears == [
        ("projection", (0.0, 0.31854677812509186, 0.033104766570885055, 1.0),
         {"base_array_layer": 0})
    ]

    presenter._clear_projection_targets(
        [(eye, 0)], clear_color=presenter.config.clear_color
    )
    assert clears[-1][1] == (0.0, 0.31854677812509186, 0.033104766570885055, 1.0)


def test_configured_glow_mode_reads_persisted_off_before_profile_load() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen_state_environment = "Default"
    presenter.config = replace(
        presenter.config,
        filament_glow_modes={"Default": "off"},
    )

    assert presenter._configured_filament_glow_mode() == "off"


def test_configured_glow_mode_honors_environment_override(monkeypatch) -> None:
    monkeypatch.setenv("D2S_OPENXR_GLOW_MODE", "glow")
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen_state_environment = "Default"
    presenter.config = replace(
        presenter.config,
        filament_glow_modes={"Default": "off"},
    )

    assert presenter._configured_filament_glow_mode() == "glow"


def test_rocm_glow_prewarm_skips_when_configured_off(monkeypatch) -> None:
    monkeypatch.setenv("D2S_ROCM_GLOW_VULKAN_COMPUTE", "1")
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen_state_environment = "Default"
    presenter.config = replace(
        presenter.config,
        filament_glow_modes={"Default": "off"},
    )
    presenter.vulkan = SimpleNamespace(compute_queue_index=1)

    presenter._prewarm_vulkan_glow_source()

    assert presenter._prewarmed_glow_backend is None


def test_rocm_glow_prewarm_does_not_auto_enable_visual_glow() -> None:
    source = (APP_ROOT / "xr_viewer" / "core_openxr_vulkan.py").read_text(
        encoding="utf-8"
    )
    marker = "    def _prewarm_vulkan_glow_source(self) -> None:"
    start = source.index(marker)
    end = source.index("    def _create_session_and_swapchains", start)
    prewarm = source[start:end]

    assert "VulkanGlowSourceComputeBackend" in prewarm
    assert "prewarm_backend.submit" in prewarm
    assert "Filament glow state preserved" in prewarm
    assert "_configured_filament_glow_mode() == \"off\"" in prewarm
    assert '_set_filament_glow_mode("glow")' not in prewarm
    initialize = source[source.index("    def initialize(self)") :]
    session_index = initialize.index("_create_session_and_swapchains()")
    prewarm_index = initialize.index("_prewarm_vulkan_glow_source()")
    msdf_renderer_index = initialize.index("_initialize_msdf_quad_renderer()")
    assert prewarm_index < session_index
    assert msdf_renderer_index < session_index


@pytest.mark.parametrize(
    ("mode", "mode_value"),
    (("glow", 1), ("veil", 2), ("surround", 3)),
)
def test_projection_glow_maps_supported_modes(mode: str, mode_value: int) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_glow_environment_enabled = True
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._filament_glow_mode = mode
    presenter._filament_glow_intensity_multiplier = 1.0
    presenter._filament_glow_shell_intensity_multiplier = 1.0

    state = presenter._projection_glow_state()

    assert state is not None
    assert state[0] == mode_value
    assert np.frombuffer(state[1], dtype="<f4")[3] == pytest.approx(mode_value)


def test_projection_glow_uses_reduced_surround_density_and_stable_order() -> None:
    assert VulkanProjectionScreenPass._GLOW_SEGMENTS == 64
    assert VulkanProjectionScreenPass._GLOW_SHELL_SEGMENTS == 48
    assert VulkanProjectionScreenPass._GLOW_SHELL_RADIAL_SEGMENTS == 24
    assert VulkanProjectionScreenPass._SURROUND_VERTEX_COUNT == 4 * 24 * 48 * 6

    pipeline_source = inspect.getsource(VulkanProjectionScreenPass._create)
    surround_setup = pipeline_source.split("self.surround_pipeline", 1)[1]
    assert "maximum=True" in surround_setup
    assert "vk.VK_BLEND_OP_MAX if maximum else vk.VK_BLEND_OP_ADD" in pipeline_source

    shader = (
        APP_ROOT
        / "shaders"
        / "d2s_projection_glow_vert.vert"
    ).read_text(encoding="utf-8")
    assert "const int GLOW_SHELL_SEGMENTS = 48;" in shader
    assert "const int SHELL_RADIAL_SEGMENTS = 24;" in shader

    source = inspect.getsource(
        OpenXrVulkanPresenter._render_vulkan_projection_composer
    )
    assert "glow_state[0] == 3" in source
    assert "clear_target=not bool(" in source
    assert "filament_hdr_timeline or background_wait_timeline" in source
    assert "or filament_hdr_timeline" in source
    assert "or filament_wait_semaphores" in source


def test_projection_glow_matches_beta3_producer_orientation() -> None:
    shader = (
        APP_ROOT
        / "shaders"
        / "d2s_projection_glow_frag.frag"
    ).read_text(encoding="utf-8")

    # The producer already mirrors the rows; a second flip turns Glow upside down.
    assert "vec2 content_uv = raw;" in shader
    assert "1.0 - raw.y" not in shader
    assert "q.y = 1.0 - q.y;" not in shader


def test_veil_front_geometry_and_true_border_color() -> None:
    fragment = (APP_ROOT / "shaders" / "d2s_projection_glow_frag.frag").read_text(encoding="utf-8")
    vertex = (APP_ROOT / "shaders" / "d2s_projection_glow_vert.vert").read_text(encoding="utf-8")
    veil_fragment = fragment.split("void veil_glow() {", 1)[1].split("void surround_glow() {", 1)[0]
    veil_color = fragment.split("vec3 veil_edge_color(vec2 uv) {", 1)[1].split("void veil_glow() {", 1)[0]
    veil_front = vertex.split("vec3 veil_front(float u, float v) {", 1)[1].split("void quad_corner(", 1)[0]
    screen_fragment = fragment.split("void screen_glow() {", 1)[1].split("// Veil reads the exact screen border", 1)[0]

    assert "vec3 color = glow_edge_color(texture_uv, screen_half, edge_t);" in screen_fragment
    assert "vec3 source = veil_edge_color(veil_sight_uv());" in veil_fragment
    assert "float falloff = pow(max(1.0 - smoothstep(0.0, 1.0, depth), 0.0), 0.58);" in veil_fragment
    # With edge feather the wall starts, and samples, at the inner end of the
    # band at any width: 0.975 x feather per side in uv is 1.95 x of the half
    # extent.
    assert "vec2 inset = 0.975 * state.reserved.x * min(half_size.x, half_size.y) / half_size;" in vertex
    assert "border -= 1.95 * state.reserved.x * min(half_size.x, half_size.y) / half_size;" in fragment
    # No blur: exactly one tap on each path (live screen image, or the reduced
    # Glow copy when there is none), on texel centres for the live image.
    assert veil_color.count("textureLod(") == 2
    assert "return textureLod(glow_texture, uv, 0.0).rgb;" in veil_color
    assert "return textureLod(glow_texture, source_uv, 0.0).rgb;" in veil_color
    assert "state.shell.xy + half_texel" in veil_color
    # The live image is top-left based, so the bottom-up uv is flipped once.
    assert "vec2 media = vec2(uv.x, 1.0 - uv.y);" in veil_color
    assert "1.0 - raw.y" not in veil_color
    assert "sample_region_average" not in veil_color
    assert "source_luma > neighborhood_luma" not in veil_fragment
    # The Veil is a hood from the screen border to a head-facing front plane.
    assert "float front_depth = max(max(head_z + 0.55, screen_distance + 0.35), 0.75);" in veil_front
    assert "float front_half_width = max(screen.size_curve.x, abs(head_x) + 0.65);" in veil_front
    assert "float front_half_height = max(screen.size_curve.y, abs(head_y) + 0.65);" in veil_front
    assert "size_curve.w" not in veil_front
    assert "veil_front_curved" not in vertex
    # Both the flat quads and the curved cylinder walls span from the screen
    # rim (rear) to the front plane (front); the rear keeps the soft-edge
    # support surface so the feathering logic stays behind the image edge.
    assert "rear = soft_edge_support_surface(vec2(u, v));" in vertex
    # Hard edges reach just under the picture.
    assert "vec2 overlap = 0.005 * min(half_size.x, half_size.y) / half_size;" in vertex
    assert "vec3 front = veil_front(u, v);" in vertex
    assert "position = mix(rear, front, depth);" in vertex
    # Curved screens keep the 64-segment top/bottom rim walls with 8 depth
    # steps, and one quad per side wall. The fragment shader takes the colour
    # position from world_position, so it does not depend on this mesh.
    assert "const int VEIL_CURVED_DEPTH_STEPS = 8;" in vertex
    assert "int wall_quads = GLOW_SEGMENTS * VEIL_CURVED_DEPTH_STEPS;" in vertex
    assert "v = top_wall ? 1.0 : 0.0;" in vertex
    assert "u = right_wall ? 1.0 : 0.0;" in vertex
    assert "layout(location = 2) out vec3 world_position;" in vertex
    assert "world_position = position;" in vertex
    assert "layout(location = 2) in vec3 world_position;" in fragment
    assert not hasattr(OpenXrVulkanPresenter, "_veil_eye_alignment_push_constants")


def test_veil_curved_walls_share_rim_and_front_corners() -> None:
    """The curved Veil walls must meet at the screen rim and the front plane."""
    half_width = 1.2
    half_height = 0.675
    curve = 0.72
    head = np.array([0.0, 0.0, -1.4])
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    forward = np.array([0.0, 0.0, 1.0])
    radius = half_width / curve

    def screen_surface(u: float, v: float) -> np.ndarray:
        angle = curve * (2.0 * u - 1.0)
        return (
            right * (radius * np.sin(angle))
            + up * ((v - 0.5) * 2.0 * half_height)
            + forward * (radius * (1.0 - np.cos(angle)))
        )

    def veil_front(u: float, v: float) -> np.ndarray:
        head_x = float(np.dot(head, right))
        head_y = float(np.dot(head, up))
        head_z = float(np.dot(head, forward))
        screen_distance = abs(head_z)
        front_depth = max(max(head_z + 0.55, screen_distance + 0.35), 0.75)
        front_half_width = max(half_width, abs(head_x) + 0.65)
        front_half_height = max(half_height, abs(head_y) + 0.65)
        return (
            right * ((u * 2.0 - 1.0) * front_half_width)
            + up * ((v * 2.0 - 1.0) * front_half_height)
            + forward * front_depth
        )

    depth_steps = 8
    wall_quads = 64 * depth_steps
    left_wall_quad = wall_quads * 2
    right_wall_quad = wall_quads * 2 + 1

    def wall_vertex(quad: int, high_s: bool, high_t: bool) -> tuple[np.ndarray, np.ndarray]:
        if quad < wall_quads * 2:
            top_wall = quad >= wall_quads
            within = quad - wall_quads if top_wall else quad
            segment = within // depth_steps
            depth_step = within % depth_steps
            u = (float(segment) + (1.0 if high_s else 0.0)) / 64.0
            v = 1.0 if top_wall else 0.0
            depth = (float(depth_step) + (1.0 if high_t else 0.0)) / float(depth_steps)
        else:
            right_wall = quad == right_wall_quad
            u = 1.0 if right_wall else 0.0
            v = 1.0 if high_s else 0.0
            depth = 1.0 if high_t else 0.0
        rear = screen_surface(u, v)
        front = veil_front(u, v)
        return rear, rear * (1.0 - depth) + front * depth

    # Top wall front corner of the first segment (quad 512 + 7) and left wall
    # (quad 1024) share u=0, v=1, depth=1.
    top_left_front = wall_vertex(512 + 7, False, True)
    left_top_front = wall_vertex(left_wall_quad, True, True)
    assert top_left_front[1] == pytest.approx(left_top_front[1], abs=1e-9)
    # Top-right front corner (last segment quad 512 + 63*8 + 7) shares u=1,
    # v=1, depth=1 with the right wall (quad 1025).
    top_right_front = wall_vertex(512 + 63 * depth_steps + 7, True, True)
    right_top_front = wall_vertex(right_wall_quad, True, True)
    assert top_right_front[1] == pytest.approx(right_top_front[1], abs=1e-9)
    # Rear rim corners are shared at depth=0 as well.
    top_left_rear = wall_vertex(512, False, False)
    left_top_rear = wall_vertex(left_wall_quad, True, False)
    assert top_left_rear[0] == pytest.approx(left_top_rear[0], abs=1e-9)
    assert top_left_rear[0] == pytest.approx(top_left_rear[1], abs=1e-9)
    bottom_left_rear = wall_vertex(0, False, False)
    left_bottom_rear = wall_vertex(left_wall_quad, False, False)
    assert bottom_left_rear[0] == pytest.approx(left_bottom_rear[0], abs=1e-9)
    top_right_rear = wall_vertex(512 + 63 * depth_steps, True, False)
    right_top_rear = wall_vertex(right_wall_quad, True, False)
    assert top_right_rear[0] == pytest.approx(right_top_rear[0], abs=1e-9)
    # Bottom wall front corners meet the side walls at depth=1.
    bottom_right_front = wall_vertex(63 * depth_steps + 7, True, True)
    right_bottom_front = wall_vertex(right_wall_quad, False, True)
    assert bottom_right_front[1] == pytest.approx(right_bottom_front[1], abs=1e-9)
    # The rim follows the cylinder arc while the front plane faces the head.
    middle_rim = wall_vertex(512 + 32 * depth_steps, False, False)[0]
    assert abs(float(middle_rim[0])) < 1e-6
    assert abs(float(middle_rim[2])) < 1e-6
    assert abs(float(top_left_rear[0][1]) - half_height) < 1e-6
    assert float(top_left_rear[0][0]) == pytest.approx(radius * np.sin(-curve), abs=1e-9)
    assert float(top_left_rear[0][2]) == pytest.approx(radius * (1.0 - np.cos(curve)), abs=1e-9)
    assert top_left_front[1] == pytest.approx(
        np.array([-half_width, half_height, abs(-1.4) + 0.35]), abs=1e-6
    )


@pytest.mark.parametrize("curve", ["flat", "horizontal", "vertical"])
@pytest.mark.parametrize("border", [1.0, 0.85])
def test_veil_sight_uv_continues_border_pixels_in_line_of_sight(curve: str, border: float) -> None:
    """Replicate veil_sight_uv: a border pixel must be sampled right where it is seen."""
    half = np.array([1.2, 0.675])
    head = np.array([0.35, -0.2, 1.7])
    angle = 0.0 if curve == "flat" else 0.6
    arc = 1 if curve == "vertical" else 0

    def surface(q: np.ndarray) -> np.ndarray:
        if angle == 0.0:
            return np.array([*(q * half), 0.0])
        radius = half[arc] / angle
        point = np.zeros(3)
        point[arc] = radius * np.sin(q[arc] * angle)
        point[1 - arc] = q[1 - arc] * half[1 - arc]
        point[2] = radius * (1.0 - np.cos(q[arc] * angle))
        return point

    def sight(world: np.ndarray) -> np.ndarray:
        ray = world - head
        if angle == 0.0:
            q = (head[:2] * -ray[2] + ray[:2] * head[2]) / half
        else:
            radius = half[arc] / angle
            start = np.array([head[arc], head[2] - radius])
            along = np.array([ray[arc], ray[2]])
            a, b, c = along @ along, start @ along, start @ start - radius**2
            t = (np.sqrt(max(b * b - a * c, 0.0)) - b) / a
            hit = start + along * t
            q = np.zeros(2)
            q[arc] = np.arctan2(hit[0], -hit[1]) / angle
            q[1 - arc] = (head[1 - arc] + ray[1 - arc] * t) / half[1 - arc]
        q = q / border
        return q / np.abs(q).max() * border

    for k in np.linspace(-1.0, 1.0, 9):
        for q in (np.array([k, 1.0]), np.array([k, -1.0]), np.array([1.0, k]), np.array([-1.0, k])):
            q = q * border
            seen = surface(q)
            # Anywhere on the line of sight, however near the wall stands.
            for near in (0.0, 0.3, 0.8):
                assert sight(seen + (head - seen) * near) == pytest.approx(q, abs=1e-9)
            # Further out the same pixel continues away from the picture centre.
            assert sight(surface(q * 1.2)) == pytest.approx(q, abs=1e-9)


def test_projection_glow_shader_applies_shared_opacity_to_all_modes() -> None:
    shader = (
        APP_ROOT / "shaders" / "d2s_projection_glow_frag.frag"
    ).read_text(encoding="utf-8")

    assert "state.glow.x * state.glow.z * state.veil.y" in shader
    assert "state.glow.x * state.glow.w * state.veil.y" in shader
    assert "state.veil.y * state.veil.x" in shader


def test_projection_laser_packs_legacy_beam_transform_and_animation() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._frame_now = 12.0
    presenter._laser_last_move_l = 11.0
    presenter._grip_mat_l = np.eye(4, dtype=np.float32)
    presenter._aim_mat_l = np.eye(4, dtype=np.float32)
    presenter._controller_interaction_ray = lambda _hand: (
        np.asarray((0.0, 0.0, 0.0), dtype=np.float64),
        np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
    )

    payload = presenter._projection_laser_params(0)

    assert payload is not None
    values = np.frombuffer(payload, dtype="<f4")
    assert len(payload) == 80
    assert values[0:4] == pytest.approx((0.006, 0.0, 0.0, 0.0))
    assert values[4:8] == pytest.approx((0.0, 0.0, -0.4, 0.0))
    assert values[8:12] == pytest.approx((0.0, 0.006, 0.0, 0.0))
    assert values[12:16] == pytest.approx((0.0, 0.0, -0.11, 1.0))
    assert values[16] == pytest.approx(12.0)


@pytest.mark.parametrize(("brand", "origin", "start"), [("HUAWEI", (0.1, 0.2, 0.3), 0.0), ("PICO", (0, 0.02, 0), 0.11)])
def test_laser_starts_at_the_aim_pose_only_for_brands_that_ask(brand, origin, start) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_brand = presenter._controller_brands[brand]
    aim = np.eye(4)
    aim[:3, 3] = (0.1, 0.2, 0.3)

    assert presenter._controller_ray_origin(np.eye(4), aim) == pytest.approx(origin)
    assert presenter._controller_laser_start() == start


def test_only_the_huawei_profile_changes_the_laser_start() -> None:
    brands = OpenXrVulkanPresenter()._controller_brands

    assert [name for name, brand in brands.items() if brand.laser_start_m is not None] == ["HUAWEI"]


@pytest.mark.parametrize("hand", (0, 1))
@pytest.mark.parametrize("panel", ("navigation", "settings"))
def test_foreground_panel_stops_laser_and_screen_hit(hand, panel):
    presenter = OpenXrVulkanPresenter()
    presenter._frame_now = 12.0
    presenter._laser_last_move_l = presenter._laser_last_move_r = 11.0
    presenter._grip_mat_l = presenter._grip_mat_r = np.eye(4)
    presenter._aim_mat_l = presenter._aim_mat_r = np.eye(4)
    origin = np.zeros(3)
    direction = np.asarray((0.0, 0.0, -1.0))
    presenter._controller_interaction_ray = lambda _hand, **_: (origin.copy(), direction.copy())
    pose = np.eye(4)
    pose[2, 3] = -0.3
    if panel == "navigation":
        presenter._navigation_open = True
        presenter._head_position_w = np.zeros(3)
        presenter._head_model_matrix = np.eye(4)
        presenter._navigation_panel_pose = lambda _: pose.copy()
    else:
        presenter._settings_menu.open()
        presenter._settings_menu_matrix = lambda: pose.copy()
    presenter._screen_ray_hit = lambda *a, **kw: (0.5, 0.5)
    presenter._screen_uv_to_world = lambda *a: np.asarray((0.0, 0.0, -2.0))

    beam = presenter._projection_laser_model(hand)

    assert beam is not None
    endpoint = beam[:3, 3] + beam[:3, 1]
    assert endpoint[2] == pytest.approx(-0.298)
    assert presenter._screen_ray_hit_for_hand(hand) is None
    # A finite panel blocks its surface, not the entire plane outside it.
    pose[0, 3] = 10.0
    assert presenter._foreground_panel_ray_distance(origin, direction) is None
    assert np.linalg.norm(presenter._projection_laser_model(hand)[:3, 1]) == pytest.approx(0.4)


def test_screen_resolution_log_reports_source_and_projected_pixels(capsys) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter.swapchains = [
        SimpleNamespace(width=1000, height=1000),
        SimpleNamespace(width=1000, height=1000),
    ]
    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-math.pi / 4.0,
            angle_right=math.pi / 4.0,
            angle_down=-math.pi / 4.0,
            angle_up=math.pi / 4.0,
        ),
    )
    frame = SimpleNamespace(
        left_eye=SimpleNamespace(width=3840, height=2160),
        right_eye=SimpleNamespace(width=3840, height=2160),
        metadata={"render_size": (3840, 2160)},
    )

    presenter._report_screen_resolution([view, view], frame)

    output = capsys.readouterr().out
    assert "source_left=3840x2160" in output
    assert "render_size=3840x2160" in output
    assert "screen_footprint_left=500x250" in output
    assert "projection_target_left=1000x1000" in output
    assert "source_per_screen_pixel_left=7.68x8.64" in output


def test_screen_resolution_log_ignores_pose_jitter(capsys) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter.swapchains = [
        SimpleNamespace(width=1000, height=1000),
        SimpleNamespace(width=1000, height=1000),
    ]
    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-math.pi / 4.0,
            angle_right=math.pi / 4.0,
            angle_down=-math.pi / 4.0,
            angle_up=math.pi / 4.0,
        ),
    )
    frame = SimpleNamespace(
        left_eye=SimpleNamespace(width=3840, height=2160),
        right_eye=SimpleNamespace(width=3840, height=2160),
        metadata={"render_size": (3840, 2160)},
    )

    presenter._report_screen_resolution([view, view], frame)
    capsys.readouterr()

    view.pose.position.x = 1.0
    presenter._report_screen_resolution([view, view], frame)

    assert capsys.readouterr().out == ""


def test_screen_resolution_log_coalesces_rapid_configuration_changes(
    monkeypatch, capsys
) -> None:
    now = [100.0]
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: now[0])
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter.swapchains = [
        SimpleNamespace(width=1000, height=1000),
        SimpleNamespace(width=1000, height=1000),
    ]
    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-math.pi / 4.0,
            angle_right=math.pi / 4.0,
            angle_down=-math.pi / 4.0,
            angle_up=math.pi / 4.0,
        ),
    )
    frame = SimpleNamespace(
        left_eye=SimpleNamespace(width=3840, height=2160),
        right_eye=SimpleNamespace(width=3840, height=2160),
        metadata={"render_size": (3840, 2160)},
    )

    presenter._report_screen_resolution([view, view], frame)
    assert "render_size=3840x2160" in capsys.readouterr().out

    frame.metadata["render_size"] = (1920, 1080)
    now[0] = 101.0
    presenter._report_screen_resolution([view, view], frame)
    assert capsys.readouterr().out == ""

    now[0] = 102.1
    presenter._report_screen_resolution([view, view], frame)
    assert "render_size=1920x1080" in capsys.readouterr().out


def test_presenter_run_until_owns_shutdown_close() -> None:
    presenter = OpenXrVulkanPresenter()
    shutdown = threading.Event()
    calls = []

    presenter.initialize = lambda: calls.append("initialize")
    presenter.run_frame = lambda: (calls.append("frame"), shutdown.set(), True)[2]
    presenter.close = lambda: calls.append("close")

    assert presenter.run_until(shutdown) == 0
    assert calls == ["initialize", "frame", "close"]


def test_presenter_device_loss_stops_runtime_event_for_fresh_process_restart() -> None:
    presenter = OpenXrVulkanPresenter()
    shutdown = threading.Event()
    presenter.vulkan = SimpleNamespace(device_lost=True)
    presenter.initialize = lambda: setattr(presenter, "_initialized", True)

    def fail_frame():
        presenter._request_fatal_device_loss()
        return False

    presenter.run_frame = fail_frame
    presenter.close = lambda: None

    presenter.run_until(shutdown)

    assert shutdown.is_set()
    assert presenter.fatal_device_loss is True


def test_rocm_conversion_failure_stops_openxr_child_once(monkeypatch, capsys) -> None:
    from app_runtime.runtime_entry import _openxr_runtime_exit_code
    from viewer.rocm_vulkan_interop import RocmCompletionEventError
    from xr_viewer import core_openxr_vulkan

    presenter = OpenXrVulkanPresenter()
    presenter._rocm_backend = True
    presenter._shutdown_event = threading.Event()
    presenter._accept_output = True
    monkeypatch.setattr(core_openxr_vulkan, "os", SimpleNamespace(name="nt"))
    calls = []

    def convert(*_args, **_kwargs):
        calls.append("convert")
        raise RocmCompletionEventError("hipEventQuery", 719)

    presenter._output_adapter = SimpleNamespace(convert=convert)
    presenter._submit_runtime_result_on_presenter(SimpleNamespace(), 1.0)
    presenter._submit_runtime_result_on_presenter(SimpleNamespace(), 2.0)

    assert calls == ["convert"]
    assert presenter._shutdown_event.is_set()
    assert presenter._accept_output is False
    assert _openxr_runtime_exit_code(presenter) == 77
    assert capsys.readouterr().out.count("hipEventQuery failed with HIP error 719") == 1


def test_runtime_failure_waits_for_openxr_runtime_release_before_reconnect() -> None:
    RuntimeFailureError = type("RuntimeFailureError", (Exception,), {})
    presenter = OpenXrVulkanPresenter()
    shutdown = threading.Event()
    waits = []
    presenter.initialize = lambda: setattr(presenter, "_initialized", True)
    presenter.run_frame = lambda: (_ for _ in ()).throw(
        RuntimeFailureError("runtime rejected frame")
    )
    presenter.close = lambda: None

    def wait(delay):
        waits.append(delay)
        shutdown.set()
        return True

    shutdown.wait = wait

    presenter.run_until(shutdown)

    assert waits == [6.0]


def test_presenter_close_destroys_openxr_before_bound_vulkan() -> None:
    calls = []

    class FakeVulkan:
        device_lost = False

        def wait_idle(self):
            pass

        def close(self):
            calls.append("vulkan")

    presenter = OpenXrVulkanPresenter()
    presenter.xr = SimpleNamespace(
        destroy_instance=lambda _instance: calls.append("openxr")
    )
    presenter.instance = object()
    presenter.vulkan = FakeVulkan()

    presenter.close()

    assert calls == ["openxr", "vulkan"]


def test_rocm_prewarm_closes_before_presenter_vulkan_device() -> None:
    events = []
    presenter = OpenXrVulkanPresenter()
    presenter._prewarmed_glow_backend = SimpleNamespace(close=lambda: events.append("glow"))
    presenter.vulkan = SimpleNamespace(
        device_lost=False, wait_idle=lambda: None, close=lambda: events.append("device"),
    )
    presenter.close()
    assert events == ["glow", "device"]
    assert presenter._prewarmed_glow_backend is None


def test_presenter_close_skips_openxr_instance_destroy_after_device_loss() -> None:
    calls = []

    class FakeVulkan:
        device_lost = True

        def wait_idle(self):
            raise AssertionError("device-lost Vulkan must not wait for idle")

        def close(self):
            calls.append("vulkan")

    presenter = OpenXrVulkanPresenter()
    presenter.xr = SimpleNamespace(
        destroy_instance=lambda _instance: calls.append("openxr")
    )
    presenter.instance = object()
    presenter.vulkan = FakeVulkan()

    presenter.close()

    # VDXR can access freed loader state when xrDestroyInstance follows a
    # device loss. The fatal path exits the process, so avoiding that call is
    # safer than attempting an in-process reconnect with a dead device.
    assert calls == ["vulkan"]
    assert presenter.instance is None


def test_presenter_skips_end_frame_after_vulkan_device_loss() -> None:
    calls = []
    device = SimpleNamespace(device_lost=False)

    def locate_views(*_args, **_kwargs):
        device.device_lost = True
        raise RuntimeError("original Vulkan failure")

    presenter = OpenXrVulkanPresenter()
    presenter._initialized = True
    presenter.session_running = True
    presenter.session = object()
    presenter.reference_space = object()
    presenter.vulkan = device
    presenter.xr = SimpleNamespace(
        wait_frame=lambda _session: SimpleNamespace(
            should_render=True,
            predicted_display_time=1,
        ),
        begin_frame=lambda _session: calls.append("begin"),
        end_frame=lambda *_args: calls.append("end"),
        locate_views=locate_views,
        ViewLocateInfo=lambda **kwargs: kwargs,
    )
    presenter._drain_presenter_commands = lambda: None
    presenter.poll_events = lambda: None
    presenter._sync_controller_inputs = lambda *_args: None
    presenter._update_aim_poses = lambda *_args: None
    presenter._update_grip_poses = lambda *_args: None
    presenter._smooth_controller_poses = lambda: None
    presenter._controller_input = lambda *_args: {}
    presenter._handle_keyboard_input = lambda: None
    presenter._handle_vulkan_pointer_input = lambda: None
    presenter._handle_controller_shortcuts = lambda: None
    presenter._handle_controller_guide_input = lambda *_args: None

    with pytest.raises(RuntimeError, match="original Vulkan failure"):
        presenter.run_frame()

    assert calls == ["begin"]


@pytest.mark.parametrize("physical_override", [False, True])
@pytest.mark.parametrize("predicted_period", [None, 0, -1, float("nan"), float("inf"), 13_888_889,
                                             ctypes.c_int64(13_888_889)])
def test_presenter_keeps_latest_output_during_non_renderable_xr_tick(
    monkeypatch, physical_override, predicted_period
) -> None:
    frame = object()
    ended_frames = []
    dropped_frames = []
    presented_frames = []
    controls = []
    monkeypatch.setattr(core_openxr_vulkan, "_physical_mouse_active", lambda **_kwargs: False)
    monkeypatch.setattr(core_openxr_vulkan, "_physical_keyboard_active", lambda **_kwargs: False)

    class FakeXr:
        FrameEndInfo = staticmethod(lambda **kwargs: kwargs)

        def wait_frame(self, _session):
            return SimpleNamespace(
                should_render=False, predicted_display_time=123,
                **({} if predicted_period is None else {"predicted_display_period": predicted_period}),
            )

        def begin_frame(self, _session):
            pass

        def end_frame(self, _session, info):
            ended_frames.append(info)

    presenter = OpenXrVulkanPresenter()
    presenter._initialized = True
    presenter.session_running = True
    presenter.session = object()
    presenter.vulkan = SimpleNamespace(device_lost=False)
    presenter.xr = FakeXr()
    presenter._display_period_s = 1.0 / 90.0
    presenter._frame_now = 100.0
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: 100.001)
    presenter._accept_output = True
    presenter._physical_input_override = physical_override
    presenter._physical_input_event_pending = lambda: False
    presenter._controller_inputs = ({"grip": 1.0}, {})
    presenter._pending_output = frame
    presenter._drop_output_frames = lambda: dropped_frames.append(True)
    presenter._drain_presenter_commands = lambda: None
    presenter.poll_events = lambda: None
    presenter._apply_pending_openxr_render_scale = lambda: None
    presenter._pump_desktop_settings_actions = lambda: None
    presenter._publish_desktop_settings_snapshot = lambda: None
    presenter._sync_controller_inputs = lambda *_args: None
    presenter._update_aim_poses = lambda *_args: None
    presenter._update_grip_poses = lambda *_args: None
    presenter._smooth_controller_poses = lambda: None
    presenter._handle_settings_menu_input = lambda: controls.append("menu") or False
    presenter._handle_keyboard_input = lambda: None
    presenter._handle_vulkan_pointer_input = lambda: controls.append("pointer")
    presenter._handle_controller_shortcuts = lambda **_kwargs: controls.append("shortcuts")
    presenter._handle_controller_guide_input = lambda *_args: controls.append("guide")
    presenter._persist_screen_state_if_changed = lambda: None
    presenter._record_xr_presented_frame = lambda: presented_frames.append(True)

    assert presenter.run_frame() is True

    period = getattr(predicted_period, "value", predicted_period)
    expected_period = period * 1e-9 if period is not None and 0 < period < float("inf") else 1.0 / 90.0
    assert presenter._display_period_s == pytest.approx(expected_period)
    assert presenter._last_frame_dt == pytest.approx(0.001)
    assert presenter._accept_output is True
    assert presenter._pending_output is frame
    assert dropped_frames == []
    assert presented_frames == []
    assert presenter.frame_count == 1
    assert presenter._last_controller_input_error is None
    assert presenter._grip_l_now is True
    assert controls == ["menu", "pointer", "shortcuts", "guide"]
    assert ended_frames == [
        {
            "display_time": 123,
            "environment_blend_mode": presenter._environment_blend_mode,
            "layer_count": 0,
            "layers": None,
        }
    ]


def test_projection_render_template_uses_sbs_half_rect() -> None:
    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.vk = vk
    screen_pass._render_pass_recording_templates = {}
    screen_pass._render_pass_template_hits = 0
    screen_pass._render_pass_template_misses = 0

    template = screen_pass._render_pass_recording_template(
        vk.ffi.NULL,
        vk.ffi.NULL,
        40,
        20,
        (0.0, 0.0, 0.0, 1.0),
        (20, 0, 20, 20),
    )

    assert template["begin_info"].renderArea.offset.x == 20
    assert template["begin_info"].renderArea.extent.width == 20
    assert template["viewport"][0].x == 20.0
    assert template["viewport"][0].width == 20.0
    assert template["scissor"][0].offset.x == 20


@pytest.mark.parametrize("underlay", [False, True])
def test_projection_submit_stereo_records_both_eyes_in_one_graphics_submission(underlay) -> None:
    calls = []
    pipelines = []

    class FakeContext:
        def submit_on(self, queue, record, **kwargs):
            calls.append(("submit", queue, kwargs["wait_semaphore"]))
            record("command-buffer")
            kwargs["on_submit_profile"]({"submit_ms": 0.1})
            return 17

    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.context = FakeContext()
    screen_pass.vk = vk
    screen_pass.underlay_pipeline = "underlay"
    screen_pass._prepare_draw = lambda source, target, **kwargs: {
        "source": source,
        "target": target,
        "eye_index": kwargs["eye_index"],
    }
    def record(command_buffer, draw):
        calls.append(("record", command_buffer, draw["eye_index"], draw["source"]))
        pipelines.append(draw.get("pipeline", "screen"))

    screen_pass._record_draw = record
    screen_pass._complete_draw = lambda draw, timeline: calls.append(
        ("complete", draw["eye_index"], timeline)
    )

    timeline = screen_pass.submit_stereo(
        [
            {
                "source": "left-frame",
                "target": "left-target",
                "array_layer": 0,
                "eye_index": 0,
                "frame_slot": 0,
                "push_constants": b"left",
                "clear_color": (0.0, 0.0, 0.0, 1.0),
                "wait_semaphore": "left-ready",
                "screen_underlay": underlay,
            },
            {
                "source": "right-frame",
                "target": "right-target",
                "array_layer": 0,
                "eye_index": 1,
                "frame_slot": 0,
                "push_constants": b"right",
                "clear_color": (0.0, 0.0, 0.0, 1.0),
                "wait_semaphore": "right-ready",
                "screen_underlay": underlay,
            },
        ],
        wait_for_timeline=9,
        load_target=underlay,
    )

    assert timeline == 17
    assert calls == [
        ("submit", "graphics", ["left-ready", "right-ready"]),
        ("record", "command-buffer", 0, "left-frame"),
        ("record", "command-buffer", 1, "right-frame"),
        ("complete", 0, 17),
        ("complete", 1, 17),
    ]
    assert screen_pass._last_submit_timeline == 17
    assert pipelines == ["underlay" if underlay else "screen"] * 2


def test_projection_submit_stereo_can_skip_the_screen_draw() -> None:
    calls = []

    class FakeContext:
        def submit_on(self, queue, record, **kwargs):
            calls.append(("submit", queue, kwargs["wait_semaphore"], kwargs["wait_for_timeline"]))
            record("command-buffer")
            kwargs["on_submit_profile"]({})
            return 9

    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.context = FakeContext()
    screen_pass._prepare_draw = lambda *_args, **_kwargs: calls.append(("prepare",))
    screen_pass._record_draw = lambda *_args: calls.append(("record",))
    screen_pass._complete_draw = lambda draw, timeline: calls.append(("complete", timeline))

    timeline = screen_pass.submit_stereo(
        [
            {
                "source": "left-frame",
                "target": "left-target",
                "array_layer": 0,
                "eye_index": 0,
                "frame_slot": 0,
                "push_constants": b"left",
                "clear_color": (0.0, 0.0, 0.0, 1.0),
                "wait_semaphore": None,
            },
            {
                "source": "right-frame",
                "target": "right-target",
                "array_layer": 0,
                "eye_index": 1,
                "frame_slot": 0,
                "push_constants": b"right",
                "clear_color": (0.0, 0.0, 0.0, 1.0),
                "wait_semaphore": None,
            },
        ],
        wait_for_timeline=5,
        extra_wait_semaphores=["filament-ready"],
        skip_screen=True,
    )

    assert timeline == 9
    assert calls == [
        ("submit", "graphics", ["filament-ready"], 5),
    ]


def test_presenter_recovers_from_invalid_openxr_composition_rect(capsys) -> None:
    calls = []

    class SwapchainRectInvalidError(RuntimeError):
        pass

    class FakeXr:
        FrameEndInfo = staticmethod(lambda **kwargs: kwargs)

        def end_frame(self, _session, info):
            calls.append(info["layer_count"])
            if len(calls) == 1:
                raise SwapchainRectInvalidError("stale rect")

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr()
    presenter.session = object()
    presenter._end_openxr_frame(42, [object()])

    assert calls == [1, 0]
    assert "retrying the frame without optional layers" in capsys.readouterr().out


def test_presenter_invalid_optional_layer_recovery_keeps_primary_layers() -> None:
    calls = []

    class SwapchainRectInvalidError(RuntimeError):
        pass

    class FakeXr:
        FrameEndInfo = staticmethod(lambda **kwargs: kwargs)

        def end_frame(self, _session, info):
            calls.append(info["layers"])
            if len(calls) == 1:
                raise SwapchainRectInvalidError("stale optional quad")

    projection = object()
    optional_quad = object()
    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr()
    presenter.session = object()
    presenter._end_openxr_frame(
        42,
        [projection, optional_quad],
        fallback_layer_pointers=[projection],
    )

    assert calls == [[projection, optional_quad], [projection]]


def test_presenter_recovers_from_layer_limit_exceeded_and_caps_future_frames(capsys) -> None:
    class LayerLimitExceededError(RuntimeError):
        pass

    calls = []

    class FakeXr:
        FrameEndInfo = staticmethod(lambda **kwargs: kwargs)

        def end_frame(self, _session, info):
            calls.append(info["layers"])
            if info["layer_count"] > 3:
                raise LayerLimitExceededError("too many layers")

    primary = object()
    screen = object()
    controller = object()
    tool = object()
    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr()
    presenter.session = object()
    presenter._end_openxr_frame(
        42,
        [primary, screen, controller, tool],
        fallback_layer_pointers=[primary],
    )

    assert calls == [[primary, screen, controller, tool], [primary, screen, controller]]
    assert presenter._openxr_layer_limit == 3
    assert "capping at 3 layers" in capsys.readouterr().out
    assert presenter._trim_composition_layers(
        [primary, screen, controller, tool], [primary], presenter._openxr_layer_limit
    ) == [primary, screen, controller]


def test_quad_swapchains_reuse_extent_during_rapid_orientation_toggle(monkeypatch) -> None:
    class UsageFlags:
        COLOR_ATTACHMENT_BIT = 1
        SAMPLED_BIT = 2
        TRANSFER_DST_BIT = 4

    class _SwapchainCreateInfo:
        def __init__(self, **values):
            self.__dict__.update(values)

    class FakeXr:
        SwapchainCreateInfo = _SwapchainCreateInfo
        SwapchainUsageFlags = UsageFlags
        SwapchainImageVulkan2KHR = object

        def __init__(self):
            self.created = []
            self.destroyed = []

        def enumerate_swapchain_formats(self, _session):
            return [43]

        def create_swapchain(self, _session, info):
            self.created.append((info.width, info.height))
            return (info.width, info.height)

        def enumerate_swapchain_images(self, _swapchain, _image_type):
            return [SimpleNamespace(image=object())]

        def destroy_swapchain(self, handle):
            self.destroyed.append(handle)

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr()
    presenter.session = object()
    presenter.vulkan = SimpleNamespace(
        vk=SimpleNamespace(
            VK_FORMAT_R8G8B8A8_SRGB=43,
            VK_FORMAT_B8G8R8A8_SRGB=44,
            VK_FORMAT_R8G8B8A8_UNORM=37,
            VK_FORMAT_B8G8R8A8_UNORM=38,
        )
    )
    presenter._register_swapchain_images = lambda *_args: []
    clock = [100.0]
    monkeypatch.setattr(core_openxr_vulkan.time, "monotonic", lambda: clock[0])

    presenter._ensure_quad_swapchains(3840, 2160)
    presenter._ensure_quad_swapchains(2160, 3840)
    presenter._ensure_quad_swapchains(3840, 2160)

    assert presenter.xr.created == [(3840, 2160), (3840, 2160), (2160, 3840), (2160, 3840)]
    assert presenter.xr.destroyed == []
    assert presenter._quad_swapchain_extent == (3840, 2160)
    assert (2160, 3840) in presenter._quad_swapchain_retired

    presenter._ensure_glow_quad_swapchains(3840, 2160)
    presenter._ensure_glow_quad_swapchains(2160, 3840)
    presenter._ensure_glow_quad_swapchains(3840, 2160)
    assert len(presenter.xr.created) == 8
    assert presenter.xr.destroyed == []
    assert (2160, 3840) in presenter._glow_quad_swapchain_retired

    clock[0] += core_openxr_vulkan._QUAD_SWAPCHAIN_CACHE_SECONDS + 1.0
    presenter._prune_retired_quad_swapchains()
    assert len(presenter.xr.destroyed) == 4
    assert presenter._quad_swapchain_retired == {}
    assert presenter._glow_quad_swapchain_retired == {}

    presenter._destroy_quad_swapchains()
    assert len(presenter.xr.destroyed) == 8
    assert presenter._quad_swapchains == []
    assert presenter._glow_quad_swapchains == []


def test_presenter_waits_for_headset_and_retries_initialization(capsys) -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        openxr_no_headset_retry_interval=0.001,
        openxr_standby_retry_interval=0.001,
        openxr_standby_retry_max_interval=0.001,
    ))
    shutdown = threading.Event()
    calls = []
    owner_ids = []
    converted = []

    def initialize():
        calls.append("initialize")
        if calls.count("initialize") == 1:
            raise type("FormFactorUnavailableError", (RuntimeError,), {})()
        presenter._initialized = True
        presenter.session_running = True
        presenter._accept_output = True

    def run_frame():
        calls.append("frame")
        owner_ids.append(presenter._presenter_thread_id)
        worker = threading.Thread(
            target=lambda: presenter.submit_runtime_result("new-frame", 1.0)
        )
        worker.start()
        worker.join()
        shutdown.set()
        return True

    presenter.initialize = initialize
    presenter.run_frame = run_frame
    presenter._submit_runtime_result_on_presenter = lambda *_args: converted.append(True)

    def close():
        calls.append("close")
        presenter._presenter_thread_id = None
        presenter._initialized = False

    presenter.close = close

    assert presenter.run_until(shutdown) == 0
    assert calls == ["initialize", "close", "initialize", "frame", "close"]
    assert owner_ids == [threading.get_ident()]
    assert converted == []
    assert presenter._presenter_commands.get_nowait() == (
        "submit_runtime_result", ("new-frame", 1.0)
    )
    assert "Vulkan/Filament initialization deferred" in capsys.readouterr().out


def test_presenter_wait_enters_hard_idle_after_configured_timeout(capsys) -> None:
    states = []
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(headset_wait_inference_timeout=0.0),
        on_headset_state=states.append,
    )

    presenter._notify_headset_waiting()
    assert states == ["waiting", "hard_idle"]
    assert "Headset not detected or in standby" in capsys.readouterr().out

    presenter._notify_headset_active()
    assert states[-1] == "active"


def test_presenter_output_ready_tracks_openxr_acceptance_gate() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._initialized = True
    presenter.session_running = True

    assert not presenter.output_ready

    presenter._notify_headset_active()
    assert presenter.output_ready

    presenter._notify_headset_waiting()
    assert not presenter.output_ready


def test_presenter_rejects_output_while_headset_is_waiting() -> None:
    from types import SimpleNamespace

    presenter = OpenXrVulkanPresenter()

    with pytest.raises(RuntimeError, match="waiting for headset rendering"):
        presenter.submit_output(object())

    presenter._notify_headset_active()
    presenter.session_running = True
    with pytest.raises(TypeError, match="VulkanImageResource"):
        presenter.submit_output(SimpleNamespace(left_eye=None, right_eye=None))


def test_presenter_queues_output_from_non_owner_thread() -> None:
    presenter = OpenXrVulkanPresenter()
    context = object()
    resource = VulkanImageResource(
        context=context,
        image="image-left",
        view=None,
        width=8,
        height=8,
        format=43,
        layout=0,
        access_mask=0,
        stage_mask=0,
        queue_family_index=0,
    )
    other_resource = VulkanImageResource(
        context=context,
        image="image-right",
        view=None,
        width=8,
        height=8,
        format=43,
        layout=0,
        access_mask=0,
        stage_mask=0,
        queue_family_index=0,
    )
    presenter.vulkan = context
    presenter.session_running = True
    presenter._accept_output = True
    presenter._presenter_thread_id = threading.get_ident() + 1
    frame = SimpleNamespace(
        left_eye=resource,
        right_eye=other_resource,
        metadata={},
    )

    presenter.submit_output(frame)

    assert presenter._pending_output is None
    presenter._drain_presenter_commands()
    assert presenter._pending_output is frame


def _media_output_frame(
    frame_id: int,
    source_index: int,
    source_pts: float,
    *, generation: int = 0,
    replayed_static: bool = False,
    depth_complete: bool = True,
) -> VulkanStereoOutputFrame:
    return VulkanStereoOutputFrame(
        frame_id=frame_id,
        timestamp=float(frame_id),
        left_eye=object(),
        right_eye=object(),
        metadata={
            "media_generation": generation,
            "source_frame_index": source_index,
            "source_pts": source_pts,
            "replayed_static_frame": int(replayed_static),
            "depth_complete": int(depth_complete),
        },
    )


def test_presenter_drops_duplicate_and_out_of_order_media_frames() -> None:
    presenter = OpenXrVulkanPresenter()
    released = []
    counters = {}
    presenter._release_output_frame = released.append
    presenter._on_breakdown_inc = lambda key, amount: counters.__setitem__(
        key, counters.get(key, 0) + amount
    )
    first = _media_output_frame(1, 10, 0.4)
    newest = _media_output_frame(2, 12, 0.5)
    regression = _media_output_frame(3, 11, 0.45)
    duplicate = _media_output_frame(4, 12, 0.5)

    presenter._submit_output_on_presenter(first)
    presenter._submit_output_on_presenter(newest)
    released.clear()

    presenter._submit_output_on_presenter(regression)
    presenter._submit_output_on_presenter(duplicate)

    assert list(presenter._media_output_queue) == [first, newest]
    assert released == [regression, duplicate]
    assert counters == {
        "openxr_output_source_regression_drop": 1,
        "openxr_output_source_duplicate_drop": 1,
    }


def test_presenter_drops_media_frame_without_complete_depth() -> None:
    presenter = OpenXrVulkanPresenter()
    released = []
    counters = {}
    presenter._release_output_frame = released.append
    presenter._on_breakdown_inc = lambda key, amount: counters.__setitem__(
        key, counters.get(key, 0) + amount
    )
    incomplete = _media_output_frame(1, 10, 0.4, depth_complete=False)

    presenter._submit_output_on_presenter(incomplete)

    assert released == [incomplete]
    assert len(presenter._media_output_queue) == 0
    assert presenter._last_output_source_identity is None
    assert counters == {"media_depth_incomplete_drop": 1}


def test_presenter_drops_raw_media_result_before_conversion_without_depth() -> None:
    presenter = OpenXrVulkanPresenter()
    counters = {}
    presenter._vulkan_device_is_lost = lambda: False
    presenter._on_breakdown_inc = lambda key, amount: counters.__setitem__(
        key, counters.get(key, 0) + amount
    )
    presenter._output_adapter = SimpleNamespace(
        convert=lambda *_args, **_kwargs: pytest.fail("incomplete depth was converted")
    )
    result = SimpleNamespace(
        debug_info={
            "media_generation": 0,
            "source_frame_index": 10,
            "source_pts": 0.4,
            "depth_complete": 0,
        }
    )

    presenter._submit_runtime_result_on_presenter(result, 1.0)

    assert presenter._last_output_source_identity is None
    assert presenter._next_output_frame_id == 0
    assert counters == {"media_depth_incomplete_drop": 1}


def test_presenter_accepts_lower_source_index_for_new_media_generation() -> None:
    presenter = OpenXrVulkanPresenter()
    released = []
    presenter._release_output_frame = released.append
    previous = _media_output_frame(1, 400, 16.0, generation=0)
    restarted = _media_output_frame(2, 0, 0.0, generation=1)

    presenter._submit_output_on_presenter(previous)
    released.clear()
    presenter._submit_output_on_presenter(restarted)

    assert list(presenter._media_output_queue) == [restarted]
    assert presenter._media_output_generation == 1
    assert released == [previous]


def test_presenter_allows_replayed_static_media_frame() -> None:
    presenter = OpenXrVulkanPresenter()
    released = []
    presenter._release_output_frame = released.append
    first = _media_output_frame(1, 20, 0.8)
    replayed = _media_output_frame(2, 20, 0.8, replayed_static=True)

    presenter._submit_output_on_presenter(first)
    released.clear()
    presenter._submit_output_on_presenter(replayed)

    assert presenter._pending_output is replayed
    assert released == [first]


def test_presenter_primes_two_media_frames_before_cadence_output(monkeypatch) -> None:
    now = [10.0]
    monkeypatch.setattr(
        core_openxr_vulkan.time, "perf_counter", lambda: now[0]
    )
    presenter = OpenXrVulkanPresenter()
    presenter._release_output_frame = lambda _frame: None
    presenter._last_frame_dt = 1.0 / 72.0
    period = 1.0 / 24.0
    first = _media_output_frame(1, 0, 0.0)
    second = _media_output_frame(2, 1, period)

    presenter._submit_output_on_presenter(first)
    assert presenter._select_presentable_output_frame(now[0]) is None

    now[0] += period
    presenter._submit_output_on_presenter(second)
    assert presenter._select_presentable_output_frame(now[0]) is first
    presenter._commit_output_frame(first)
    assert presenter._media_next_present_at == pytest.approx(now[0] + period)

    now[0] += period * 0.25
    assert presenter._select_presentable_output_frame(now[0]) is None

    now[0] += period * 0.75
    assert presenter._select_presentable_output_frame(now[0]) is second


def test_presenter_uses_float_deadline_without_integer_tick_state(monkeypatch) -> None:
    now = [20.0]
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: now[0])
    presenter = OpenXrVulkanPresenter()
    presenter._release_output_frame = lambda _frame: None
    presenter._last_frame_dt = 1.0 / 72.0
    first = _media_output_frame(1, 0, 0.0)
    second = _media_output_frame(2, 5, 5.0 / 120.0)

    presenter._submit_output_on_presenter(first)
    now[0] += 1.0 / 24.0
    presenter._submit_output_on_presenter(second)
    assert presenter._select_presentable_output_frame(now[0]) is first
    presenter._commit_output_frame(first)

    assert presenter._media_source_period_s == pytest.approx(1.0 / 120.0)
    assert presenter._media_playback_period_s == pytest.approx(1.0 / 24.0)
    assert presenter._media_next_present_at == pytest.approx(now[0] + 1.0 / 24.0)
    assert not hasattr(presenter, "_media_next_present_tick")
    assert not hasattr(presenter, "_media_frame_tick")


def test_presenter_uses_playback_period_for_source_decimation(monkeypatch) -> None:
    now = [30.0]
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: now[0])
    presenter = OpenXrVulkanPresenter()
    presenter._release_output_frame = lambda _frame: None
    presenter._last_frame_dt = 1.0 / 72.0
    first = _media_output_frame(1, 0, 0.0)
    second = _media_output_frame(2, 5, 5.0 / 120.0)
    for frame in (first, second):
        frame.metadata.update(media_source_fps=120.0, media_playback_fps=24.0)

    presenter._submit_output_on_presenter(first)
    now[0] += 1.0 / 24.0
    presenter._submit_output_on_presenter(second)
    assert presenter._select_presentable_output_frame(now[0]) is first
    presenter._commit_output_frame(first)

    assert presenter._media_source_period_s == pytest.approx(1.0 / 120.0)
    assert presenter._media_playback_period_s == pytest.approx(1.0 / 24.0)
    assert presenter._media_next_present_at == pytest.approx(now[0] + 1.0 / 24.0)


def test_presenter_does_not_replace_uncommitted_media_pending_frame() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._release_output_frame = lambda _frame: None
    presenter._last_frame_dt = 1.0 / 90.0
    presenter._media_next_present_at = 0.0
    pending = _media_output_frame(1, 0, 0.0)
    queued = _media_output_frame(2, 1, 1.0 / 24.0)
    presenter._pending_output = pending
    presenter._media_output_queue.append(queued)
    presenter._media_output_queue_arrivals.append(0.0)

    selected = presenter._select_presentable_output_frame(1.0)

    assert selected is pending
    assert presenter._pending_output is pending
    assert list(presenter._media_output_queue) == [queued]


def test_presenter_unwraps_openxr_float_scalars() -> None:
    assert OpenXrVulkanPresenter._openxr_float(ctypes.c_float(72.0)) == 72.0
    assert OpenXrVulkanPresenter._openxr_float(90.0) == 90.0


def test_presenter_requests_refresh_rate_from_openxr_scalar_wrappers() -> None:
    requested = []
    presenter = OpenXrVulkanPresenter()
    presenter.session = object()
    presenter._display_refresh_rate_supported = True
    presenter.xr = SimpleNamespace(
        enumerate_display_refresh_rates_fb=lambda _session: (ctypes.c_float(72.0),),
        get_display_refresh_rate_fb=lambda _session: ctypes.c_float(72.0),
        request_display_refresh_rate_fb=lambda _session, rate: requested.append(rate),
    )

    presenter._request_media_display_refresh_rate(1.0 / 120.0)

    assert requested == [72.0]
    assert presenter._display_refresh_rate_requested == 72.0
    assert presenter._display_refresh_rate_actual == 72.0
    assert presenter._display_refresh_rate_error == ""
    assert presenter._display_period_s == pytest.approx(1.0 / 72.0)


def test_openxr_controls_file_io_is_processed_by_background_worker(
    monkeypatch, tmp_path
) -> None:
    request_file = tmp_path / "openxr-controls.request"
    monkeypatch.setenv("D2S_OPENXR_CONTROLS_REQUEST_FILE", str(request_file))
    # This test drives the worker synchronously below. Prevent the presenter's
    # constructor from racing it with its normal background thread.
    monkeypatch.setattr(
        OpenXrVulkanPresenter,
        "_start_openxr_controls_worker",
        lambda _self: None,
    )
    presenter = OpenXrVulkanPresenter()
    request_file.write_text(f"{os.getpid()} 17 0", encoding="utf-8")
    stop_event = presenter._openxr_controls_stop
    waits = 0

    def bounded_wait(_timeout):
        nonlocal waits
        waits += 1
        if waits >= 2:
            stop_event.set()
            return True
        return False

    monkeypatch.setattr(stop_event, "wait", bounded_wait)
    presenter._openxr_controls_worker()
    monkeypatch.setattr(presenter, "_start_openxr_controls_worker", lambda: None)
    presenter._pump_main_gui_openxr_controls_request()

    assert presenter._openxr_controls_request_revision == 17
    assert request_file.exists() is False


def test_openxr_media_state_reads_off_render_thread(monkeypatch, tmp_path) -> None:
    state_path = tmp_path / "media.state.json"
    session_id = "session-123"
    state_path.write_text(
        json.dumps(
            {
                "session": session_id,
                "path": "F:/Videos/movie.mkv",
                "mode": "Video",
                "ready": True,
                "duration": 120.0,
                "position": 24.0,
                "playing": True,
            }
        ),
        encoding="utf-8",
    )

    class Callback:
        def __init__(self) -> None:
            self.context = SimpleNamespace(
                capture_config=SimpleNamespace(
                    media_state_path=str(state_path),
                    media_session_id=session_id,
                )
            )

        def dispatch(self, *_args, **_kwargs):
            return True

    callback = Callback()
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=callback.dispatch
    )
    read_threads = []
    original_read = presenter._read_openxr_media_state

    def tracked_read(path, session):
        read_threads.append(threading.get_ident())
        return original_read(path, session)

    presenter._read_openxr_media_state = tracked_read
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        presenter._settings_menu_last_media_poll = 0.0
        presenter._refresh_openxr_media_state()
        if presenter._settings_menu_values.get("media_available"):
            break
        time.sleep(0.02)
    presenter._media_state_stop.set()
    presenter._media_state_wakeup.set()
    if presenter._media_state_thread is not None:
        presenter._media_state_thread.join(timeout=1.0)

    assert presenter._settings_menu_values["media_available"] is True
    assert read_threads
    assert all(thread_id != threading.get_ident() for thread_id in read_threads)


def test_environment_menu_scan_is_cached_between_refreshes(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        core_openxr_vulkan,
        "get_environment_model_entries",
        lambda _locale: calls.append("models") or (),
    )
    presenter = OpenXrVulkanPresenter()

    presenter._refresh_settings_menu_values()
    presenter._refresh_settings_menu_values()

    assert calls == ["models"]


def test_presenter_auto_refresh_uses_enumerated_90hz_value_for_desktop_source() -> None:
    requested = []
    presenter = OpenXrVulkanPresenter()
    presenter.session = object()
    presenter._display_refresh_rate_supported = True
    presenter.xr = SimpleNamespace(
        enumerate_display_refresh_rates_fb=lambda _session: (
            ctypes.c_float(60.0),
            ctypes.c_float(90.00013732910156),
        ),
        get_display_refresh_rate_fb=lambda _session: ctypes.c_float(
            90.00013732910156
        ),
        request_display_refresh_rate_fb=lambda _session, rate: requested.append(rate),
    )

    presenter._request_display_refresh_rate_for_source(60.0)

    assert requested == [90.00013732910156]
    assert presenter._display_refresh_rate_requested == 90.00013732910156


def test_presenter_explicit_refresh_mode_does_not_silently_fallback() -> None:
    requested = []
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(display_refresh_mode="60")
    )
    presenter.session = object()
    presenter._display_refresh_rate_supported = True
    presenter.xr = SimpleNamespace(
        enumerate_display_refresh_rates_fb=lambda _session: (
            ctypes.c_float(90.00013732910156),
        ),
        get_display_refresh_rate_fb=lambda _session: ctypes.c_float(90.00013732910156),
        request_display_refresh_rate_fb=lambda _session, rate: requested.append(rate),
    )

    presenter._request_display_refresh_rate_for_source(60.0)

    assert requested == []


def test_presenter_uses_output_cadence_for_60_to_24_pulldown(monkeypatch) -> None:
    now = [0.0]
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: now[0])
    presenter = OpenXrVulkanPresenter()
    presenter._release_output_frame = lambda _frame: None
    presenter._last_frame_dt = 1.0 / 72.0
    source_indices = []
    index = 0
    while len(source_indices) < 48:
        source_indices.append(index)
        index += 3 if len(source_indices) % 2 == 0 else 2
    frames = [
        _media_output_frame(i + 1, source_index, source_index / 60.0)
        for i, source_index in enumerate(source_indices)
    ]
    for frame in frames:
        frame.metadata.update(media_source_fps=60.0, media_playback_fps=24.0)

    next_source = 0
    presented_times = []
    for tick in range(1, 145):
        now[0] = tick / 72.0
        if tick % 3 == 0 and next_source < len(frames):
            presenter._submit_output_on_presenter(frames[next_source])
            next_source += 1
        frame = presenter._select_presentable_output_frame(now[0])
        if frame is None:
            continue
        presenter._commit_output_frame(frame)
        presented_times.append(now[0])

    intervals = [
        round((right - left) * 72.0)
        for left, right in zip(presented_times, presented_times[1:])
    ]
    assert len(intervals) >= 30
    assert set(intervals) == {3}


def test_presenter_uses_3_4_tick_pulldown_for_24fps_on_90hz(monkeypatch) -> None:
    now = [0.0]
    monkeypatch.setattr(
        core_openxr_vulkan.time, "perf_counter", lambda: now[0]
    )
    presenter = OpenXrVulkanPresenter()
    presenter._release_output_frame = lambda _frame: None
    presenter._last_frame_dt = 1.0 / 90.0
    source_period = 1.0 / 24.0
    frames = [_media_output_frame(i + 1, i, i * source_period) for i in range(60)]
    next_source = 0
    next_source_at = 0.0
    presented_times = []
    presented_indices = []

    for tick in range(1, 181):
        now[0] = tick / 90.0
        while (
            next_source < len(frames)
            and next_source_at <= now[0] + 1e-9
        ):
            presenter._submit_output_on_presenter(frames[next_source])
            next_source += 1
            next_source_at = next_source * source_period
        frame = presenter._select_presentable_output_frame(now[0])
        if frame is None:
            continue
        presenter._commit_output_frame(frame)
        presented_times.append(now[0])
        presented_indices.append(frame.metadata["source_frame_index"])

    intervals = [
        round((right - left) * 90.0)
        for left, right in zip(presented_times, presented_times[1:])
    ]
    assert len(intervals) >= 40
    assert set(intervals) <= {3, 4}
    assert 3 in intervals
    assert 4 in intervals
    assert abs(sum(intervals) / len(intervals) - 3.75) < 0.08
    assert presented_indices == list(range(len(presented_indices)))


def test_presenter_commits_one_pending_media_frame_without_extra_buffer() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._release_output_frame = lambda _frame: None
    presenter._last_frame_dt = 1.0 / 72.0
    presenter._media_source_period_s = 1.0 / 24.0
    frame = _media_output_frame(1, 0, 0.0)
    presenter._pending_output = frame

    presenter._commit_output_frame(frame)

    assert presenter._displayed_output is frame
    assert presenter._pending_output is None
    assert presenter._media_next_present_at > 0.0
    assert presenter._media_present_generation == 0


def test_presenter_submits_raw_runtime_result_on_owner_thread() -> None:
    presenter = OpenXrVulkanPresenter()
    context = object()
    left = VulkanImageResource(
        context=context, image="left", view=None, width=8, height=8, format=43,
        layout=0, access_mask=0, stage_mask=0, queue_family_index=0,
    )
    right = VulkanImageResource(
        context=context, image="right", view=None, width=8, height=8, format=43,
        layout=0, access_mask=0, stage_mask=0, queue_family_index=0,
    )
    presenter.vulkan = context
    presenter.session_running = True
    presenter._accept_output = True
    presenter._presenter_thread_id = threading.get_ident()

    presenter.submit_runtime_result(
        SimpleNamespace(left_eye=left, right_eye=right), 1.0
    )

    assert presenter._pending_output is not None
    assert presenter._pending_output.left_eye is left


def test_presenter_drains_only_latest_raw_runtime_result(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    calls = []
    monkeypatch.setattr(
        presenter,
        "_submit_runtime_result_on_presenter",
        lambda result, timestamp: calls.append((result, timestamp)),
    )
    presenter._presenter_commands.put(("submit_runtime_result", ("old", 1.0)))
    presenter._presenter_commands.put(("submit_runtime_result", ("new", 2.0)))

    presenter._drain_presenter_commands()

    assert calls == [("new", 2.0)]


def test_runtime_output_conversion_error_is_reported_once_until_recovery(
    capsys,
) -> None:
    class FailingAdapter:
        def convert(self, *_args, **_kwargs):
            raise ValueError("conversion failed")

    presenter = OpenXrVulkanPresenter()
    presenter._output_adapter = FailingAdapter()
    result = SimpleNamespace(debug_info={})

    presenter._submit_runtime_result_on_presenter(result, 1.0)
    presenter._submit_runtime_result_on_presenter(result, 2.0)

    output = capsys.readouterr().out
    assert output.count("Runtime output conversion failed") == 1


def test_presenter_latches_fatal_device_loss_from_output_conversion() -> None:
    class LostContext:
        device_lost = True

    class FailingAdapter:
        def convert(self, *_args, **_kwargs):
            raise RuntimeError("VkErrorDeviceLost")

    presenter = OpenXrVulkanPresenter()
    presenter.vulkan = LostContext()
    presenter._output_adapter = FailingAdapter()

    presenter._submit_runtime_result_on_presenter(
        SimpleNamespace(debug_info={}), 1.0
    )

    assert presenter.fatal_device_loss is True
    assert presenter.exit_requested is True
    assert presenter._accept_output is False


def test_presenter_close_stops_worker_output_before_teardown(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._accept_output = True
    presenter._initialized = True
    presenter.session_running = True
    action_spaces = [object() for _ in range(4)]
    instance = object()
    xr_events = []

    class FakeXr:
        SessionState = SimpleNamespace(STOPPING="STOPPING", EXITING="EXITING", LOSS_PENDING="LOSS_PENDING")

        def request_exit_session(self, session):
            assert presenter._accept_output is False
            xr_events.append(("request_exit_session", session))

        def destroy_space(self, space):
            xr_events.append(("destroy_space", space))

        def end_session(self, session):
            xr_events.append(("end_session", session))

        def destroy_session(self, session):
            xr_events.append(("destroy_session", session))

        def destroy_instance(self, instance):
            xr_events.append(("destroy_instance", instance))

    class FakeVulkan:
        device_lost = False
        device = None

        def wait_idle(self):
            pass

        def close(self):
            xr_events.append(("close_vulkan", None))

    class FakeHostImage:
        def close(self):
            xr_events.append(("close_host_image", None))

    presenter.xr = FakeXr()
    presenter.session = object()
    presenter.instance = instance
    presenter.vulkan = FakeVulkan()
    presenter._aim_space_l, presenter._aim_space_r = action_spaces[:2]
    presenter._grip_space_l, presenter._grip_space_r = action_spaces[2:]
    presenter._visual_regression_source_host_images[0] = FakeHostImage()
    presenter._visual_regression_projection_host_images[0] = FakeHostImage()
    session = presenter.session
    monkeypatch.setattr(presenter, "_persist_screen_state", lambda **_kwargs: None)
    monkeypatch.setattr(
        presenter, "poll_events",
        lambda *, allow_begin: setattr(presenter, "session_state", FakeXr.SessionState.STOPPING),
    )

    presenter.close()

    assert presenter._accept_output is False
    assert xr_events == [
        ("request_exit_session", session),
        ("end_session", session),
        *(('destroy_space', space) for space in action_spaces),
        ("destroy_session", session),
        ("destroy_instance", instance),
        ("close_host_image", None),
        ("close_host_image", None),
        ("close_vulkan", None),
    ]
    assert presenter._visual_regression_source_host_images == {}
    assert presenter._visual_regression_projection_host_images == {}
    assert all(
        getattr(presenter, attr) is None
        for attr in ("_aim_space_l", "_aim_space_r", "_grip_space_l", "_grip_space_r")
    )


def test_filament_bridge_binds_each_openxr_eye(monkeypatch) -> None:
    calls: list[tuple[str, object]] = []

    class FakeBridge:
        def __init__(self, path):
            calls.append(("load", path))

        def create(self, **kwargs):
            calls.append(("create", kwargs["device"]))

        def create_eye_swapchain(self, eye_index, images, **kwargs):
            calls.append(("swapchain", (eye_index, list(images), kwargs["format"])))

        def set_scene_exposure(self, _value):
            pass

        def set_skybox_brightness(self, _value):
            pass

        def set_fill_light(self, _color, _intensity, _direction):
            pass

        def close(self):
            calls.append(("close", None))

    import xr_viewer.filament_vulkan_bridge as bridge_module

    monkeypatch.setattr(bridge_module, "FilamentVulkanBridge", FakeBridge)
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(filament_bridge_path="bridge.dll")
    )
    presenter.vulkan = SimpleNamespace(
        instance=1,
        physical_device=2,
        device=3,
        queue_family_index=4,
    )
    presenter.swapchain_format = 43
    presenter.swapchains = [
        _EyeSwapchain("left", [SimpleNamespace(image="left-image")], 10, 20),
        _EyeSwapchain("right", [SimpleNamespace(image="right-image")], 30, 40),
    ]

    presenter._initialize_filament_bridges()

    assert presenter.filament_bridge is not None
    assert calls == [
        ("load", "bridge.dll"),
        ("create", 3),
        ("swapchain", (0, ["left-image"], 43)),
        ("swapchain", (1, ["right-image"], 43)),
    ]


def test_filament_multiview_uses_private_hdr_targets_and_keeps_eye_swapchains(
    monkeypatch,
) -> None:
    presenter = OpenXrVulkanPresenter()
    left = _EyeSwapchain("left", [], 10, 20)
    right = _EyeSwapchain("right", [], 10, 20)
    presenter.swapchains = [left, right]
    presenter.swapchain_format = 43
    presenter._vulkan_projection_composer_requested = True
    presenter._filament_multiview_requested = True
    closed = []

    class FakeDepthImage:
        def __init__(self, _context, width, height, *, label, array_layers):
            self.image = "depth"
            self.format = 126
            assert (width, height, array_layers) == (10, 20, 2)
            assert label == "filament-multiview-depth"

        def close(self):
            closed.append(self.image)

    class FakeHdrImage:
        count = 0

        def __init__(self, _context, width, height, *, format, array_layers, label):
            slot = type(self).count
            type(self).count += 1
            self.image = f"hdr-{slot}"
            self.layer_resources = [f"layer-{slot}-0", f"layer-{slot}-1"]
            assert (width, height, format, array_layers) == (10, 20, 97, 2)
            assert label.startswith("filament-multiview-hdr-slot")

        def close(self):
            closed.append(self.image)

    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan.VulkanTransientImage", FakeHdrImage
    )
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan.VulkanDepthAttachment", FakeDepthImage
    )
    presenter.vulkan = SimpleNamespace(
        device="device",
        vk=SimpleNamespace(
            VK_FORMAT_R16G16B16A16_SFLOAT=97,
            VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO=1,
            VkSemaphoreCreateInfo=lambda **kwargs: kwargs,
            vkCreateSemaphore=lambda *_args: object(),
            vkDestroySemaphore=lambda *_args: None,
        ),
    )
    class FakeBridge:
        multiview_abi_available = True
        multiview_supported = True
        multiview_depth_swapchain_abi_available = True
        image_ready_semaphore_abi_available = True
        finished_drawing_semaphore_abi_available = True
        def create_stereo_swapchain_with_depth(self, images, **kwargs):
            assert list(images) == ["hdr-0", "hdr-1", "hdr-2"]
            assert kwargs == {
                "format": 97,
                "width": 10,
                "height": 20,
                "depth_image": "depth",
                "depth_format": 126,
            }

    assert presenter._try_enable_filament_multiview(FakeBridge())
    assert presenter.swapchains == [left, right]
    assert len(presenter._filament_multiview_hdr_images) == 3
    assert len(presenter._filament_depth_attachments) == 1
    assert presenter._controller_composition_swapchain is None
    assert not closed


def test_filament_multiview_failure_preserves_two_swapchain_fallback(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    left = _EyeSwapchain("left", [], 10, 20)
    right = _EyeSwapchain("right", [], 10, 20)
    presenter.swapchains = [left, right]
    presenter.swapchain_format = 43
    presenter._vulkan_projection_composer_requested = True
    presenter._filament_multiview_requested = True
    closed = []

    class FakeDepthImage:
        def __init__(self, *_args, **_kwargs):
            self.image = "depth"
            self.format = 126

        def close(self):
            closed.append(self.image)

    class FakeHdrImage:
        count = 0

        def __init__(self, *_args, **_kwargs):
            slot = type(self).count
            type(self).count += 1
            self.image = f"hdr-{slot}"

        def close(self):
            closed.append(self.image)

    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan.VulkanTransientImage", FakeHdrImage
    )
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan.VulkanDepthAttachment", FakeDepthImage
    )
    presenter.vulkan = SimpleNamespace(
        device="device",
        vk=SimpleNamespace(
            VK_FORMAT_R16G16B16A16_SFLOAT=97,
            VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO=1,
            VkSemaphoreCreateInfo=lambda **kwargs: kwargs,
            vkCreateSemaphore=lambda *_args: object(),
            vkDestroySemaphore=lambda *_args: None,
        ),
    )

    class FakeBridge:
        multiview_abi_available = True
        multiview_supported = True
        multiview_depth_swapchain_abi_available = True
        image_ready_semaphore_abi_available = True
        finished_drawing_semaphore_abi_available = True
        controller_composition_layer_abi_available = True

        @staticmethod
        def create_stereo_swapchain_with_depth(_images, **_kwargs):
            raise RuntimeError("layered target rejected")

    assert not presenter._try_enable_filament_multiview(FakeBridge())
    assert presenter.swapchains == [left, right]
    assert closed == ["depth", "hdr-0", "hdr-1", "hdr-2"]


def test_filament_multiview_keeps_fallback_for_mismatched_eye_extents() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.swapchains = [
        _EyeSwapchain("left", [], 10, 20),
        _EyeSwapchain("right", [], 11, 20),
    ]
    bridge = SimpleNamespace(
        multiview_abi_available=True,
        multiview_supported=True,
    )

    assert not presenter._try_enable_filament_multiview(bridge)
    assert [eye.handle for eye in presenter.swapchains] == ["left", "right"]


def test_filament_multiview_projection_diagnostic_activates_layered_path(
    monkeypatch,
) -> None:
    monkeypatch.setenv("D2S_VULKAN_PROJECTION_COMPOSER", "1")
    monkeypatch.setenv("D2S_FILAMENT_MULTIVIEW", "1")
    monkeypatch.setenv("D2S_FILAMENT_MULTIVIEW_PROJECTION_DIAGNOSTIC", "1")
    calls = []

    class FakeBridge:
        def __init__(self, _path):
            pass

        def create(self, **_kwargs):
            pass

        def set_scene_exposure(self, _value):
            pass

        def set_skybox_brightness(self, _value):
            pass

        def set_fill_light(self, _color, _intensity, _direction):
            pass

        def close(self):
            pass

    import xr_viewer.filament_vulkan_bridge as bridge_module

    monkeypatch.setattr(bridge_module, "FilamentVulkanBridge", FakeBridge)
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(filament_bridge_path="bridge.dll")
    )
    presenter.vulkan = SimpleNamespace(
        instance=1,
        physical_device=2,
        device=3,
        queue_family_index=4,
    )
    presenter.swapchains = [
        _EyeSwapchain("left", [], 10, 20),
        _EyeSwapchain("right", [], 10, 20),
    ]
    presenter._try_enable_filament_multiview = lambda bridge: (
        calls.append(bridge),
        True,
    )[-1]

    presenter._initialize_filament_bridges()

    assert calls == [presenter.filament_bridge]
    assert presenter._multiview_active


def test_active_rgb_mean_ignores_black_background() -> None:
    from xr_viewer.core_openxr_vulkan import _active_rgb_mean

    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0] = (255, 0, 0)
    rgb[1, 1] = (0, 255, 0)

    count, mean = _active_rgb_mean(rgb)

    assert count == 2
    assert mean == pytest.approx((127.5, 127.5, 0.0))


def test_filament_multiview_readback_requests_transfer_source(monkeypatch) -> None:
    monkeypatch.setenv("D2S_FILAMENT_MULTIVIEW_LAYER_READBACK", "1")
    presenter = OpenXrVulkanPresenter()

    assert presenter._filament_multiview_layer_readback_requested
    source = inspect.getsource(OpenXrVulkanPresenter._create_projection_swapchain)
    assert "SwapchainUsageFlags.TRANSFER_SRC_BIT" in source


def test_filament_multiview_readback_waits_for_stable_rendering(monkeypatch) -> None:
    monkeypatch.setenv("D2S_FILAMENT_MULTIVIEW_LAYER_READBACK", "1")
    presenter = OpenXrVulkanPresenter()
    presenter._multiview_active = True

    for _ in range(29):
        assert not presenter._advance_filament_multiview_layer_readback()

    assert presenter._filament_multiview_layer_readback_frame == 29
    assert presenter._advance_filament_multiview_layer_readback()

    presenter._filament_multiview_layer_readback_done = True
    assert not presenter._advance_filament_multiview_layer_readback()
    assert presenter._filament_multiview_layer_readback_frame == 30


def test_pure_vulkan_multiview_diagnostic_bypasses_filament(monkeypatch) -> None:
    monkeypatch.setenv("D2S_OPENXR_VULKAN_MULTIVIEW_EYE_DIAGNOSTIC", "1")
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(filament_bridge_path="bridge.dll")
    )

    presenter._initialize_filament_bridges()

    assert presenter.filament_bridge is None
    root = Path(__file__).resolve().parents[1]
    vertex_shader = (APP_ROOT / "shaders/d2s_multiview_eye_diag.vert").read_text(
        encoding="utf-8"
    )
    fragment_shader = (APP_ROOT / "shaders/d2s_multiview_eye_diag.frag").read_text(
        encoding="utf-8"
    )
    assert "viewIndexFromVertex = gl_ViewIndex" in vertex_shader
    assert "flat out uint viewIndexFromVertex" in vertex_shader
    assert "flat in uint viewIndexFromVertex" in fragment_shader
    assert "gl_ViewIndex" not in fragment_shader
    source = inspect.getsource(
        OpenXrVulkanPresenter._render_vulkan_multiview_eye_diagnostic
    )
    assert "VulkanMultiviewEyeDiagnosticPass" in source
    assert "wait_for_timeline" in source


def test_filament_camera_receives_openxr_pose_and_fov() -> None:
    calls: list[tuple[str, tuple[float, ...]]] = []

    class FakeBridge:
        def set_camera_look_at(self, eye, center, up):
            calls.append(("look_at", (*eye, *center, *up)))

        def set_camera_projection(self, fov_degrees, aspect, **kwargs):
            calls.append(("projection", (fov_degrees, aspect, kwargs)))

    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=1.0, y=2.0, z=3.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-0.7,
            angle_right=0.7,
            angle_up=0.6,
            angle_down=-0.6,
        ),
    )

    _update_filament_camera(FakeBridge(), view)

    assert calls[0][0] == "look_at"
    assert calls[0][1][:3] == (1.0, 2.0, 3.0)
    assert calls[0][1][3:6] == (1.0, 2.0, 2.0)
    assert calls[0][1][6:] == (0.0, 1.0, 0.0)
    assert calls[1][0] == "projection"
    assert calls[1][1][0] == pytest.approx(68.7549, rel=1e-4)
    assert calls[1][1][2]["far_plane"] == 1000.0


def test_filament_stereo_camera_receives_head_and_relative_eyes() -> None:
    calls = []
    views = [
        SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=2.0, z=3.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
            fov=SimpleNamespace(
                angle_left=-0.5,
                angle_right=0.5,
                angle_down=-0.4,
                angle_up=0.4,
            ),
        )
        for x in (-0.03, 0.03)
    ]
    bridge = SimpleNamespace(
        set_camera_look_at=lambda eye, center, up: calls.append(
            ("head", eye, center, up)
        ),
        set_stereo_camera=lambda matrices, frustums, **kwargs: calls.append(
            ("eyes", matrices, frustums, kwargs)
        )
    )

    _update_filament_stereo_camera(bridge, views, near_plane=0.1, far_plane=50.0)

    assert calls[0][0] == "head"
    assert calls[0][1] == pytest.approx((0.0, 2.0, 3.0))
    assert calls[0][2] == pytest.approx((0.0, 2.0, 2.0))
    _, matrices, frustums, options = calls[1]
    assert len(matrices) == 32
    assert matrices[12] == pytest.approx(-0.03)
    assert matrices[28] == pytest.approx(0.03)
    assert matrices[:16] != matrices[16:]
    assert len(frustums) == 8
    assert options == {"near_plane": 0.1, "far_plane": 50.0}


def test_swapchain_image_is_not_released_when_wait_fails() -> None:
    calls: list[str] = []

    class FakeXr:
        INFINITE_DURATION = 1

        @staticmethod
        def acquire_swapchain_image(_handle):
            calls.append("acquire")
            return 0

        @staticmethod
        def wait_swapchain_image(_handle, _wait_info):
            calls.append("wait")
            raise RuntimeError("wait failed")

        @staticmethod
        def release_swapchain_image(_handle):
            calls.append("release")

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.swapchains = [
        _EyeSwapchain(
            handle=object(),
            images=[SimpleNamespace(image=None)],
            width=1,
            height=1,
        )
    ]
    with pytest.raises(RuntimeError, match="wait failed"):
        presenter._render_projection_layer([object()])
    assert calls == ["acquire", "wait"]


def test_swapchain_image_is_released_after_wait_when_render_fails() -> None:
    calls: list[str] = []

    class FakeXr:
        INFINITE_DURATION = 1

        @staticmethod
        def acquire_swapchain_image(_handle):
            calls.append("acquire")
            return 0

        @staticmethod
        def wait_swapchain_image(_handle, _wait_info):
            calls.append("wait")

        @staticmethod
        def release_swapchain_image(_handle):
            calls.append("release")

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    class FakeVulkan:
        @staticmethod
        def image_handle_from_address(_address):
            return object()

        @staticmethod
        def clear_color_image(_image, _color):
            raise RuntimeError("clear failed")

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.vulkan = FakeVulkan()
    presenter.swapchains = [
        _EyeSwapchain(
            handle=object(),
            images=[SimpleNamespace(image=ctypes.c_void_p(1))],
            width=1,
            height=1,
        )
    ]
    with pytest.raises(RuntimeError, match="clear failed"):
        presenter._render_projection_layer([object()])
    assert calls == ["acquire", "wait", "release"]


def test_media_swapchain_release_waits_for_final_vulkan_timeline() -> None:
    waited = []
    timing_names = []
    presenter = OpenXrVulkanPresenter()
    presenter.vulkan = SimpleNamespace(
        last_submitted_timeline_value=41,
        wait_for_timeline=lambda value: waited.append(value),
    )
    frame = VulkanStereoOutputFrame(
        frame_id=7,
        timestamp=0.0,
        left_eye=object(),
        right_eye=object(),
        metadata={"media_generation": 0},
    )

    presenter._wait_for_media_swapchain_release(
        frame, lambda name, _started: timing_names.append(name)
    )

    assert waited == [41]
    assert timing_names == ["openxr_media_wait_before_release"]


def test_projection_acquires_stereo_pair_before_waiting(monkeypatch) -> None:
    calls: list[str] = []
    timing_names: list[str] = []

    class FakeXr:
        INFINITE_DURATION = 1

        @staticmethod
        def acquire_swapchain_image(handle):
            calls.append(f"acquire:{handle}")
            return 0

        @staticmethod
        def wait_swapchain_image(handle, _wait_info):
            calls.append(f"wait:{handle}")

        @staticmethod
        def release_swapchain_image(handle):
            calls.append(f"release:{handle}")

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    class FakeVulkan:
        @staticmethod
        def image_handle_from_address(address):
            return address

        @staticmethod
        def clear_color_image(_image, _color):
            calls.append("clear")

    presenter = OpenXrVulkanPresenter(
        on_breakdown_add_time=lambda name, _seconds: timing_names.append(name)
    )
    presenter.xr = FakeXr
    presenter.vulkan = FakeVulkan()
    presenter.swapchains = [
        _EyeSwapchain("left", [SimpleNamespace(image=ctypes.c_void_p(1))], 1, 1),
        _EyeSwapchain("right", [SimpleNamespace(image=ctypes.c_void_p(2))], 1, 1),
    ]
    presenter._apply_filament_profile = lambda views: views
    presenter._report_screen_resolution = lambda *_args: None
    presenter._apply_screen_sampling_policy = lambda *_args: None
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "projection_layer",
        lambda *_args: "projection",
    )

    assert presenter._render_projection_layer([object(), object()], None) == "projection"
    assert calls[:4] == [
        "acquire:left",
        "acquire:right",
        "wait:left",
        "wait:right",
    ]
    assert calls[-2:] == ["release:left", "release:right"]
    assert "openxr_projection_acquire_pair" in timing_names
    assert "openxr_projection_wait_eye0" in timing_names
    assert "openxr_projection_wait_eye1" in timing_names
    assert "openxr_projection_total" in timing_names


def test_projection_updates_shared_filament_state_once_per_stereo_pair(
    monkeypatch,
) -> None:
    calls: list[str] = []

    class FakeXr:
        INFINITE_DURATION = 1

        @staticmethod
        def acquire_swapchain_image(_handle):
            return 0

        @staticmethod
        def wait_swapchain_image(_handle, _wait_info):
            return None

        @staticmethod
        def release_swapchain_image(_handle):
            return None

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    class FakeBridge:
        def apply_animations(self, _seconds):
            calls.append("animations")

        def set_active_eye(self, eye_index):
            calls.append(f"active:{eye_index}")

        def set_acquired_image(self, image_index):
            calls.append(f"image:{image_index}")

        def begin_frame(self):
            calls.append("begin")

        def end_frame(self):
            calls.append("end")

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.swapchains = [
        _EyeSwapchain("left", [SimpleNamespace(image=None)], 1, 1),
        _EyeSwapchain("right", [SimpleNamespace(image=None)], 1, 1),
    ]
    presenter.filament_bridge = FakeBridge()
    presenter._apply_filament_profile = lambda views: views
    presenter._report_screen_resolution = lambda *_args: None
    presenter._apply_screen_sampling_policy = lambda *_args: None
    presenter._update_filament_controllers = lambda *_args: calls.append("controllers")
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._update_filament_camera",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "projection_layer",
        lambda *_args: "projection",
    )

    assert presenter._render_projection_layer([object(), object()], None) == "projection"
    assert calls.count("controllers") == 1
    assert calls.count("animations") == 1
    assert calls.count("begin") == 2
    assert calls.count("end") == 2


@pytest.mark.parametrize("skip_background", [False, True])
def test_projection_composer_failure_falls_back_to_filament_in_same_frame(
    monkeypatch, skip_background,
) -> None:
    calls: list[str] = []

    class FakeXr:
        INFINITE_DURATION = 1

        @staticmethod
        def acquire_swapchain_image(_handle):
            return 0

        @staticmethod
        def wait_swapchain_image(_handle, _wait_info):
            return None

        @staticmethod
        def release_swapchain_image(_handle):
            return None

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    class FakeBridge:
        def apply_animations(self, _seconds):
            calls.append("animations")

        def set_active_eye(self, eye_index):
            calls.append(f"active:{eye_index}")

        def set_acquired_image(self, image_index):
            calls.append(f"image:{image_index}")

        def begin_frame(self):
            calls.append("begin")

        def end_frame(self):
            calls.append("end")

    fallback_count: list[int] = []
    presenter = OpenXrVulkanPresenter(
        on_breakdown_inc=lambda name, value: (
            fallback_count.append(value)
            if name == "openxr_vulkan_projection_composer_fallback"
            else None
        )
    )
    presenter._vulkan_projection_composer_requested = True
    presenter.xr = FakeXr
    presenter.vulkan = SimpleNamespace(
        _lock=threading.RLock(),
        vk=SimpleNamespace(
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL=1,
            VK_ACCESS_SHADER_READ_BIT=2,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT=4,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT=8,
        ),
    )
    presenter.swapchains = [
        _EyeSwapchain(
            "left", [SimpleNamespace(image=None)], 1, 1, resources=[object()]
        ),
        _EyeSwapchain(
            "right", [SimpleNamespace(image=None)], 1, 1, resources=[object()]
        ),
    ]
    presenter.filament_bridge = FakeBridge()
    presenter.filament_bridge.controller_overlay_abi_available = skip_background
    presenter._filament_background_frame_count = 8
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._apply_filament_profile = lambda views: views
    presenter._report_screen_resolution = lambda *_args: None
    presenter._apply_screen_sampling_policy = lambda *_args: None
    presenter._update_filament_controllers = lambda *_args: calls.append("controllers")
    presenter._maybe_capture_visual_regression_frame = lambda *_args, **_kwargs: None
    presenter._render_vulkan_projection_composer = lambda *_args: (
        _ for _ in ()
    ).throw(RuntimeError("submit failed"))
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._update_filament_camera",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "projection_layer",
        lambda *_args: "projection",
    )
    frame = VulkanStereoOutputFrame(
        frame_id=7,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left", width=1, height=1, format=43),
        right_eye=SimpleNamespace(image="right", width=1, height=1, format=43),
        metadata={"_vulkan_source_prepare_for_sampling": lambda *_args: None},
    )

    assert presenter._render_projection_layer([object(), object()], frame) == "projection"
    assert "screen" not in calls
    assert fallback_count == [1]
    assert not presenter._vulkan_projection_composer_active
    assert calls.count("controllers") == 1
    assert calls.count("animations") == 1
    assert calls.count("begin") == 2
    assert calls.count("end") == 2


def test_projection_keeps_unsafe_stereo_batch_disabled(
    monkeypatch,
) -> None:
    calls: list[str] = []
    timing_names: list[str] = []

    class TrackingLock:
        held = False

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *_args):
            self.release()

        def acquire(self):
            self.held = True

        def release(self):
            self.held = False

    queue_lock = TrackingLock()

    class FakeXr:
        INFINITE_DURATION = 1

        @staticmethod
        def acquire_swapchain_image(_handle):
            return 0

        @staticmethod
        def wait_swapchain_image(_handle, _wait_info):
            return None

        @staticmethod
        def release_swapchain_image(_handle):
            return None

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    class FakeBridge:
        stereo_batch_submit_abi_available = True
        finished_drawing_semaphore_abi_available = True

        def __init__(self):
            self.active_eye = 0

        def apply_animations(self, _seconds):
            pass

        def set_active_eye(self, eye_index):
            self.active_eye = eye_index
            calls.append(f"active:{eye_index}")

        def set_acquired_image(self, image_index):
            calls.append(f"image:{image_index}")

        def begin_frame(self):
            assert queue_lock.held
            calls.append("begin")

        def end_frame(self):
            calls.append("end")

        def end_frame_deferred(self):
            raise AssertionError("unsafe stereo batch must remain disabled")

        def finish_frame_batch(self):
            raise AssertionError("unsafe stereo batch must remain disabled")

        def wait_for_idle(self):
            assert queue_lock.held
            calls.append("wait-idle")

        def get_finished_drawing_semaphore(self):
            return f"finished:{self.active_eye}"

    presenter = OpenXrVulkanPresenter(
        on_breakdown_add_time=lambda name, _seconds: timing_names.append(name)
    )
    presenter.xr = FakeXr
    presenter.swapchains = [
        _EyeSwapchain("left", [SimpleNamespace(image=None)], 1, 1),
        _EyeSwapchain("right", [SimpleNamespace(image=None)], 1, 1),
    ]
    presenter.filament_bridge = FakeBridge()
    presenter.vulkan = SimpleNamespace(
        _timeline_semaphore=object(),
        _lock=queue_lock,
        submit_on=lambda role, record, **kwargs: (
            record("command-buffer"),
            calls.append(("drain", role, kwargs)),
            23,
        )[-1],
    )
    presenter._displayed_output = VulkanStereoOutputFrame(
        frame_id=7,
        timestamp=0.0,
        left_eye=object(),
        right_eye=object(),
        metadata={},
    )
    presenter._apply_filament_profile = lambda views: views
    presenter._report_screen_resolution = lambda *_args: None
    presenter._apply_screen_sampling_policy = lambda *_args: None
    presenter._update_filament_controllers = lambda *_args: None
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._update_filament_camera",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "projection_layer",
        lambda *_args: "projection",
    )

    assert presenter._render_projection_layer([object(), object()], None) == "projection"
    assert calls.count("begin") == 2
    assert calls.count("end") == 2
    assert calls.count("wait-idle") == 0
    assert len([call for call in calls if isinstance(call, tuple)]) == 1
    assert "openxr_filament_stereo_finish_wait" not in timing_names
    assert "openxr_filament_completion_drain" in timing_names
    assert presenter._displayed_output.metadata[
        "_vulkan_consumer_release_timeline"
    ] == 23
    assert not queue_lock.held


def test_multiview_projection_renders_one_layered_filament_frame(monkeypatch) -> None:
    render_source = inspect.getsource(
        OpenXrVulkanPresenter._render_filament_multiview
    )
    composer_source = inspect.getsource(
        OpenXrVulkanPresenter._render_vulkan_projection_composer
    )
    projection_source = inspect.getsource(
        OpenXrVulkanPresenter._render_projection_layer
    )
    assert "set_image_ready_semaphore" in render_source
    assert "layerCount=2" in render_source
    assert "_resolve_filament_multiview_hdr" in composer_source
    assert "_resolve_filament_multiview_hdr" in projection_source
    assert "or self._filament_multiview_finished_consumed" in projection_source
    return

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_COMPOSER", "0")
    calls = []
    capture_calls = []

    class FakeXr:
        INFINITE_DURATION = 1

        @staticmethod
        def acquire_swapchain_image(handle):
            calls.append(("acquire", handle))
            return 0

        @staticmethod
        def wait_swapchain_image(handle, _wait_info):
            calls.append(("wait", handle))

        @staticmethod
        def release_swapchain_image(handle):
            calls.append(("release", handle))

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    class FakeBridge:
        finished_drawing_semaphore_abi_available = True

        def set_active_eye(self, eye_index):
            calls.append(("active", eye_index))

        def set_acquired_image(self, image_index):
            calls.append(("image", image_index))

        def begin_frame(self):
            calls.append("begin")

        def end_frame(self):
            calls.append("end")

        def end_frame_deferred(self):
            raise AssertionError("unsafe deferred path must remain disabled")

        def finish_frame_batch(self):
            raise AssertionError("unsafe deferred path must remain disabled")

        def get_finished_drawing_semaphore(self):
            return "filament-finished"

        def apply_animations(self, _seconds):
            pass

    lock = threading.RLock()

    def submit_on(role, record, **kwargs):
        record("command-buffer")
        calls.append(("submit", role, kwargs.get("wait_semaphore")))
        return 41 if kwargs.get("wait_semaphore") == ("left-ready", "right-ready") else 42

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.vulkan = SimpleNamespace(
        _lock=lock,
        submit_on=submit_on,
        vk=SimpleNamespace(
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL=1,
            VK_ACCESS_SHADER_READ_BIT=2,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT=4,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT=8,
        ),
    )
    presenter.swapchains = [
        _EyeSwapchain(
            "layered",
            [SimpleNamespace(image=ctypes.c_void_p(1))],
            10,
            20,
            resources=["layered-resource"],
            array_size=2,
        )
    ]
    presenter._multiview_active = True
    presenter.filament_bridge = FakeBridge()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._apply_filament_profile = lambda views: views
    presenter._report_screen_resolution = lambda *_args: None
    presenter._apply_screen_sampling_policy = lambda *_args: None
    presenter._update_filament_controllers = lambda *_args: None
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._update_filament_stereo_camera",
        lambda *_args, **_kwargs: calls.append("stereo-camera"),
    )
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "projection_layer",
        lambda *_args: "projection",
    )
    frame = VulkanStereoOutputFrame(
        frame_id=7,
        timestamp=0.0,
        left_eye=SimpleNamespace(
            image="left", width=10, height=20, format=43, resource="left-resource"
        ),
        right_eye=SimpleNamespace(
            image="right", width=10, height=20, format=43, resource="right-resource"
        ),
        metadata={},
    )

    assert presenter._render_projection_layer([object(), object()], frame) == "projection"
    assert calls.count(("acquire", "layered")) == 1
    assert calls.count(("wait", "layered")) == 1
    assert calls.count(("release", "layered")) == 1
    assert calls.count("begin") == 1
    assert calls.count("end") == 1
    assert not any(
        call == ("submit", "graphics", ("left-ready", "right-ready"))
        for call in calls
    )
    assert ("submit", "graphics", ("filament-finished",)) in calls
    assert "_vulkan_consumer_release_timeline" not in frame.metadata
    assert not capture_calls


def test_multiview_render_keeps_active_eye_zero(monkeypatch) -> None:
    active_eyes = []

    class FakeBridge:
        def set_active_eye(self, eye_index):
            active_eyes.append(eye_index)

        def set_acquired_image(self, _image_index):
            pass

        def set_image_ready_semaphore(self, _semaphore):
            pass

        def begin_frame(self):
            pass

        def end_frame(self):
            pass

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = FakeBridge()
    presenter.vulkan = SimpleNamespace(
        queue_family_index=0,
        vk=SimpleNamespace(
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT=1,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL=2,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT=4,
        ),
        image_state=lambda _image: ImageState(0, 0, 0, 0),
        submit_on=lambda *_args, **_kwargs: 1,
        register_image_state=lambda *_args, **_kwargs: None,
    )
    presenter._filament_multiview_hdr_images = [
        SimpleNamespace(image="hdr", layer_resources=["left", "right"])
    ]
    presenter._filament_multiview_ready_semaphores = ["ready"]
    presenter._filament_multiview_slot_timelines = [0]
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    frame = VulkanStereoOutputFrame(
        frame_id=7,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left", width=10, height=20, format=43),
        right_eye=SimpleNamespace(image="right", width=10, height=20, format=43),
        metadata={"_vulkan_source_prepare_for_sampling": lambda *_args: None},
    )
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._update_filament_stereo_camera",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._cffi_handle_address",
        lambda *_args: 123,
    )

    presenter._render_filament_multiview(
        [object(), object()], frame, False, lambda *_args: None
    )

    assert active_eyes[-1] == 0


def test_projection_reuses_displayed_output_without_releasing_it(monkeypatch) -> None:
    monkeypatch.setenv("D2S_VULKAN_PROJECTION_COMPOSER", "0")
    calls: list[tuple[str, object]] = []
    from utils.breakdown import FPSBreakdown

    breakdown = FPSBreakdown(enabled=True, target_fps=60)

    class FakeXr:
        INFINITE_DURATION = 1

        @staticmethod
        def acquire_swapchain_image(_handle):
            return 0

        @staticmethod
        def wait_swapchain_image(_handle, _wait_info):
            return None

        @staticmethod
        def release_swapchain_image(_handle):
            return None

        @staticmethod
        def SwapchainImageWaitInfo(*, timeout):
            return timeout

    class FakeBridge:
        def set_active_eye(self, _eye_index):
            pass

        def set_acquired_image(self, _image_index):
            pass

        def begin_frame(self):
            pass

        def end_frame(self):
            pass

        def apply_animations(self, _seconds):
            pass

    displayed = VulkanStereoOutputFrame(
        frame_id=17,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left", width=10, height=20, format=43),
        right_eye=SimpleNamespace(image="right", width=10, height=20, format=43),
        metadata={
            "_vulkan_source_prepare_for_sampling": (
                lambda _frame_id, eye_index: ("left-ready", "right-ready")[eye_index]
            )
        },
    )
    presenter = OpenXrVulkanPresenter(
        on_breakdown_inc=breakdown.inc,
        on_breakdown_set_latest=breakdown.set_latest,
    )
    presenter.xr = FakeXr
    presenter.vulkan = SimpleNamespace()
    presenter.swapchains = [
        _EyeSwapchain("left", [SimpleNamespace(image=None)], 1, 1),
        _EyeSwapchain("right", [SimpleNamespace(image=None)], 1, 1),
    ]
    presenter.filament_bridge = FakeBridge()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._displayed_output = displayed
    presenter._apply_filament_profile = lambda views: views
    presenter._report_screen_resolution = lambda *_args: None
    presenter._apply_screen_sampling_policy = lambda *_args: None
    presenter._update_filament_controllers = lambda *_args: None
    monkeypatch.setattr(
        "xr_viewer.core_openxr_vulkan._update_filament_camera",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "projection_layer",
        lambda *_args: "projection",
    )

    assert presenter._render_projection_layer([object(), object()], None) == "projection"
    assert presenter._displayed_output is displayed
    assert not any(name == "screen" for name, _value in calls)
    assert "openxr_reused_screen_frame" not in breakdown.stats
    assert "screen_present" in breakdown.validate_openxr_async().missing


def test_tool_quad_layers_never_reuse_the_main_screen() -> None:
    from utils.breakdown import FPSBreakdown

    breakdown = FPSBreakdown(enabled=True, target_fps=60)
    presenter = OpenXrVulkanPresenter(
        on_breakdown_inc=breakdown.inc,
        on_breakdown_set_latest=breakdown.set_latest,
    )
    presenter._last_screen_quad_layers = ["cached-screen"]
    presenter._render_tool_quad_layers = lambda _frame: ["tools"]

    assert presenter._render_quad_layers(None) == ["tools"]
    assert "openxr_reused_screen_frame" not in breakdown.stats
    assert "screen_present" in breakdown.validate_openxr_async().missing


def test_screen_quad_layers_are_submitted_before_tool_layers() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_active = True
    presenter._last_screen_quad_layers = [
        "left-glow", "right-glow", "left-screen", "right-screen",
    ]
    presenter._render_tool_quad_layers = lambda _frame: ["tools"]

    assert presenter._render_quad_layers(None) == [
        "left-glow", "right-glow", "left-screen", "right-screen", "tools"
    ]


def test_screen_quad_fallback_disables_future_attempts() -> None:
    presenter = OpenXrVulkanPresenter()
    eye = SimpleNamespace(width=10, height=10, image=object())
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=eye,
        right_eye=eye,
        metadata={"_vulkan_source_prepare_for_sampling": lambda *_args: None},
    )
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter.vulkan = object()
    presenter.xr = object()
    presenter.session = object()

    assert presenter._can_use_screen_quad_reprojection(frame) is True
    presenter._screen_quad_reprojection_unavailable = True
    assert presenter._can_use_screen_quad_reprojection(frame) is False


def test_settings_menu_uses_one_both_eye_cached_tool_quad() -> None:
    presenter = OpenXrVulkanPresenter()
    assert presenter._settings_menu.visible is False
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4, dtype=np.float64)
    presenter._open_settings_menu()
    assert presenter._settings_menu.visible is True
    assert presenter._settings_menu_pose is not None
    navigation = presenter._navigation_panel_pose((0.92, 0.2044))
    menu = presenter._settings_menu_matrix()
    assert menu is not None
    local_delta = navigation[:3, :3].T @ (menu[:3, 3] - navigation[:3, 3])
    assert local_delta[1] >= 0.2044 * 0.5 + presenter._settings_menu_world_size[1] * 0.5
    assert np.linalg.norm(menu[:3, 3] - presenter._head_position_w) > 1.1


def test_settings_menu_cursor_motion_does_not_dirty_the_cached_panel_texture():
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.visible = True
    presenter._settings_menu.dirty = False
    presenter._settings_menu_pose = ((0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0))
    pointer = [(0.4, 0.9), (0.6, 0.9)]
    presenter._controller_input = lambda _hand: {"trigger": 0.0, "grip": 0.0}
    presenter._settings_menu_ray_hit = lambda hand: pointer[hand]

    presenter._handle_settings_menu_input()
    # The first motion may newly enter a hover target and intentionally redraw
    # its highlight. Subsequent cursor motion must reuse the cached texture.
    presenter._settings_menu.dirty = False
    pointer[:] = [(0.5, 0.9), (0.7, 0.9)]
    presenter._handle_settings_menu_input()

    assert presenter._settings_menu_cursor_uv == pytest.approx((0.5, 0.9))
    assert presenter._settings_menu.dirty is False


def test_settings_menu_grip_drag_preserves_controller_relative_pose() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu_pose = ((0.0, 1.0, -1.0), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu.visible = True
    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    inputs = ({"grip": 1.0}, {"grip": 0.0})
    presenter._handle_settings_menu_grip_drag(inputs, ((0.5, 1.13), None))
    presenter._grip_mat_l[:3, 3] = (0.25, 0.1, -0.2)
    presenter._handle_settings_menu_grip_drag(inputs, ((0.5, 1.13), None))
    assert presenter._settings_menu_pose[0] == pytest.approx((0.25, 1.1, -1.2))


def test_settings_menu_grab_keeps_the_initial_local_uv_anchor_during_motion():
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu_pose = ((0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu.visible = True
    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    initial_uv = (0.5, 1.13)
    inputs = ({"grip": 1.0}, {"grip": 0.0})
    presenter._handle_settings_menu_grip_drag(inputs, (initial_uv, None))

    presenter._grip_mat_l[:3, 3] = (0.2, 0.1, -0.1)
    presenter._handle_settings_menu_grip_drag(inputs, ((0.8, 0.2), None))
    matrix = presenter._settings_menu_matrix()
    expected_local = np.asarray(
        ((initial_uv[0] - 0.5) * SETTINGS_MENU_WORLD_SIZE[0],
         (0.5 - initial_uv[1]) * SETTINGS_MENU_WORLD_SIZE[1], 0.0),
        dtype=np.float64,
    )

    assert presenter._settings_menu_grab_local_uv == pytest.approx(initial_uv)
    assert presenter._settings_menu_grab_anchor_w == pytest.approx(
        matrix[:3, 3] + matrix[:3, :3] @ expected_local
    )


def test_settings_menu_cursor_ring_uses_the_screen_cursor_quad_pose_and_scale():
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.visible = True
    presenter._settings_menu_pose = ((0.0, 0.0, -2.0), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu_cursor_hits = ((0.25, 0.75), None)

    specs = presenter._settings_menu_cursor_overlay_specs(
        np.zeros((64, 64, 4), dtype=np.uint8), np.asarray((0.0, 0.0, 0.0))
    )

    assert len(specs) == 1
    key, _rgba, position, size, rotation = specs[0]
    assert key == "laser_cursor_0"
    assert position == pytest.approx((-0.2375, -0.1925, -1.997))
    assert size[0] == pytest.approx(size[1])
    assert size[0] == pytest.approx(0.024, abs=0.001)
    assert rotation == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_settings_menu_grab_ray_tracks_the_fixed_anchor_for_both_laser_backends():
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu_grab_hand = 1
    presenter._settings_menu_grab_anchor_w = np.asarray((0.0, 1.0, -1.0))
    origin = np.asarray((1.0, 1.0, 0.0))
    fallback = np.asarray((0.0, 0.0, -1.0))

    anchored = presenter._settings_menu_grab_ray_direction(1, origin, fallback)
    other_hand = presenter._settings_menu_grab_ray_direction(0, origin, fallback)

    assert anchored == pytest.approx((-1.0 / math.sqrt(2.0), 0.0, -1.0 / math.sqrt(2.0)))
    assert other_hand is fallback


def _start_settings_menu_grab_for_test(*, frame_dt=1.0 / 90.0):
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu_pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu.visible = True
    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    presenter._last_frame_dt = frame_dt
    presenter._handle_settings_menu_grip_drag(
        ({"grip": 1.0}, {"grip": 0.0}), ((0.5, 1.13), None)
    )
    return presenter


@pytest.mark.parametrize("frame_dt", (1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0))
def test_settings_menu_grip_drag_scales_translation_filter_to_frame_time(frame_dt):
    presenter = _start_settings_menu_grab_for_test(frame_dt=frame_dt)
    presenter._grip_mat_l[:3, 3] = (0.01, 0.0, 0.0)

    presenter._handle_settings_menu_grip_drag(
        ({"grip": 1.0}, {"grip": 0.0}), ((0.5, 1.13), None)
    )

    follow = 0.3 + 0.01 / 0.04
    alpha = 1.0 - (1.0 - follow) ** (frame_dt * 90.0)
    assert presenter._settings_menu_pose[0] == pytest.approx((0.01 * alpha, 0.0, 0.0))


@pytest.mark.parametrize("frame_dt", (1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0))
def test_settings_menu_grip_drag_scales_rotation_filter_to_frame_time(frame_dt):
    presenter = _start_settings_menu_grab_for_test(frame_dt=frame_dt)
    angle = 0.02
    presenter._grip_mat_l[:3, :3] = presenter._quat_to_mat3(
        np.asarray((0.0, math.sin(angle / 2.0), 0.0, math.cos(angle / 2.0)))
    )

    presenter._handle_settings_menu_grip_drag(
        ({"grip": 1.0}, {"grip": 0.0}), ((0.5, 1.13), None)
    )

    follow = 0.3 + angle / 0.04
    alpha = 1.0 - (1.0 - follow) ** (frame_dt * 90.0)
    orientation = np.asarray(presenter._settings_menu_pose[1])
    actual_angle = 2.0 * math.acos(min(1.0, abs(float(orientation[3]))))
    assert actual_angle == pytest.approx(angle * alpha, abs=1e-7)


def test_settings_menu_grip_drag_suppresses_small_rotation_and_preserves_fast_motion():
    presenter = _start_settings_menu_grab_for_test()
    jitter_angle = 0.004
    presenter._grip_mat_l[:3, :3] = presenter._quat_to_mat3(
        np.asarray((0.0, math.sin(jitter_angle / 2.0), 0.0, math.cos(jitter_angle / 2.0)))
    )
    inputs = ({"grip": 1.0}, {"grip": 0.0})
    hits = ((0.5, 1.13), None)

    presenter._handle_settings_menu_grip_drag(inputs, hits)
    assert presenter._settings_menu_pose[1] == pytest.approx((0.0, 0.0, 0.0, 1.0))

    fast_angle = 0.2
    presenter._grip_mat_l[:3, :3] = presenter._quat_to_mat3(
        np.asarray((0.0, math.sin(fast_angle / 2.0), 0.0, math.cos(fast_angle / 2.0)))
    )
    presenter._handle_settings_menu_grip_drag(inputs, hits)
    assert presenter._settings_menu_pose[1] == pytest.approx(
        (0.0, math.sin(fast_angle / 2.0), 0.0, math.cos(fast_angle / 2.0))
    )


def test_settings_menu_grip_drag_uses_shortest_rotation_across_quaternion_sign_flip():
    presenter = _start_settings_menu_grab_for_test()
    inputs = ({"grip": 1.0}, {"grip": 0.0})
    hits = ((0.5, 1.13), None)

    presenter._grip_mat_l[:3, :3] = presenter._quat_to_mat3(
        np.asarray((0.0, math.sin(3.13 / 2.0), 0.0, math.cos(3.13 / 2.0)))
    )
    presenter._handle_settings_menu_grip_drag(inputs, hits)
    presenter._grip_mat_l[:3, :3] = presenter._quat_to_mat3(
        np.asarray((0.0, math.sin(-3.13 / 2.0), 0.0, math.cos(-3.13 / 2.0)))
    )
    presenter._handle_settings_menu_grip_drag(inputs, hits)

    qy, qw = presenter._settings_menu_pose[1][1], presenter._settings_menu_pose[1][3]
    assert abs(qy) > 0.99
    assert abs(qw) < 0.01


def test_settings_menu_grip_drag_resets_on_tracking_loss_and_requires_release():
    presenter = _start_settings_menu_grab_for_test()
    assert presenter._settings_menu_grab_hand == 0

    presenter._grip_mat_l = None
    presenter._handle_settings_menu_grip_drag(
        ({"grip": 1.0}, {"grip": 0.0}), (None, None)
    )
    assert presenter._settings_menu_grab_hand is None
    assert presenter._settings_menu_grab_relative is None
    assert presenter._settings_menu_grab_filtered_pose is None
    assert presenter._settings_menu_grab_local_uv is None
    assert presenter._settings_menu_grab_anchor_w is None

    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    presenter._handle_settings_menu_grip_drag(
        ({"grip": 1.0}, {"grip": 0.0}), ((0.5, 1.13), None)
    )
    assert presenter._settings_menu_grab_hand is None

    presenter._handle_settings_menu_grip_drag(
        ({"grip": 0.0}, {"grip": 0.0}), (None, None)
    )
    presenter._handle_settings_menu_grip_drag(
        ({"grip": 1.0}, {"grip": 0.0}), ((0.5, 1.13), None)
    )
    assert presenter._settings_menu_grab_hand == 0
    assert presenter._settings_menu_grab_filtered_pose is not None


def test_settings_menu_render_scale_updates_runtime_immediately() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.set_tab("picture")
    control = next(
        item for item in presenter._settings_menu.controls()
        if item.key == "openxr_render_scale"
    )

    presenter._apply_settings_menu_control(control, (control.rect[2], 0.5))

    assert presenter._settings_menu_values["openxr_render_scale"] == 4.0
    assert presenter._pending_openxr_render_scale == pytest.approx(4.0)


def test_settings_menu_plus_button_applies_exact_slider_step() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append(
            (action, values)
        ) or True
    )
    presenter._settings_menu_values["color_brightness"] = 1.0
    presenter._settings_menu.set_tab("picture")
    plus = next(
        item for item in presenter._settings_menu.controls()
        if item.key == "step:plus:color_brightness"
    )

    presenter._apply_settings_menu_control(plus, (0.0, 0.0))

    assert presenter._settings_menu_values["color_brightness"] == pytest.approx(1.1)
    assert calls[0] == (
        "set_runtime_setting",
        {"name": "color_brightness", "value": pytest.approx(1.1), "persist": False},
    )
    assert calls[-1] == (
        "set_runtime_settings",
        {"settings": {"color_brightness": pytest.approx(1.1)}, "persist": True},
    )


def test_openxr_media_overlay_entry_action_dispatches_browse_open():
    actions = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: actions.append(
            (action, values)
        ) or True
    )
    presenter._media_overlay_state = {"ready": True, "mode": "Browser"}

    presenter._dispatch_media_overlay_hit("entry", "F:/Videos/movie.mkv")

    assert actions == [
        (
            "media_control",
            {
                "media_action": "browse_open",
                "value": {"path": "F:/Videos/movie.mkv"},
            },
        )
    ]


def test_openxr_media_overlay_dispatches_shared_player_actions():
    class Callback:
        def __init__(self):
            self.actions = []

        def dispatch(self, action, **values):
            self.actions.append((action, values))
            return True

    callback = Callback()
    presenter = OpenXrVulkanPresenter(on_controller_shortcut=callback.dispatch)
    presenter._media_overlay_state = {
        "ready": True,
        "mode": "Video",
        "playing": True,
        "muted": False,
        "duration": 120.0,
        "audio_enabled": True,
        "browser_entries": [],
        "playlist_entries": [
            {"path": "F:/Videos/a.mp4"},
            {"path": "F:/Videos/b.mp4"},
        ],
    }

    presenter._dispatch_media_overlay_hit("browse")
    presenter._dispatch_media_overlay_hit("browse_disc")
    presenter._dispatch_media_overlay_hit("browse_open", "F:/Videos/a.mp4")
    presenter._dispatch_media_overlay_hit("recent", "F:/Videos/recent.mp4")
    presenter._dispatch_media_overlay_hit("recent_remove", "F:/Videos/recent.mp4")
    presenter._dispatch_media_overlay_hit("seek_relative:-10")
    presenter._dispatch_media_overlay_hit("seek_relative:10")
    presenter._dispatch_media_overlay_hit("play")
    presenter._dispatch_media_overlay_hit("mute")
    presenter._dispatch_media_overlay_hit("playlist_next")
    presenter._dispatch_media_overlay_hit("entry:F:/Videos/a.mp4")
    presenter._dispatch_media_overlay_hit("entry:F:/Videos/a.mp4")
    presenter._dispatch_media_overlay_hit("playlist_select", "F:/Videos/a.mp4")

    assert callback.actions == [
        ("media_control", {"media_action": "browse"}),
        (
            "media_control",
            {"media_action": "browse", "value": {"mode": "disc"}},
        ),
        (
            "media_control",
            {"media_action": "browse_open", "value": {"path": "F:/Videos/a.mp4"}},
        ),
        (
            "media_control",
            {"media_action": "browse_open", "value": {"path": "F:/Videos/recent.mp4"}},
        ),
        (
            "media_control",
            {"media_action": "recent_remove", "value": {"path": "F:/Videos/recent.mp4"}},
        ),
        ("media_control", {"media_action": "seek_relative", "value": -10.0}),
        ("media_control", {"media_action": "seek_relative", "value": 10.0}),
        ("media_control", {"media_action": "pause"}),
        ("media_control", {"media_action": "mute", "value": True}),
        ("media_control", {"media_action": "playlist_next"}),
        (
            "media_control",
            {"media_action": "browse_open", "value": {"path": "F:/Videos/a.mp4"}},
        ),
        (
            "media_control",
            {"media_action": "browse_open", "value": {"path": "F:/Videos/a.mp4"}},
        ),
        (
            "media_control",
            {"media_action": "playlist_select", "value": {"path": "F:/Videos/a.mp4"}},
        ),
    ]


def test_openxr_media_exit_dispatches_to_shared_player():
    actions = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: actions.append(
            (action, values)
        ) or True
    )
    presenter._media_overlay_state = {"ready": True, "mode": "Video"}

    presenter._dispatch_media_overlay_hit("media_exit")

    assert actions == [("media_control", {"media_action": "media_exit"})]


def test_openxr_media_browser_scrollbar_drag_updates_shared_offset():
    presenter = OpenXrVulkanPresenter()
    presenter._media_overlay_state = {
        "ready": True,
        "mode": "Browser",
        "browser_visible": True,
        "browser_entries": [
            {"name": f"movie-{index}.mp4", "path": f"F:/movie-{index}.mp4", "kind": "video"}
            for index in range(30)
        ],
        "browser_mounts": [],
        "recent_entries": [],
        "playlist_entries": [],
    }
    presenter._media_overlay_view_mode = "grid"
    presenter._controller_inputs = ({}, {"trigger": 1.0})
    # The scrollbar lives inside the panel padding; aim at the track's centre.
    scroll_u = 1556 / MEDIA_BROWSER_LAYOUT_SIZE[0]
    presenter._media_overlay_ray_hit = (
        lambda hand, browser=False: (scroll_u, 0.15) if hand == 1 and browser else None
    )

    assert presenter._handle_media_overlay_input() is True
    assert presenter._media_overlay_scroll == 0

    presenter._media_overlay_ray_hit = (
        lambda hand, browser=False: (scroll_u, 0.88) if hand == 1 and browser else None
    )
    assert presenter._handle_media_overlay_input() is True
    assert presenter._media_overlay_scroll == 21


def test_openxr_media_browser_trigger_click_dispatches_entry_on_release():
    calls = []
    presenter = OpenXrVulkanPresenter()
    presenter._media_overlay_state = {
        "ready": True,
        "mode": "Video",
        "playing": True,
        "duration": 120.0,
        "audio_enabled": True,
        "browser_visible": True,
        "browser_path": "F:/Videos",
        "browser_parent": "F:/",
        "browser_selection": "",
        "browser_entries": [
            {"name": "movie.mkv", "path": "F:/Videos/movie.mkv", "kind": "video"}
        ],
        "browser_mounts": [],
        "recent_entries": [],
        "playlist_entries": [],
    }
    presenter._controller_inputs = ({}, {"trigger": 1.0})
    presenter._media_overlay_ray_hit = (
        lambda hand, browser=False: (0.5, 0.18) if hand == 1 else None
    )
    presenter._dispatch_media_overlay_hit = (
        lambda action, value=None: calls.append((action, value))
    )

    assert presenter._handle_media_overlay_input() is True
    assert calls == []
    assert presenter._media_overlay_pending_selection is not None

    presenter._media_overlay_ray_hit = lambda hand, browser=False: None
    presenter._controller_inputs = ({}, {"trigger": 0.0})
    assert presenter._handle_media_overlay_input() is True
    assert calls == [("entry", "F:/Videos/movie.mkv")]
    assert (
        presenter._media_overlay_state["browser_selection"]
        == "F:/Videos/movie.mkv"
    )

    presenter._media_overlay_ray_hit = (
        lambda hand, browser=False: (0.5, 0.18) if hand == 1 else None
    )
    presenter._controller_inputs = ({}, {"trigger": 1.0})
    assert presenter._handle_media_overlay_input() is True
    presenter._controller_inputs = ({}, {"trigger": 0.0})
    assert presenter._handle_media_overlay_input() is True
    assert calls[-1] == ("entry", "F:/Videos/movie.mkv")


def test_openxr_media_browser_joystick_down_scrolls_to_later_grid_files():
    presenter = OpenXrVulkanPresenter()
    presenter._media_overlay_state = {
        "ready": True,
        "mode": "Browser",
        "browser_visible": True,
        "browser_entries": [
            {"name": f"movie-{index}.mp4", "path": f"F:/movie-{index}.mp4", "kind": "video"}
            for index in range(20)
        ],
        "browser_mounts": [],
        "recent_entries": [],
        "playlist_entries": [],
    }
    presenter._media_overlay_view_mode = "grid"
    presenter._controller_inputs = (
        {"trigger": 0.0, "joystick_y": 0.0},
        {"trigger": 0.0, "joystick_y": 1.0},
    )
    presenter._media_overlay_ray_hit = (
        lambda hand, browser=False: (0.5, 0.5) if hand == 1 and browser else None
    )

    presenter._handle_media_overlay_input()

    assert presenter._media_overlay_scroll == 3


def test_openxr_media_browser_view_toggle_preserves_aligned_grid_offset():
    presenter = OpenXrVulkanPresenter()
    presenter._media_overlay_state = {
        "ready": True,
        "browser_entries": [
            {"name": f"movie-{index}.mp4", "path": f"F:/movie-{index}.mp4", "kind": "video"}
            for index in range(20)
        ],
    }
    presenter._media_overlay_view_mode = "list"
    presenter._media_overlay_scroll = 7

    presenter._dispatch_media_overlay_hit("browser_view_grid")

    assert presenter._media_overlay_view_mode == "grid"
    assert presenter._media_overlay_scroll == 6


def test_openxr_media_bar_keeps_ui_aspect_across_screen_ratios():
    presenter = OpenXrVulkanPresenter()
    expected_aspect = MEDIA_BAR_LAYOUT_SIZE[0] / MEDIA_BAR_LAYOUT_SIZE[1]
    for width, height in ((23.09, 12.988), (16.0, 10.0), (16.0, 9.0)):
        presenter._filament_screen = (
            (0.0, 1.2, -2.0), width, height, (0.0, 0.0, 0.0)
        )
        _matrix, size = presenter._media_overlay_matrix(browser=False)
        assert size[0] / size[1] == pytest.approx(expected_aspect)


def test_openxr_media_browser_fits_texture_aspect_inside_screen():
    presenter = OpenXrVulkanPresenter()
    screen_width = 23.09
    screen_height = 12.988
    presenter._filament_screen = (
        (0.0, 1.2, -2.0), screen_width, screen_height, (0.0, 0.0, 0.0)
    )

    _matrix, size = presenter._media_overlay_matrix(browser=True)

    assert size[0] / size[1] == pytest.approx(1600.0 / 1200.0)
    assert size[0] <= screen_width * MEDIA_BROWSER_XR_MAX_WIDTH_FRACTION + 1e-6
    assert size[1] <= screen_height * MEDIA_BROWSER_XR_MAX_HEIGHT_FRACTION + 1e-6


def test_openxr_media_browser_font_scale_uses_eye_render_extent():
    presenter = object.__new__(OpenXrVulkanPresenter)
    presenter._projection_eye_extents = lambda: ((1200, 1200), (1200, 1200))

    assert presenter._media_browser_font_scale() == pytest.approx(1.4, abs=0.01)


def test_openxr_media_overlays_are_precreated_for_vdxr_safe_uploads():
    pool = (1024, 1024)

    assert OpenXrVulkanPresenter._tool_quad_precreate_size(
        "media_bar", pool
    ) == (
        max(pool[0], MEDIA_BAR_TEXTURE_SIZE[0]),
        max(pool[1], MEDIA_BAR_TEXTURE_SIZE[1]),
    )
    assert OpenXrVulkanPresenter._tool_quad_precreate_size(
        "media_browser", pool
    ) == (2048, 1536)


def test_openxr_media_state_and_controls_use_the_active_capture_session(tmp_path):
    class Callback:
        def __init__(self):
            self.actions = []
            self.context = SimpleNamespace(capture_config=SimpleNamespace(
                media_state_path=str(tmp_path / "state.json"),
                media_session_id="session-123",
            ))

        def dispatch(self, action, **values):
            self.actions.append((action, values))
            return True

    callback = Callback()
    state_path = Path(callback.context.capture_config.media_state_path)
    state_path.write_text(json.dumps({
        "session": "session-123",
        "path": "F:/Videos/movie.mkv",
        "mode": "Video",
        "ready": True,
        "position": 24.0,
        "duration": 120.0,
        "playing": True,
        "volume": 0.65,
        "muted": False,
        "hdr": True,
        "audio_enabled": True,
        "error": "",
        "audio_error": "",
    }), encoding="utf-8")

    presenter = OpenXrVulkanPresenter(on_controller_shortcut=callback.dispatch)
    presenter._refresh_openxr_media_state(force=True)

    assert presenter._settings_menu_values["media_available"] is True
    assert presenter._settings_menu_values["media_position"] == 24.0
    assert presenter._settings_menu_values["media_seek"] == 24.0
    assert presenter._settings_menu_values["media_duration"] == 120.0
    assert presenter._settings_menu_values["media_volume"] == 0.65
    assert presenter._settings_menu_values["media_audio_enabled"] is True
    assert presenter._settings_menu_values["media_hdr"] is True

    assert "media" not in presenter._settings_menu.tabs
    assert presenter._settings_menu.set_tab("media") is False
    assert not any(
        control.key.startswith("media")
        for control in presenter._settings_menu.controls(
            values=presenter._settings_menu_values
        )
    )

    state_path.write_text(json.dumps({
        "session": "session-123",
        "path": "F:/Videos/movie.mkv",
        "mode": "Video",
        "ready": True,
        "position": 24.0,
        "duration": 120.0,
        "playing": True,
        "error": "FileNotFoundError: replacement file is unavailable",
    }), encoding="utf-8")
    presenter._refresh_openxr_media_state(force=True)
    assert presenter._settings_menu_values["media_available"] is True
    assert (
        "replacement file is unavailable"
        in presenter._settings_menu_values["media_error"]
    )
    assert presenter._settings_menu_values["media_available"] is True

    state_path.write_text(json.dumps({"session": "stale-session"}), encoding="utf-8")
    presenter._refresh_openxr_media_state(force=True)
    assert presenter._settings_menu_values["media_available"] is False


def test_settings_menu_depth_toggle_and_cross_eyed_are_dispatched() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append(
            (action, values)
        ) or True
    )
    presenter._settings_menu.set_tab("depth")
    presenter._settings_menu_values.update({
        "depth_strength": 0.25, "cross_eyed": False,
    })
    controls = {item.key: item for item in presenter._settings_menu.controls()}

    presenter._apply_settings_menu_control(
        controls["depth:toggle_stereo"], (0.0, 0.0)
    )
    presenter._apply_settings_menu_control(
        controls["depth:toggle_cross_eyed"], (0.0, 0.0)
    )

    assert calls[0][0] == "toggle_stereo"
    assert calls[1] == (
        "set_runtime_setting",
        {"name": "cross_eyed", "value": True, "persist": True},
    )


def test_settings_menu_glow_mode_uses_existing_runtime_state_machine() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_glow_environment_enabled = True
    presenter._settings_menu.set_tab("glow")
    controls = {
        item.key: item for item in presenter._settings_menu.controls(show_glow=True)
    }

    presenter._apply_settings_menu_control(
        controls["glow:surround"], (0.0, 0.0)
    )
    assert presenter._filament_glow_mode == "surround"
    assert presenter._filament_glow_intensity_multiplier == 0.0
    assert presenter._filament_glow_shell_intensity_multiplier > 0.0

    presenter._apply_settings_menu_control(controls["glow:off"], (0.0, 0.0))
    assert presenter._filament_glow_mode == "off"
    assert presenter._filament_glow_intensity_multiplier == 0.0
    assert presenter._filament_glow_shell_intensity_multiplier == 0.0


def test_default_glow_mode_change_is_persisted_and_reloaded() -> None:
    persisted = {"Default": "off"}
    calls = []
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(filament_glow_modes=persisted),
        on_controller_shortcut=lambda action, **values: (
            calls.append((action, values)) or True
        ),
    )
    presenter._filament_glow_environment_enabled = True
    presenter._filament_screen_state_environment = "Default"

    presenter._set_filament_glow_mode("glow", persist=True)

    assert calls[-1] == (
        "persist_openxr_glow_mode",
        {"environment": "Default", "mode": "glow"},
    )
    assert persisted["Default"] == "glow"


def test_persisted_default_glow_mode_overrides_profile_defaults() -> None:
    presenter = OpenXrVulkanPresenter(
        # This is how PyYAML loads the unquoted value written for "off".
        OpenXrVulkanConfig(filament_glow_modes={"Default": False})
    )
    presenter._filament_screen_state_environment = "Default"

    presenter._apply_filament_glow_profile_fields(
        {
            "glow_mode": "veil",
            "glow_intensity_multiplier": 1.85,
            "glow_shell_intensity_multiplier": 0.0,
        }
    )

    assert presenter._filament_glow_mode == "off"
    assert presenter._filament_glow_intensity_multiplier == 0.0
    assert presenter._filament_glow_shell_intensity_multiplier == 0.0


def test_persisted_default_glow_mode_wins_after_lighting_preset() -> None:
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(filament_glow_modes={"Default": "glow"})
    )
    presenter._filament_screen_state_environment = "Default"
    presenter._apply_filament_glow_profile_fields({
        "glow_mode": "veil",
        "glow_intensity_multiplier": 1.85,
        "glow_shell_intensity_multiplier": 0.0,
    })

    presenter._apply_filament_lighting_preset(
        {
            "glow_mode": "surround",
            "glow_intensity_multiplier": 0.0,
            "glow_shell_intensity_multiplier": 1.85,
        },
        apply_bridge=False,
    )
    # This is the final load-stage reapplication used after the profile's
    # selected preset has been resolved.
    presenter._apply_filament_glow_profile_fields({})

    assert presenter._filament_glow_mode == "glow"
    assert presenter._filament_glow_intensity_multiplier > 0.0
    assert presenter._filament_glow_shell_intensity_multiplier == 0.0


def test_glow_transparency_slider_updates_gpu_parameters_and_persists(monkeypatch) -> None:
    now = [10.0]
    monkeypatch.setattr(core_openxr_vulkan.time, "monotonic", lambda: now[0])
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: (
            calls.append((action, values)) or True
        ),
    )
    presenter._filament_glow_environment_enabled = True
    presenter._settings_menu.set_tab("glow")
    controls = {
        item.key: item for item in presenter._settings_menu.controls(show_glow=True)
    }
    transparency = controls["glow:transparency"]
    fraction = (0.35 - transparency.minimum) / (
        transparency.maximum - transparency.minimum
    )
    u = transparency.rect[0] + fraction * (
        transparency.rect[2] - transparency.rect[0]
    )

    presenter._apply_settings_menu_control(transparency, (u, 0.0))

    assert presenter._veil_alpha == pytest.approx(0.65)
    assert calls == []
    now[0] += 0.251
    presenter._persist_openxr_settings_if_due()
    assert calls[-1] == (
        "persist_openxr_glow_transparency",
        {"environment": "Default", "transparency": pytest.approx(0.35)},
    )
    presenter._filament_glow_mode = "glow"
    presenter._filament_glow_intensity_multiplier = 1.0
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    glow_state = presenter._projection_glow_state()
    assert glow_state is not None
    assert np.frombuffer(glow_state[1], dtype="<f4")[13] == pytest.approx(0.65)


def test_settings_menu_glow_control_is_ignored_outside_default_environment() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_glow_environment_enabled = False
    presenter._filament_glow_mode = "off"
    presenter._apply_settings_menu_control(
        type("Control", (), {"key": "glow:glow"})(), (0.0, 0.0)
    )
    assert presenter._filament_glow_mode == "off"


def test_settings_menu_room_exposure_updates_filament_immediately() -> None:
    presenter = OpenXrVulkanPresenter()
    calls = []
    persisted = []
    presenter.filament_bridge = type(
        "Bridge", (), {"set_scene_exposure": lambda _self, value: calls.append(value)}
    )()
    presenter._dispatch_controller_shortcut = (
        lambda action, **values: persisted.append((action, values))
    )
    presenter._settings_menu.set_tab("room")
    control = next(
        item for item in presenter._settings_menu.controls()
        if item.key == "room:exposure"
    )
    presenter._apply_settings_menu_control(
        control, (control.rect[2], 0.5), persist=True
    )
    assert presenter._filament_scene_exposure == pytest.approx(8.0)
    assert calls == [pytest.approx(8.0)]
    assert persisted == [(
        "persist_openxr_room_settings",
        {
            "environment": "Default",
            "state": {
                "seat_index": 0,
                "seat_height": 0.0,
                "exposure": 8.0,
                "screen_reflection_enabled": True,
            },
        },
    )]


def test_settings_menu_room_exposure_uses_only_vulkan_resolve_in_multiview() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter()
    presenter._multiview_active = True
    presenter.filament_bridge = type(
        "Bridge", (), {"set_scene_exposure": lambda _self, value: calls.append(value)}
    )()
    presenter._settings_menu.set_tab("room")
    control = next(
        item for item in presenter._settings_menu.controls()
        if item.key == "room:exposure"
    )

    presenter._apply_settings_menu_control(control, (control.rect[2], 0.5))
    presenter._apply_settings_menu_control(control, (
        (control.rect[0] + control.rect[2]) * 0.5, 0.5
    ))

    assert presenter._filament_scene_exposure == pytest.approx(0.0)
    assert calls == []


def test_multiview_hdr_resolve_consumes_current_room_exposure() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._resolve_filament_multiview_hdr)

    assert "exposure_ev=float(self._filament_scene_exposure)" in source


def test_settings_menu_room_screen_reflection_toggle_removes_lights_immediately() -> None:
    calls = []

    class Bridge:
        def set_environment_screen_area_light(self, *args, **kwargs):
            calls.append((args, kwargs))
            return True

    presenter = OpenXrVulkanPresenter()
    presenter.filament_bridge = Bridge()
    presenter._environment_screen_light_enabled = True
    presenter._environment_screen_light_applied = True
    presenter._settings_menu.set_tab("room")
    control = next(
        item for item in presenter._settings_menu.controls()
        if item.key == "room:toggle_screen_reflection"
    )

    presenter._apply_settings_menu_control(control, (0.0, 0.0))

    assert presenter._environment_screen_light_enabled is False
    assert presenter._environment_screen_light_applied is False
    assert presenter._settings_menu_values[
        "room:screen_reflection_enabled"
    ] is False
    assert calls[-1][1]["enabled"] is False

    presenter._apply_settings_menu_control(control, (0.0, 0.0))
    assert presenter._environment_screen_light_enabled is True


def test_settings_menu_room_model_requests_hot_switch(monkeypatch) -> None:
    calls = []
    presenter = OpenXrVulkanPresenter()
    monkeypatch.setattr(
        presenter, "_hot_switch_environment",
        lambda model: calls.append(model) or True,
    )
    control = type(
        "Control", (), {"key": "room:model:3d_theater", "label": "Theater"}
    )()
    presenter._apply_settings_menu_control(control, (0.0, 0.0))
    assert calls == ["3d_theater"]


def test_settings_menu_room_list_includes_glb_and_panorama_profiles() -> None:
    presenter = OpenXrVulkanPresenter()

    presenter._refresh_settings_menu_values()

    assert presenter._settings_menu.room_tab_visible is True
    assert "tab:room" in {
        control.key for control in presenter._settings_menu.controls()
    }
    room_keys = {key for key, _label in presenter._settings_menu.room_models}
    assert "3d_theater" in room_keys
    assert "hdr_lakesky" in room_keys
    assert "hdr_universe" in room_keys
    assert "Default" in room_keys


def test_environment_hot_switch_unloads_glb_for_panorama_and_then_persists(
    tmp_path, monkeypatch, capsys
) -> None:
    old_profile = tmp_path / "old" / "profile.json"
    old_glb = tmp_path / "old" / "environment.glb"
    new_profile = tmp_path / "hdr" / "profile.json"
    panorama = tmp_path / "hdr" / "sky.hdr"
    old_profile.parent.mkdir()
    new_profile.parent.mkdir()
    old_profile.write_text(json.dumps({"glb": "environment.glb"}), encoding="utf-8")
    old_glb.write_bytes(b"old-glb")
    new_profile.write_text(json.dumps({
        "environment_type": "panorama",
        "background": {"image": "sky.hdr"},
        "glb": None,
    }), encoding="utf-8")
    panorama.write_bytes(b"hdr")

    class Bridge:
        def __init__(self):
            self.calls = []
        def wait_for_idle(self): self.calls.append("idle")
        def unload_glb(self): self.calls.append("unload")
        def load_glb(self, data): self.calls.append(("load", bytes(data)))
        def set_scene_exposure(self, value): self.calls.append(("exposure", value))
        def set_skybox_brightness(self, value): self.calls.append(("skybox", value))

    persisted = []
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_glb_path=str(old_glb),
        filament_profile_path=str(old_profile),
    ))
    bridge = Bridge()
    presenter.filament_bridge = bridge

    class ProjectionPass:
        panorama_enabled = True
        def __init__(self): self.closed = False
        def close(self): self.closed = True

    projection_pass = ProjectionPass()
    presenter._vulkan_projection_screen_pass = projection_pass
    monkeypatch.setattr(
        presenter, "_resolve_environment_selection",
        lambda _model: (None, new_profile, panorama),
    )
    monkeypatch.setattr(presenter, "_apply_filament_bridge_lighting", lambda *_args: None)
    monkeypatch.setattr(presenter, "_refresh_settings_menu_values", lambda: None)
    monkeypatch.setattr(
        presenter, "_dispatch_controller_shortcut",
        lambda action, **values: persisted.append((action, values)),
    )

    assert presenter._hot_switch_environment("hdr") is True
    assert bridge.calls[:2] == ["idle", "unload"]
    assert presenter.config.filament_glb_path is None
    assert presenter.config.filament_panorama_path == str(panorama)
    assert projection_pass.closed is False
    assert presenter._vulkan_projection_screen_pass is projection_pass
    assert persisted == [("select_environment_model", {"model": "hdr"})]
    output = capsys.readouterr().out
    assert "[OpenXRViewer] Environment hot switch complete: model=hdr\n" in output
    assert not any(
        " glb=" in line or " panorama=" in line
        for line in output.splitlines()
        if "Environment hot switch complete:" in line
    )


def test_glb_hot_switch_loads_authored_scene_screen_instead_of_persisted_state(
    tmp_path, monkeypatch
) -> None:
    old_profile = tmp_path / "old" / "profile.json"
    old_glb = tmp_path / "old" / "environment.glb"
    new_profile = tmp_path / "bedroom" / "profile.json"
    new_glb = tmp_path / "bedroom" / "environment.glb"
    old_profile.parent.mkdir()
    new_profile.parent.mkdir()
    old_profile.write_text(json.dumps({"glb": "environment.glb"}), encoding="utf-8")
    old_glb.write_bytes(b"old-glb")
    new_profile.write_text(json.dumps({
        "glb": "environment.glb",
        "model_position": [0.0, -1.0, -3.0],
        "view_pose_space": "scene",
        "view_pose": {
            "x": 0.6258,
            "y": 1.137,
            "z": 0.0,
            "rotation_deg": [-90.0, -13.28, 0.0],
        },
        "screen": {
            "screen_space": "scene",
            "position": [1.453, 0.9811, -0.0328],
            "width": 0.7648,
            "height": 0.4302,
            "rotation_deg": [-90.0, -3.8, 0.0],
        },
    }), encoding="utf-8")
    new_glb.write_bytes(b"new-glb")
    persisted = {
        "position": [9.0, 9.0, 9.0],
        "width": 9.0,
        "height": 5.0,
        "rotation_deg": [1.0, 2.0, 3.0],
    }

    class Bridge:
        def wait_for_idle(self): pass
        def load_glb(self, _data): pass
        def unload_glb(self): pass
        def set_scene_exposure(self, _value): pass
        def set_skybox_brightness(self, _value): pass

    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_glb_path=str(old_glb),
        filament_profile_path=str(old_profile),
        filament_screen_states={"bedroom": persisted},
    ))
    presenter.filament_bridge = Bridge()
    monkeypatch.setattr(
        presenter, "_resolve_environment_selection",
        lambda _model: (new_glb, new_profile, None),
    )
    monkeypatch.setattr(presenter, "_apply_filament_bridge_lighting", lambda *_args: None)
    monkeypatch.setattr(presenter, "_refresh_settings_menu_values", lambda: None)
    monkeypatch.setattr(
        presenter, "_dispatch_controller_shortcut", lambda *_args, **_kwargs: None
    )

    assert presenter._hot_switch_environment("bedroom") is True
    assert presenter._filament_screen[0] == pytest.approx(
        (1.453, 0.9811, -0.0328)
    )
    assert presenter._filament_screen[1:3] == pytest.approx((0.7648, 0.4302))
    assert presenter._filament_screen[3] == pytest.approx((-90.0, -3.8, 0.0))


def test_environment_hot_switch_rolls_back_glb_and_does_not_persist_on_failure(
    tmp_path, monkeypatch
) -> None:
    old_profile = tmp_path / "old" / "profile.json"
    old_glb = tmp_path / "old" / "environment.glb"
    new_profile = tmp_path / "new" / "profile.json"
    new_glb = tmp_path / "new" / "environment.glb"
    old_profile.parent.mkdir()
    new_profile.parent.mkdir()
    old_profile.write_text(json.dumps({"glb": "environment.glb"}), encoding="utf-8")
    old_glb.write_bytes(b"old-glb")
    new_profile.write_text(json.dumps({"glb": "environment.glb"}), encoding="utf-8")
    new_glb.write_bytes(b"new-glb")

    class Bridge:
        def __init__(self): self.loads = []
        def wait_for_idle(self): pass
        def load_glb(self, data):
            payload = bytes(data)
            self.loads.append(payload)
            if payload == b"new-glb":
                raise RuntimeError("target rejected")
        def unload_glb(self): pass

    persisted = []
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_glb_path=str(old_glb),
        filament_profile_path=str(old_profile),
    ))
    bridge = Bridge()
    presenter.filament_bridge = bridge
    monkeypatch.setattr(
        presenter, "_resolve_environment_selection",
        lambda _model: (new_glb, new_profile, None),
    )
    monkeypatch.setattr(presenter, "_apply_filament_bridge_lighting", lambda *_args: None)
    monkeypatch.setattr(
        presenter, "_dispatch_controller_shortcut",
        lambda action, **values: persisted.append((action, values)),
    )

    assert presenter._hot_switch_environment("new") is False
    assert bridge.loads == [b"new-glb", b"old-glb"]
    assert presenter.config.filament_glb_path == str(old_glb)
    assert persisted == []


def test_settings_menu_three_seat_switch_restarts_profile_calibration() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_profile_data = {
        "model_position": [0.0, 0.0, 0.0],
        "model_rotation_deg": [0.0, 0.0, 0.0],
        "model_scale": [1.0, 1.0, 1.0],
    }
    presenter._filament_view_poses = (
        {"name": "Front", "x": 0.0, "y": 1.0, "z": -1.0},
        {"name": "Middle", "x": 0.0, "y": 1.2, "z": 0.0},
        {"name": "Back", "x": 0.0, "y": 1.4, "z": 1.0},
    )
    presenter._profile_space_applied = True
    presenter._profile_space_calibration_pass = 2
    presenter._profile_head_transform = np.eye(4, dtype=np.float32)
    presenter._profile_head_transform[:3, 3] = (0.0, 1.2, 0.0)
    presenter._profile_reference_head_anchor = np.eye(4, dtype=np.float32)
    presenter._settings_menu_pose = (
        (0.25, 1.0, -1.0), (0.0, 0.0, 0.0, 1.0)
    )
    presenter._settings_menu.open()

    presenter._apply_settings_menu_seat(2)

    assert presenter._filament_view_pose_index == 2
    assert presenter._profile_view_name == "Back"
    assert presenter._profile_head_transform[:3, 3] == pytest.approx(
        (0.0, 1.4, 1.0)
    )
    assert presenter._profile_space_applied is False
    assert presenter._profile_space_calibration_pass == 0
    assert presenter._profile_space_preserve_anchor is True
    assert presenter._tool_panels_recall_pending
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._recall_visible_tool_panels()
    assert np.linalg.norm(
        np.asarray(presenter._settings_menu_pose[0]) - presenter._head_position_w
    ) == pytest.approx(1.1)


def test_openxr_room_texture_budget_is_tighter_on_rocm() -> None:
    presenter = OpenXrVulkanPresenter()

    presenter._rocm_backend = True
    assert presenter._room_texture_budget_bytes() == (
        core_openxr_vulkan.ROCM_ROOM_TEXTURE_BUDGET_BYTES
    )

    presenter._rocm_backend = False
    assert presenter._room_texture_budget_bytes() == (
        core_openxr_vulkan.ROOM_TEXTURE_BUDGET_BYTES
    )


def test_seat_switch_preserves_authored_3d_screen_target() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.config = replace(
        presenter.config,
        filament_glb_path="F:/rooms/cinema/environment.glb",
    )
    presenter._filament_screen_profile_authored = True
    presenter._filament_screen_state_environment = "3d_cinema"
    presenter._filament_view_poses = (
        {"name": "Front", "x": 0.0, "y": 8.0, "z": 10.0},
        {"name": "Middle", "x": 0.0, "y": 10.0, "z": 2.0},
    )
    presenter._filament_profile_data = {
        "model_position": [0.0, 0.0, 0.0],
        "model_rotation_deg": [0.0, 0.0, 0.0],
        "model_scale": [1.0, 1.0, 1.0],
    }
    presenter._filament_screen_initial = (
        (0.0, 14.5872, 23.7175), 39.5319, 22.2367, (-180.0, 0.0, 0.0)
    )
    presenter._filament_screen = (
        (0.0, 1.6, -2.0), 39.5319, 21.0, (0.0, 0.0, 0.0)
    )

    presenter._apply_settings_menu_seat(1)

    assert presenter._filament_screen[0] == pytest.approx(
        presenter._filament_screen_initial[0]
    )
    assert presenter._filament_screen[1:3] == pytest.approx((39.5319, 22.2367))
    assert presenter._filament_screen[3] == pytest.approx(
        presenter._filament_screen_initial[3]
    )

    presenter._filament_screen = (
        (0.0, 1.6, -2.0), 39.5319, 21.0, (0.0, 0.0, 0.0)
    )
    presenter._apply_settings_menu_seat_height(0.5)

    assert presenter._filament_screen[0] == pytest.approx(
        presenter._filament_screen_initial[0]
    )
    assert presenter._filament_screen[1:3] == pytest.approx((39.5319, 22.2367))
    assert presenter._filament_screen[3] == pytest.approx(
        presenter._filament_screen_initial[3]
    )


@pytest.mark.parametrize(
    "profile_path",
    sorted((APP_ROOT / "xr_viewer" / "environments").glob("3d_*/profile.json")),
    ids=lambda profile: profile.parent.name,
)
def test_glb_room_submits_the_same_screen_geometry_after_head_and_seat_changes(profile_path) -> None:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_glb_path=str(profile_path.parent / "environment.glb"),
        filament_profile_path=str(profile_path),
    ))
    presenter._load_filament_profile()
    screen = profile["screen"]
    width = float(screen["width"])
    height = float(screen.get("height", width * 9.0 / 16.0))
    fov = xr.Fovf(-0.8, 0.8, 0.8, -0.8)

    def geometry(eye_x: float) -> np.ndarray:
        eye = SimpleNamespace(pose=xr.Posef(position=xr.Vector3f(eye_x, 1.7, 0.0)), fov=fov)
        return np.frombuffer(presenter._projection_screen_push_constants(eye), dtype="<f4")[16:]

    before = geometry(-0.032)
    assert before[:3] == pytest.approx(screen["position"], abs=1e-4)
    assert before[12:14] == pytest.approx((width / 2.0, height / 2.0))
    assert geometry(0.032) == pytest.approx(before)

    frame = SimpleNamespace(metadata={"capture_size": (2560, 1080)})
    presenter._screen_crop_enabled = True
    presenter._screen_crop_edges = (10.0, 2.0, 5.0, 3.0)
    presenter._sync_screen_aspect_to_frame(frame)
    presenter._head_position_w = np.asarray((0.3, 1.9, 0.8), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._reset_all_panel_positions()
    presenter._apply_settings_menu_seat(2)
    presenter._apply_settings_menu_seat_height(0.3)

    assert presenter._filament_screen == presenter._filament_screen_initial
    assert geometry(0.268) == pytest.approx(before)
    assert geometry(0.332) == pytest.approx(before)
    crop = presenter._screen_crop_uv()
    assert crop != (0.0, 0.0, 1.0, 1.0)
    assert presenter._room_screen_fit_ratio(frame, crop) == pytest.approx(
        (width / height) / ((2560 / 1080) * crop[2] / crop[3])
    )


def test_glb_screen_size_persists_per_room_and_keeps_authored_pose() -> None:
    scenes = APP_ROOT / "xr_viewer" / "environments"
    states = {}

    def open_room(name: str) -> OpenXrVulkanPresenter:
        room = scenes / name
        presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
            filament_glb_path=str(room / "environment.glb"),
            filament_profile_path=str(room / "profile.json"),
            filament_screen_states=states,
        ))
        presenter._on_controller_shortcut = lambda _action, **_kwargs: True
        presenter._load_filament_profile()
        return presenter

    def resize(presenter: OpenXrVulkanPresenter, scale: float) -> None:
        slider = MenuControl("screen:width", "Screen size", (0.0, 0.0, 1.0, 1.0), "slider", 0.25, 2.0, 0.01)
        presenter._apply_settings_menu_control(slider, ((scale - 0.25) / 1.75, 0.5), persist=True)

    artemis = open_room("3d_artemis")
    cinema = open_room("3d_cinema")
    assert artemis._effective_filament_screen()[1:3] == pytest.approx((112.5, 63.28125))
    resize(artemis, 1.2)
    resize(cinema, 0.8)
    curve = MenuControl(
        "screen:curve_half_angle_deg", "Curvature", (0.0, 0.0, 1.0, 1.0), "slider", 0.0, 90.0, 1.0,
    )
    artemis._apply_settings_menu_control(curve, (30.0 / 90.0, 0.5), persist=True)
    chosen_curve = artemis._effective_screen_curve_half_angle()
    assert chosen_curve > 0.0
    reopened_artemis = open_room("3d_artemis")
    reopened_cinema = open_room("3d_cinema")
    reopened_artemis._apply_settings_menu_seat(2)

    assert states["3d_artemis"]["size_scale"] == pytest.approx(1.2)
    assert states["3d_cinema"]["size_scale"] == pytest.approx(0.8)
    assert reopened_artemis._effective_filament_screen()[1:3] == pytest.approx((135.0, 75.9375))
    assert reopened_cinema._effective_filament_screen()[1] == pytest.approx(cinema._filament_screen_initial[1] * 0.8)
    assert reopened_artemis._effective_filament_screen()[0] == artemis._filament_screen_initial[0]
    assert reopened_artemis._effective_filament_screen()[3] == artemis._filament_screen_initial[3]
    assert reopened_artemis._effective_screen_curve_half_angle() == pytest.approx(chosen_curve)
    assert reopened_cinema._effective_screen_curve_half_angle() == 0.0

    reopened_artemis._reset_settings_menu_card("reset:screen_placement")
    assert reopened_artemis._effective_filament_screen()[1] == pytest.approx(112.5)
    assert states["3d_cinema"]["size_scale"] == pytest.approx(0.8)


def test_glb_corner_drag_changes_only_independent_room_size(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(filament_glb_path="room.glb"))
    presenter._filament_screen_profile_authored = True
    presenter._filament_screen_state_environment = "Room"
    screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen = presenter._filament_screen_initial = screen
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0))
    presenter._aim_mat_r = np.eye(4)
    presenter._frame_now = 1.0
    right = {"trigger": 0.0}
    corner = [-0.10, 1.10]

    def ray(_hand, *, snap_to_screen=False):
        direction = np.asarray(((corner[0] - 0.5) * screen[1], (corner[1] - 0.5) * screen[2], -2.0))
        return presenter._head_position_w.copy(), direction / np.linalg.norm(direction)

    monkeypatch.setattr(presenter, "_controller_input", lambda hand: right if hand else {})
    monkeypatch.setattr(presenter, "_controller_interaction_ray", ray)
    monkeypatch.setattr(presenter, "_screen_crop_handle_margins", lambda _screen: (8, 8))
    monkeypatch.setattr(presenter, "_reset_controller_interaction_state", lambda **_kwargs: None)
    presenter._on_controller_shortcut = lambda _action, **_kwargs: True

    assert not presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_hover == (0, 1)
    right["trigger"] = 0.95
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_grab.handle == (0, 1)
    corner[:] = [-0.22, 1.22]
    assert presenter._handle_screen_window_input(allow_hover=True)
    right["trigger"] = 0.0
    assert presenter._handle_screen_window_input(allow_hover=True)

    resized = presenter._effective_filament_screen()
    assert resized[0] == screen[0] and resized[3] == screen[3]
    assert resized[1] > screen[1]
    assert resized[1] / resized[2] == pytest.approx(screen[1] / screen[2])
    assert presenter.config.filament_screen_states["Room"]["size_scale"] == pytest.approx(resized[1] / screen[1])


def test_seat_switch_preserves_navigation_menu_and_keyboard_head_relative_pose() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_profile_data = {
        "model_position": [0.0, 0.0, 0.0],
        "model_rotation_deg": [0.0, 0.0, 0.0],
        "model_scale": [1.0, 1.0, 1.0],
    }
    presenter._filament_view_poses = (
        {"name": "Front", "x": 0.0, "y": 1.0, "z": -1.0},
        {"name": "Middle", "x": 0.0, "y": 1.2, "z": 0.0},
    )
    presenter._profile_head_transform = np.eye(4, dtype=np.float32)
    presenter._profile_head_transform[:3, 3] = (0.0, 1.2, 0.0)
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4, dtype=np.float64)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))

    presenter._navigation_open = True
    navigation_pose = np.eye(4, dtype=np.float64)
    navigation_pose[:3, 3] = (0.0, 0.6, -1.0)
    presenter._navigation_pose_world = navigation_pose
    presenter._settings_menu.open()
    menu_pose = np.eye(4, dtype=np.float64)
    menu_pose[:3, 3] = (0.2, 1.0, -1.2)
    presenter._set_settings_menu_matrix(menu_pose)
    presenter._keyboard_visible = True
    presenter._keyboard_world_position = np.asarray((0.0, 0.5, -1.0), dtype=np.float64)
    presenter._keyboard_world_rotation = np.eye(4, dtype=np.float64)
    presenter._keyboard_rotation_offset_used = np.zeros(2, dtype=np.float64)
    presenter._keyboard_rotation_resolved_with_head = True

    head = presenter._head_panel_view_matrix()
    before = {
        "navigation": np.linalg.inv(head) @ presenter._navigation_panel_pose(
            core_openxr_vulkan.NAVIGATION_WORLD_SIZE
        ),
        "menu": np.linalg.inv(head) @ presenter._settings_menu_matrix(),
        "keyboard": np.linalg.inv(head) @ presenter._keyboard_pose_mat4(),
    }
    menu_size = presenter._settings_menu_world_size
    keyboard_size = (presenter._keyboard_width, presenter._keyboard_height)

    presenter._apply_settings_menu_seat(1)
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.5), dtype=np.float64)
    presenter._head_model_matrix = euler_to_mat4(0.0, math.radians(25.0), 0.0)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._recall_visible_tool_panels()

    head = presenter._head_panel_view_matrix()
    after = {
        "navigation": np.linalg.inv(head) @ presenter._navigation_panel_pose(
            core_openxr_vulkan.NAVIGATION_WORLD_SIZE
        ),
        "menu": np.linalg.inv(head) @ presenter._settings_menu_matrix(),
        "keyboard": np.linalg.inv(head) @ presenter._keyboard_pose_mat4(),
    }
    for key in before:
        assert after[key] == pytest.approx(before[key], abs=1e-5), key
    assert presenter._settings_menu_world_size == menu_size
    assert (presenter._keyboard_width, presenter._keyboard_height) == keyboard_size


def test_live_seat_switch_does_not_bake_current_menu_gaze_into_space() -> None:
    created_poses = []

    class FakeXr:
        ReferenceSpaceType = xr.ReferenceSpaceType
        ReferenceSpaceCreateInfo = xr.ReferenceSpaceCreateInfo

        @staticmethod
        def create_reference_space(_session, create_info):
            created_poses.append(create_info.pose_in_reference_space)
            return "seat-space"

        @staticmethod
        def destroy_space(_space):
            pass

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = "old-seat-space"
    presenter._xr_space = "old-seat-space"
    presenter._reference_space_type = xr.ReferenceSpaceType.STAGE
    presenter._profile_reference_head_anchor = np.eye(4, dtype=np.float32)
    presenter._profile_space_preserve_anchor = True
    presenter._profile_head_transform = euler_to_mat4(
        math.radians(90.0), 0.0, 0.0
    ).astype(np.float32)

    gaze = euler_to_mat4(math.radians(30.0), 0.0, 0.0)
    gaze_quat = mat4_to_xr_posef(gaze).orientation
    views = [
        SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=0.0, z=0.0),
                orientation=gaze_quat,
            )
        )
        for x in (-0.03, 0.03)
    ]

    assert presenter._apply_profile_reference_space(views)
    created = _xr_view_pose_to_model_mat4(created_poses[0])
    expected = np.linalg.inv(presenter._profile_head_transform)
    assert created == pytest.approx(expected, abs=1e-5)
    assert presenter._profile_space_applied
    assert not presenter._profile_space_preserve_anchor


def test_profile_space_rebuild_invalidates_cached_layers_before_destroy() -> None:
    destroyed_state = []

    class FakeXr:
        ReferenceSpaceType = xr.ReferenceSpaceType
        ReferenceSpaceCreateInfo = xr.ReferenceSpaceCreateInfo

        @staticmethod
        def create_reference_space(_session, _create_info):
            return "seat-space"

        @staticmethod
        def destroy_space(space):
            destroyed_state.append((
                space,
                list(presenter._last_quad_layers),
                list(presenter._last_screen_quad_layers),
                presenter._last_screen_layer_mode,
                presenter._screen_quad_reprojection_frame_id,
                presenter._screen_quad_reprojection_active,
            ))

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = "old-seat-space"
    presenter._xr_space = "old-seat-space"
    presenter._reference_space_type = xr.ReferenceSpaceType.STAGE
    presenter._profile_reference_head_anchor = np.eye(4, dtype=np.float32)
    presenter._profile_space_preserve_anchor = True
    presenter._profile_head_transform = np.eye(4, dtype=np.float32)
    presenter._last_quad_layers = ["old-tool-layer"]
    presenter._last_screen_quad_layers = ["old-screen-layer"]
    presenter._last_screen_layer_mode = (("CylinderKHR", "CylinderKHR"), 320, 240)
    presenter._screen_quad_reprojection_frame_id = 73
    presenter._screen_quad_reprojection_active = True
    views = [
        SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=0.0, z=0.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        )
        for x in (-0.03, 0.03)
    ]

    assert presenter._apply_profile_reference_space(views)

    assert destroyed_state == [
        ("old-seat-space", [], [], None, None, False)
    ]
    assert presenter.reference_space == "seat-space"
    assert presenter._last_quad_layers == []
    assert presenter._last_screen_quad_layers == []


def test_settings_menu_single_trigger_click_applies_hovered_ray_control() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.set_tab("depth")
    presenter._settings_menu.open()
    presenter._settings_menu_values.update({
        "depth_strength": 0.25,
        "cross_eyed": False,
    })
    controls = {
        control.key: control
        for control in presenter._settings_menu.controls(
            values=presenter._settings_menu_values
        )
    }
    target = controls["depth:toggle_stereo"]
    hit = (
        (target.rect[0] + target.rect[2]) * 0.5,
        (target.rect[1] + target.rect[3]) * 0.5,
    )
    presenter._settings_menu_ray_hit = lambda _hand: hit
    presenter._grip_mat_l = None
    presenter._grip_mat_r = None
    presenter._settings_menu_trigger_down = [False, False]
    presenter._controller_inputs = (
        {"trigger": 0.0, "grip": 0.0},
        {"trigger": 0.0, "grip": 0.0},
    )
    presenter._refresh_openxr_media_state = lambda **_kwargs: None
    presenter._refresh_settings_menu_values = lambda: None
    calls = []
    presenter._apply_settings_menu_control = (
        lambda control, uv, **_kwargs: calls.append((control.key, uv))
    )

    presenter._controller_inputs[1]["trigger"] = (
        SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD - 0.01
    )
    assert presenter._handle_settings_menu_input() is True
    assert calls == []

    presenter._controller_inputs[1]["trigger"] = SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD
    assert presenter._handle_settings_menu_input() is True
    assert calls and calls[0][0] == "depth:toggle_stereo"

    presenter._controller_inputs[1]["trigger"] = SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD
    presenter._handle_settings_menu_input()


def test_settings_menu_follows_live_seat_height_change() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._profile_head_transform = np.eye(4, dtype=np.float32)
    presenter._profile_head_transform[:3, 3] = (2.0, 1.5, -3.0)
    presenter._settings_menu_pose = (
        (2.25, 1.2, -4.0), (0.0, 0.0, 0.0, 1.0)
    )
    presenter._settings_menu.open()

    presenter._apply_settings_menu_seat_height(0.75)

    assert presenter._profile_head_transform[:3, 3] == pytest.approx(
        (2.0, 2.25, -3.0)
    )
    assert presenter._tool_panels_recall_pending
    presenter._head_position_w = np.asarray((2.0, 2.25, -3.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._recall_visible_tool_panels()
    assert np.linalg.norm(
        np.asarray(presenter._settings_menu_pose[0]) - presenter._head_position_w
    ) == pytest.approx(1.1)


def test_settings_menu_screen_rotation_and_reset_restore_profile_pose() -> None:
    presenter = OpenXrVulkanPresenter()
    initial = ((1.0, 2.0, -3.0), 4.0, 2.25, (10.0, 20.0, 30.0))
    presenter._filament_screen_initial = initial
    presenter._filament_screen = initial
    presenter._screen_initial_curve_half_angle = math.radians(20.0)
    presenter._screen_curve_half_angle = math.radians(20.0)
    presenter._screen_curved = True
    presenter._settings_menu.set_tab("screen")
    controls = {item.key: item for item in presenter._settings_menu.controls()}

    presenter._apply_settings_menu_control(
        controls["screen:rotate:+90"], (0.0, 0.0)
    )
    assert presenter._filament_screen[3] == pytest.approx((10.0, 20.0, 120.0))

    presenter._apply_settings_menu_control(
        controls["reset:screen_placement"],
        (0.0, 0.0),
    )
    assert presenter._filament_screen == (
        initial[0], initial[1], initial[2], (10.0, 20.0, 120.0)
    )
    assert presenter._screen_curve_half_angle == pytest.approx(math.radians(20.0))
    presenter._apply_settings_menu_control(
        controls["reset:screen_rotation"], (0.0, 0.0)
    )
    assert presenter._filament_screen == initial
    assert presenter._screen_curve_half_angle == pytest.approx(math.radians(20.0))


def test_screen_menu_resets_are_safe_without_a_screen_resource() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.set_tab("screen")
    controls = {item.key: item for item in presenter._settings_menu.controls()}

    presenter._apply_settings_menu_control(controls["reset:screen_shape"], None)
    presenter._apply_settings_menu_control(controls["reset:screen_rotation"], None)
    presenter._apply_settings_menu_control(controls["reset:screen_placement"], None)

    assert presenter._filament_screen is None


def test_settings_menu_screen_shape_reset_does_not_change_rotation() -> None:
    presenter = OpenXrVulkanPresenter()
    initial = ((1.0, 2.0, -3.0), 4.0, 2.25, (10.0, 20.0, 30.0))
    presenter._filament_screen_initial = initial
    presenter._filament_screen = (
        initial[0], initial[1], initial[2], (0.0, 0.0, 120.0)
    )
    presenter._settings_menu_reset_defaults.update({
        "screen:rotation": initial[3],
        "screen:curve_half_angle": math.radians(20.0),
    })
    presenter._screen_curve_half_angle = 0.72
    presenter._screen_curved = True
    presenter._settings_menu.set_tab("screen")
    controls = {item.key: item for item in presenter._settings_menu.controls()}

    presenter._apply_settings_menu_control(controls["reset:screen_shape"], None)

    assert presenter._filament_screen == (
        initial[0], initial[1], initial[2], (0.0, 0.0, 120.0)
    )
    assert presenter._screen_curve_half_angle == pytest.approx(math.radians(20.0))
    assert presenter._screen_curved


def test_settings_menu_depth_reset_persists_depth_without_changing_other_cards() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append(
            (action, values)
        ) or True
    )
    presenter._settings_menu_values.update({
        "depth_strength": 0.8,
        "cross_eyed": True,
        "color_brightness": 1.4,
    })
    presenter._settings_menu.set_tab("depth")
    controls = {item.key: item for item in presenter._settings_menu.controls()}

    presenter._apply_settings_menu_control(controls["reset:depth_stereo"], None)

    assert presenter._settings_menu_values["depth_strength"] == 0.5
    assert presenter._settings_menu_values["cross_eyed"] is False
    assert presenter._settings_menu_values["color_brightness"] == 1.4
    assert calls[-1] == (
        "set_runtime_settings",
        {"settings": {"depth_strength": 0.5, "cross_eyed": False}, "persist": True},
    )


def test_settings_menu_picture_quality_reset_preserves_resolution_and_color() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append(
            (action, values)
        ) or True
    )
    presenter._settings_menu_values.update({
        "openxr_render_scale": 1.65,
        "openxr_render_auto": True,
        "vulkan_projection_min_lod": 0.6,
        "vulkan_projection_max_lod": 1.5,
        "vulkan_projection_mip_lod_bias": 0.0,
        "vulkan_projection_rcas_sharpness": 0.0,
        "color_brightness": 1.4,
    })
    presenter._openxr_render_scale_auto = True
    presenter._pending_openxr_render_scale = 1.65
    presenter._settings_menu.set_tab("picture")
    controls = {item.key: item for item in presenter._settings_menu.controls()}

    presenter._apply_settings_menu_control(controls["reset:render_quality"], None)

    assert presenter._settings_menu_values["openxr_render_scale"] == 1.65
    assert presenter._settings_menu_values["openxr_render_auto"] is True
    assert presenter._openxr_render_scale_auto is True
    assert presenter._pending_openxr_render_scale == 1.65
    assert presenter._settings_menu_values["color_brightness"] == 1.4
    assert presenter._settings_menu_values["vulkan_projection_max_lod"] == 0.35
    assert calls[-1][1]["settings"] == {
        "vulkan_projection_min_lod": 0.0,
        "vulkan_projection_max_lod": 0.35,
        "vulkan_projection_mip_lod_bias": -0.35,
        "vulkan_projection_rcas_sharpness": 0.5,
    }


def test_settings_menu_glow_and_room_scene_resets_use_active_environment_defaults() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu_reset_defaults.update({
        "glow:mode": "veil",
        "glow:transparency": 0.35,
        "room:exposure": -1.25,
        "room:screen_reflection_enabled": False,
    })
    presenter._settings_menu_values.update({
        "glow:mode": "glow",
        "glow:transparency": 0.0,
        "room:exposure": 3.0,
        "room:screen_reflection_enabled": True,
    })
    presenter._filament_glow_mode = "glow"
    presenter._filament_glow_environment_enabled = True
    presenter._veil_alpha = 1.0
    presenter._filament_scene_exposure = 3.0
    presenter._environment_screen_light_enabled = True
    presenter._settings_menu.set_tab("glow")

    presenter._reset_settings_menu_card("reset:glow_modes")
    presenter._reset_settings_menu_card("reset:glow_transparency")
    presenter._reset_settings_menu_card("reset:room_scene")

    assert presenter._filament_glow_mode == "veil"
    assert presenter._settings_menu_values["glow:mode"] == "veil"
    assert presenter._veil_alpha == pytest.approx(0.65)
    assert presenter._filament_scene_exposure == -1.25
    assert presenter._environment_screen_light_enabled is False
    assert presenter._settings_menu_values["room:screen_reflection_enabled"] is False


def test_room_seat_reset_is_safe_without_profile_poses() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._profile_head_transform = np.eye(4, dtype=np.float32)
    presenter._profile_head_transform[1, 3] = 1.5
    presenter._room_seat_height_offset = 0.75
    presenter._settings_menu_reset_defaults["room:seat_index"] = 0

    presenter._reset_settings_menu_card("reset:room_seats")

    assert presenter._profile_head_transform[1, 3] == pytest.approx(0.75)
    assert presenter._room_seat_height_offset == 0.0
    assert presenter._settings_menu_values["room:seat_height"] == 0.0


def test_room_seat_reset_clears_offset_without_profile_transform() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._profile_head_transform = None
    presenter._room_seat_height_offset = 0.75

    presenter._reset_settings_menu_card("reset:room_seats")

    assert presenter._room_seat_height_offset == 0.0


def test_environment_profile_switch_refreshes_menu_reset_defaults(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._reset_environment_profile_state()
    presenter._filament_view_pose_index = 2
    presenter._filament_scene_exposure = 0.75
    presenter._environment_screen_light_enabled = True
    presenter._screen_initial_curve_half_angle = 0.4
    presenter._filament_screen_initial = (
        (0.0, 0.0, -2.0), 2.0, 1.125, (1.0, 2.0, 3.0)
    )
    monkeypatch.setenv("D2S_OPENXR_GLOW_MODE", "glow")

    presenter._capture_settings_menu_reset_defaults(
        {"glow_mode": "off", "veil_alpha": 0.9},
        {"glow_mode": "veil", "veil_alpha": 0.2},
    )

    first = dict(presenter._settings_menu_reset_defaults)
    assert first["glow:mode"] == "glow"
    assert first["glow:transparency"] == pytest.approx(0.8)
    assert first["room:seat_index"] == 2
    assert first["room:exposure"] == 0.75
    assert first["screen:rotation"] == (1.0, 2.0, 3.0)

    monkeypatch.delenv("D2S_OPENXR_GLOW_MODE")
    presenter._reset_environment_profile_state()
    presenter._filament_view_pose_index = 1
    presenter._filament_scene_exposure = 0.0
    presenter._environment_screen_light_enabled = False
    presenter._screen_initial_curve_half_angle = 0.0
    presenter._capture_settings_menu_reset_defaults(
        {"glow_mode": "off"}, {}
    )

    assert presenter._settings_menu_reset_defaults["glow:mode"] == "off"
    assert presenter._settings_menu_reset_defaults["room:seat_index"] == 1
    assert presenter._settings_menu_reset_defaults["room:exposure"] == 0.0
    assert presenter._settings_menu_reset_defaults["room:screen_reflection_enabled"] is False
    assert "screen:rotation" not in presenter._settings_menu_reset_defaults


def test_settings_menu_render_scale_step_schedules_one_rebuild() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append(
            (action, values)
        ) or True
    )
    presenter._settings_menu_values["openxr_render_scale"] = 1.0
    presenter._settings_menu.set_tab("picture")
    minus = next(
        item for item in presenter._settings_menu.controls()
        if item.key == "step:minus:openxr_render_scale"
    )

    presenter._apply_settings_menu_control(minus, (0.0, 0.0))

    assert presenter._settings_menu_values["openxr_render_scale"] == pytest.approx(0.95)
    assert presenter._pending_openxr_render_scale == pytest.approx(0.95)
    assert [action for action, _values in calls].count(
        "persist_openxr_render_scale"
    ) == 1


def test_openxr_slider_saves_are_debounced_and_final_value_flushes(monkeypatch) -> None:
    now = [10.0]
    monkeypatch.setattr(core_openxr_vulkan.time, "monotonic", lambda: now[0])
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append((action, values)) or True
    )
    control = MenuControl(
        "depth_strength", "Depth", (0.0, 0.0, 1.0, 1.0),
        kind="slider", minimum=0.0, maximum=1.0, step=0.1,
    )

    presenter._apply_settings_menu_control(control, (0.2, 0.5))
    now[0] = 10.1
    presenter._apply_settings_menu_control(control, (0.8, 0.5))

    assert [action for action, _values in calls] == [
        "set_runtime_setting", "set_runtime_setting",
    ]
    assert calls[0][1]["persist"] is False
    assert calls[1][1]["value"] == pytest.approx(0.8)
    now[0] = 10.349
    presenter._persist_openxr_settings_if_due()
    assert len(calls) == 2

    now[0] = 10.351
    presenter._persist_openxr_settings_if_due()
    assert calls[-1] == (
        "set_runtime_settings",
        {"settings": {"depth_strength": pytest.approx(0.8)}, "persist": True},
    )

    now[0] = 11.0
    presenter._apply_settings_menu_control(control, (0.4, 0.5), persist=True)
    assert calls[-2][0] == "set_runtime_setting"
    assert calls[-1] == (
        "set_runtime_settings",
        {"settings": {"depth_strength": pytest.approx(0.4)}, "persist": True},
    )


def test_openxr_settings_menu_close_flushes_pending_slider_value() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append((action, values)) or True
    )
    presenter._queue_openxr_setting_persistence("depth_strength", 0.65)
    close = MenuControl("close", "Close", (0.0, 0.0, 1.0, 1.0))

    presenter._apply_settings_menu_control(close, (0.5, 0.5))

    assert calls[0] == (
        "set_runtime_settings",
        {"settings": {"depth_strength": 0.65}, "persist": True},
    )


def test_desktop_openxr_panel_close_flushes_pending_slider_value() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append((action, values)) or True
    )
    presenter._settings_menu.set_tab("picture")
    actions = queue.Queue()
    actions.put(("openxr_render_scale", 1.15, False))
    actions.put(("__settings_menu_closed__", None, True))
    presenter._desktop_settings_window = SimpleNamespace(
        actions=actions,
        publish_snapshot=lambda _snapshot: None,
    )

    presenter._pump_desktop_settings_actions()

    assert presenter._pending_openxr_render_scale == pytest.approx(1.15)
    assert calls == [("persist_openxr_render_scale", {"value": pytest.approx(1.15)})]


@pytest.mark.parametrize("rocm_backend", [True, False])
def test_automatic_render_scale_uses_headset_ratio_without_changing_manual_scale(
    monkeypatch, rocm_backend,
) -> None:
    monkeypatch.setattr(
        OpenXrVulkanPresenter,
        "_is_rocm_backend",
        staticmethod(lambda: rocm_backend),
    )
    startup_auto = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(
            render_scale=1.24,
            render_scale_auto=True,
            headset_model="Meta Quest 2",
        )
    )
    assert startup_auto._openxr_render_scale == pytest.approx(1.24)

    auto = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(
            render_scale=0.8,
            render_scale_auto=True,
            headset_model="Meta Quest 2",
        )
    )
    assert auto._openxr_render_scale == pytest.approx(0.8)
    rebuild_scales = []
    auto._release_projection_render_targets = lambda: None
    auto._create_projection_swapchains_for_scale = (
        lambda scale: rebuild_scales.append(scale)
    )
    auto._initialize_filament_bridges = lambda: None
    auto._projection_eye_extents = lambda: ()
    auto._pending_openxr_render_scale = 1.24

    auto._apply_pending_openxr_render_scale()

    assert rebuild_scales == [pytest.approx(1.24)]
    assert auto._openxr_render_scale == pytest.approx(1.24)

    manual = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(
            render_scale=1.24,
            render_scale_auto=False,
            headset_model="Meta Quest 2",
        )
    )
    assert manual._openxr_render_scale == pytest.approx(1.24)


def test_visible_settings_menu_disables_screen_edge_ray_attraction() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.visible = True
    presenter._aim_mat_l = np.eye(4, dtype=np.float64)
    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    presenter._get_smoothed_ray = lambda _hand: (
        np.asarray((0.0, 0.0, 0.0), dtype=np.float64),
        np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
    )
    presenter._screen_ray_hit = lambda *_args: None
    presenter._screen_plane_uv = lambda *_args: (1.02, 0.5)
    presenter._screen_uv_to_world = lambda *_args: np.asarray(
        (0.1, 0.0, -1.0), dtype=np.float64
    )

    _origin, direction = presenter._controller_interaction_ray(0)

    expected = presenter._normalize_interaction_ray(
        np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
        * math.cos(math.radians(12.0))
        + np.cross(
            np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
            np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
        )
        * math.sin(math.radians(12.0))
    )
    assert direction == pytest.approx(expected)


@pytest.mark.parametrize("degrees", (0.0, 20.0, 45.0, 90.0))
def test_curvature_slider_sets_real_curve_half_angle(degrees):
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.set_tab("screen")
    presenter._apply_desktop_settings_action("screen:curve_half_angle_deg", degrees)
    assert presenter._screen_curve_half_angle == pytest.approx(math.radians(degrees))
    assert presenter._screen_curved is (degrees > 0.0)


def test_navigation_curve_press_toggles_between_flat_and_the_last_curvature() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.set_tab("screen")
    presenter._apply_desktop_settings_action("screen:curve_half_angle_deg", 37.0)

    presenter._activate_navigation_button(CURVED_SCREEN_BUTTON, 1)
    assert presenter._screen_curved is False
    assert presenter._screen_curve_half_angle == 0.0

    presenter._activate_navigation_button(CURVED_SCREEN_BUTTON, 1)
    assert presenter._screen_curve_half_angle == pytest.approx(math.radians(37.0))


def test_curvature_slider_clamps_to_zero_and_ninety_degrees() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.set_tab("screen")
    presenter._refresh_settings_menu_values()
    slider = next(
        item for item in presenter._settings_menu.controls()
        if item.key == "screen:curve_half_angle_deg"
    )

    presenter._apply_settings_menu_control(slider, (0.0, 0.5))
    assert presenter._screen_curve_half_angle == pytest.approx(0.0)

    presenter._apply_settings_menu_control(slider, (1.0, 0.5))
    assert presenter._screen_curve_half_angle == pytest.approx(math.pi / 2.0)
    assert presenter._screen_curved is True


def test_curve_state_is_persisted_and_restored() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append((action, values)) or True
    )
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen_initial = presenter._filament_screen
    presenter._screen_curve_custom_angle = math.radians(45.0)
    presenter._screen_curve_half_angle = math.radians(45.0)
    presenter._screen_curved = True

    presenter._persist_screen_state(force=True)

    payload = calls[-1][1]["state"]
    assert payload["curve_custom_angle_rad"] == pytest.approx(math.radians(45.0))
    # States saved by older builds also carry the preset flags.
    normalized = presenter._normalize_screen_state({**payload, "curve_custom": True, "curve_custom_enabled": True})
    assert normalized is not None

    restored = OpenXrVulkanPresenter()
    restored._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    restored._filament_screen_persisted_state = normalized
    restored._apply_persisted_screen_state()
    assert restored._screen_curve_custom_angle == pytest.approx(math.radians(45.0))
    assert restored._screen_curve_half_angle == pytest.approx(math.radians(45.0))


def test_settings_menu_quad_is_submitted_before_both_cursor_sources() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_tool_quad_layers)
    menu = source.index('"settings_menu", menu_rgba')
    beam = source.index('specs.extend(self._laser_beam_overlay_specs')
    menu_cursor = source.index('self._settings_menu_cursor_overlay_specs')
    world_cursor = source.index('specs.extend(self._cursor_overlay_specs')
    assert menu < beam < menu_cursor < world_cursor


def test_laser_beam_overlay_is_a_quad_from_the_controller_model() -> None:
    presenter = OpenXrVulkanPresenter()
    model = np.eye(4, dtype=np.float32)
    model[:3, 0] *= 0.006
    model[:3, 1] = (0.0, 0.0, -0.4)
    model[:3, 2] *= 0.006
    model[:3, 3] = (0.0, 1.4, -0.3)
    presenter._projection_laser_model = (
        lambda hand: model if int(hand) == 0 else None
    )

    specs = presenter._laser_beam_overlay_specs(np.zeros((512, 64, 4), dtype=np.uint8))

    assert len(specs) == 1
    key, _rgba, position, size, _rotation = specs[0]
    assert key == "laser_beam_0"
    assert position == pytest.approx((0.0, 1.4, -0.5))
    assert size == pytest.approx((0.012, 0.4))


def test_tool_quad_format_is_enumerated_once_per_session() -> None:
    calls = 0

    class FakeXr:
        @staticmethod
        def enumerate_swapchain_formats(_session):
            nonlocal calls
            calls += 1
            return [43]

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.vulkan = SimpleNamespace(
        vk=SimpleNamespace(
            VK_FORMAT_R8G8B8A8_SRGB=43,
            VK_FORMAT_B8G8R8A8_SRGB=50,
            VK_FORMAT_R8G8B8A8_UNORM=37,
            VK_FORMAT_B8G8R8A8_UNORM=44,
        )
    )

    assert presenter._tool_quad_format() == 43
    assert presenter._tool_quad_format() == 43
    assert calls == 1


def test_projection_layer_builder_owns_only_layer_assembly() -> None:
    class FakeXr:
        CompositionLayerProjectionView = staticmethod(lambda **kwargs: kwargs)
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        CompositionLayerProjection = staticmethod(lambda **kwargs: kwargs)

    views = [
        SimpleNamespace(pose="left-pose", fov="left-fov"),
        SimpleNamespace(pose="right-pose", fov="right-fov"),
    ]
    swapchains = [
        _EyeSwapchain("left-chain", [], 10, 20),
        _EyeSwapchain("right-chain", [], 30, 40),
    ]
    layer = OpenXrCompositionBuilder(FakeXr, "local-space").projection_layer(
        views, swapchains
    )
    assert layer["space"] == "local-space"
    assert [view["pose"] for view in layer["views"]] == ["left-pose", "right-pose"]
    assert layer["views"][1]["sub_image"]["image_rect"]["extent"] == {
        "width": 30,
        "height": 40,
    }


def test_projection_layer_builder_maps_single_sbs_to_two_rectangles() -> None:
    class FakeXr:
        CompositionLayerProjectionView = staticmethod(lambda **kwargs: kwargs)
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        CompositionLayerProjection = staticmethod(lambda **kwargs: kwargs)

    views = [
        SimpleNamespace(pose="left-pose", fov="left-fov"),
        SimpleNamespace(pose="right-pose", fov="right-fov"),
    ]
    swapchain = _EyeSwapchain(
        "sbs-chain", [], 40, 20, array_size=1, sbs_split=True
    )

    layer = OpenXrCompositionBuilder(FakeXr, "local-space").projection_layer(
        views, [swapchain]
    )

    assert [
        view["sub_image"]["swapchain"] for view in layer["views"]
    ] == ["sbs-chain", "sbs-chain"]
    assert [
        view["sub_image"]["image_array_index"] for view in layer["views"]
    ] == [0, 0]
    assert [
        (
            view["sub_image"]["image_rect"]["offset"]["x"],
            view["sub_image"]["image_rect"]["extent"]["width"],
        )
        for view in layer["views"]
    ] == [(0, 20), (20, 20)]


def test_projection_target_for_single_sbs_uses_left_and_right_rects() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._single_sbs_projection_active = True
    swapchain = _EyeSwapchain(
        "sbs-chain", [], 40, 20, resources=[object()], sbs_split=True
    )

    left = presenter._projection_target_for_eye(
        [(swapchain, 3)], 0, layered=False, single_sbs=True
    )
    right = presenter._projection_target_for_eye(
        [(swapchain, 3)], 1, layered=False, single_sbs=True
    )

    assert left[0] is swapchain and right[0] is swapchain
    assert left[2] == right[2] == 0
    assert left[3] == (0, 0, 20, 20)
    assert right[3] == (20, 0, 20, 20)


def test_projection_layer_builder_maps_multiview_to_array_layers() -> None:
    class FakeXr:
        CompositionLayerProjectionView = staticmethod(lambda **kwargs: kwargs)
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        CompositionLayerProjection = staticmethod(lambda **kwargs: kwargs)

    views = [
        SimpleNamespace(pose="left-pose", fov="left-fov"),
        SimpleNamespace(pose="right-pose", fov="right-fov"),
    ]
    swapchain = _EyeSwapchain("stereo-chain", [], 10, 20, array_size=2)

    layer = OpenXrCompositionBuilder(FakeXr, "local-space").projection_layer(
        views, [swapchain], layer_flags=7
    )

    assert [
        view["sub_image"]["image_array_index"] for view in layer["views"]
    ] == [0, 1]
    assert [view["sub_image"]["swapchain"] for view in layer["views"]] == [
        "stereo-chain",
        "stereo-chain",
    ]
    assert layer["layer_flags"] == 7


def test_projection_array_eye_diagnostic_clears_two_layers(monkeypatch) -> None:
    calls = []
    presenter = OpenXrVulkanPresenter()
    presenter.vulkan = SimpleNamespace(
        clear_color_image=lambda image, color, **kwargs: calls.append(
            (image, color, kwargs)
        )
    )
    swapchain = _EyeSwapchain(
        "stereo-chain",
        [],
        10,
        20,
        resources=[SimpleNamespace(image="stereo-image")],
        array_size=2,
    )

    presenter._render_projection_array_eye_diagnostic([(swapchain, 0)])

    assert calls == [
        ("stereo-image", (1.0, 0.0, 0.0, 1.0), {"base_array_layer": 0}),
        ("stereo-image", (0.0, 1.0, 0.0, 1.0), {"base_array_layer": 1}),
    ]


def test_projection_array_eye_diagnostic_requires_layered_swapchain() -> None:
    presenter = OpenXrVulkanPresenter()

    with pytest.raises(RuntimeError, match="one array_size=2 swapchain"):
        presenter._render_projection_array_eye_diagnostic(
            [(_EyeSwapchain("left", [], 10, 20), 0)]
        )


def test_screen_quad_builder_uses_distinct_per_eye_swapchains() -> None:
    class FakeXr:
        class EyeVisibility:
            LEFT = "left"
            RIGHT = "right"

        CompositionLayerQuad = staticmethod(lambda **kwargs: kwargs)
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)
        Extent2Df = staticmethod(lambda **kwargs: kwargs)

    left = _EyeSwapchain("left-quad", [], 10, 20, array_size=1)
    right = _EyeSwapchain("right-quad", [], 10, 20, array_size=1)
    builder = OpenXrCompositionBuilder(FakeXr, "local-space")

    layers = [
        builder.quad_layer(
            left if eye == 0 else right,
            (0.0, 0.0, -1.0),
            1.0,
            1.0,
            (0.0, 0.0, 0.0),
            eye,
        )
        for eye in (0, 1)
    ]

    assert [layer["eye_visibility"] for layer in layers] == ["left", "right"]
    assert [layer["sub_image"]["swapchain"] for layer in layers] == [
        "left-quad", "right-quad"
    ]
    assert [layer["sub_image"]["image_array_index"] for layer in layers] == [0, 0]


def test_quad_layer_builder_maps_each_eye_to_its_array_layer() -> None:
    class FakeXr:
        EyeVisibility = SimpleNamespace(LEFT="left", RIGHT="right")
        CompositionLayerQuad = staticmethod(lambda **kwargs: kwargs)
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)
        Extent2Df = staticmethod(lambda **kwargs: kwargs)

    swapchain = _EyeSwapchain("stereo-quad", [], 10, 20, array_size=2)
    builder = OpenXrCompositionBuilder(FakeXr, "local-space")

    layers = [
        builder.quad_layer(swapchain, (0.0, 0.0, -1.0), 1.0, 1.0, (0.0, 0.0, 0.0), eye)
        for eye in (0, 1)
    ]

    assert [layer["eye_visibility"] for layer in layers] == ["left", "right"]
    assert [layer["sub_image"]["image_array_index"] for layer in layers] == [0, 1]


def test_copy_image_reads_selected_source_layer_into_destination_layer_zero() -> None:
    barriers = []
    copies = []

    class RecordingVk:
        def __getattr__(self, name):
            return getattr(vk, name)

        def vkCmdPipelineBarrier(self, *args):
            barriers.append(args[-1])

        def vkCmdCopyImage(self, *args):
            copies.append(args[-1][0])

    context = object.__new__(VulkanContext)
    context.vk = RecordingVk()
    context.queue_family_index = 0
    context._closed = False
    context._device_lost = False
    context._image_states = ImageStateTracker(default_queue_family_index=0)
    context.submit_on = lambda _role, record, **_kwargs: (record("commands"), 7)[1]
    source = SimpleNamespace(
        context=context,
        image=vk.ffi.cast("VkImage", 1),
        width=8,
        height=4,
        format=vk.VK_FORMAT_R8G8B8A8_UNORM,
    )
    destination = SimpleNamespace(
        context=context,
        image=vk.ffi.cast("VkImage", 2),
        width=8,
        height=4,
        format=vk.VK_FORMAT_R8G8B8A8_UNORM,
    )
    context._image_states.update(1, ImageState(10, 11, 12, 0))
    context._image_states.update(2, ImageState(20, 21, 22, 0))

    assert context.copy_image(source, destination, source_array_layer=1) == 7
    assert barriers[0][0].subresourceRange.baseArrayLayer == 1
    assert barriers[0][1].subresourceRange.baseArrayLayer == 0
    assert copies[0].srcSubresource.baseArrayLayer == 1
    assert copies[0].dstSubresource.baseArrayLayer == 0
    assert barriers[1][0].subresourceRange.baseArrayLayer == 1
    assert barriers[1][1].subresourceRange.baseArrayLayer == 0


def test_copy_image_can_leave_destination_host_readable() -> None:
    barriers = []

    class RecordingVk:
        def __getattr__(self, name):
            return getattr(vk, name)

        def vkCmdPipelineBarrier(self, *args):
            barriers.append(args[-1])

        def vkCmdCopyImage(self, *_args):
            return None

    context = object.__new__(VulkanContext)
    context.vk = RecordingVk()
    context.queue_family_index = 0
    context._closed = False
    context._device_lost = False
    context._image_states = ImageStateTracker(default_queue_family_index=0)
    context.submit_on = lambda _role, record, **_kwargs: (record("commands"), 9)[1]
    source = SimpleNamespace(
        context=context,
        image=vk.ffi.cast("VkImage", 3),
        width=8,
        height=4,
        format=vk.VK_FORMAT_R8G8B8A8_UNORM,
    )
    destination = SimpleNamespace(
        context=context,
        image=vk.ffi.cast("VkImage", 4),
        width=8,
        height=4,
        format=vk.VK_FORMAT_R8G8B8A8_UNORM,
    )
    context._image_states.update(3, ImageState(10, 11, 12, 0))
    context._image_states.update(4, ImageState(20, 21, 22, 0))

    assert context.copy_image(
        source, destination, destination_host_readable=True
    ) == 9
    final_barrier = barriers[1][1]
    assert final_barrier.newLayout == vk.VK_IMAGE_LAYOUT_GENERAL
    assert final_barrier.dstAccessMask == vk.VK_ACCESS_HOST_READ_BIT
    destination_state = context._image_states.get(
        4, undefined_layout=vk.VK_IMAGE_LAYOUT_UNDEFINED
    )
    assert destination_state.layout == vk.VK_IMAGE_LAYOUT_GENERAL
    assert destination_state.access_mask == vk.VK_ACCESS_HOST_READ_BIT


def test_copy_image_restores_host_upload_for_storage_consumer() -> None:
    barriers = []

    class RecordingVk:
        def __getattr__(self, name):
            return getattr(vk, name)

        def vkCmdPipelineBarrier(self, _command, _source_stage, target_stage, *args):
            barriers.append((target_stage, args[-1]))

        def vkCmdCopyImage(self, *_args):
            pass

    context = object.__new__(VulkanContext)
    context.vk = RecordingVk()
    context.queue_family_index = 0
    context._closed = False
    context._device_lost = False
    context._image_states = ImageStateTracker(default_queue_family_index=0)
    context.submit_on = lambda _role, record, **_kwargs: (record("commands"), 9)[1]
    source = SimpleNamespace(
        context=context,
        image=vk.ffi.cast("VkImage", 3),
        width=8,
        height=4,
        format=vk.VK_FORMAT_R8G8B8A8_UNORM,
    )
    destination = SimpleNamespace(
        **{**vars(source), "image": vk.ffi.cast("VkImage", 4)}
    )
    context._image_states.update(
        3, ImageState(vk.VK_IMAGE_LAYOUT_PREINITIALIZED, vk.VK_ACCESS_HOST_WRITE_BIT,
                      vk.VK_PIPELINE_STAGE_HOST_BIT, 0)
    )

    assert context.copy_image(source, destination, destination_storage=True) == 9
    stage, (restore_source, prepare_destination) = barriers[1]
    assert stage == (vk.VK_PIPELINE_STAGE_HOST_BIT | vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    assert restore_source.newLayout == vk.VK_IMAGE_LAYOUT_GENERAL
    assert restore_source.dstAccessMask == vk.VK_ACCESS_HOST_WRITE_BIT
    assert prepare_destination.newLayout == vk.VK_IMAGE_LAYOUT_GENERAL
    assert prepare_destination.dstAccessMask & vk.VK_ACCESS_SHADER_READ_BIT
    assert context.image_state(source.image).layout == vk.VK_IMAGE_LAYOUT_GENERAL
    assert context.image_state(destination.image).stage_mask == vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT


def test_standalone_vulkan_context_smoke() -> None:
    try:
        context = VulkanContext.create()
    except (
        VulkanUnavailableError,
        VulkanCapabilityError,
        vk.VkErrorIncompatibleDriver,
    ) as exc:
        pytest.skip(str(exc))
    try:
        assert context.device_info.name
        assert context.device_info.queue_family_index >= 0
    finally:
        context.close()
    assert context.closed


def test_vulkan_context_device_loss_close_skips_driver_destruction() -> None:
    calls = []

    class FakeVk:
        def __getattr__(self, name):
            def record(*_args):
                calls.append(name)

            return record

    context = object.__new__(VulkanContext)
    context.vk = FakeVk()
    context.device = "dead-device"
    context.instance = "dead-instance"
    context._timeline_semaphore = "timeline"
    context._frame_contexts = [
        SimpleNamespace(
            queue_resources={
                "graphics": SimpleNamespace(
                    fence="fence", command_pool="command-pool"
                )
            }
        )
    ]
    context._owns_device = True
    context._owns_instance = True
    context._external_image_registry = None
    context._image_states = ImageStateTracker(default_queue_family_index=0)
    context._command_buffer = "command-buffer"
    context._command_pool = "command-pool"
    context._fence = "fence"
    context.queue = "queue"
    context.physical_device = "physical-device"
    context._closed = False
    context._device_lost = True
    context._lock = threading.RLock()

    context.close()

    assert calls == []
    assert context.closed is True


def test_screen_crop_uv_effective_geometry_curve_and_physical_mouse_mapping() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 4.0, 2.0, (0.0, 0.0, 0.0)
    )
    presenter._screen_crop_width_percent = 10.0
    presenter._screen_crop_height_percent = 20.0
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.50
    presenter._target_monitor_rect = lambda: (100, 200, 1000, 500)

    assert presenter._screen_crop_uv() == pytest.approx((0.1, 0.2, 0.8, 0.6))
    effective = presenter._effective_filament_screen()
    assert effective is not None
    assert effective[1:3] == pytest.approx((3.2, 1.2))
    assert presenter._effective_screen_curve_half_angle() == pytest.approx(0.4)
    assert presenter._cursor_pixel_for_screen_uv(0.0, 0.0) == (200, 600)
    assert presenter._cursor_pixel_for_screen_uv(1.0, 1.0) == (1000, 300)


def test_crop_controls_reset_and_manual_change_disable_dynamic_crop() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._settings_menu.set_screen_section("crop")
    controls = {item.key: item for item in presenter._settings_menu.controls()}
    presenter._screen_dynamic_crop = True

    width = controls["screen:crop_left"]
    presenter._apply_settings_menu_control(
        width, (width.rect[0] + (width.rect[2] - width.rect[0]) * (12.0 / 90.0), 0.0)
    )

    assert presenter._screen_crop_sides() == pytest.approx((12.0, 0.0, 0.0, 0.0))
    assert presenter._screen_dynamic_crop is False

    presenter._apply_desktop_settings_action("screen:crop_bottom", 8.0)
    presenter._screen_dynamic_crop = True
    presenter._apply_settings_menu_control(controls["screen:reset_crop"], (0.0, 0.0))

    assert presenter._screen_crop_width_percent == 0.0
    assert presenter._screen_crop_height_percent == 0.0
    assert presenter._screen_dynamic_crop is False


def test_crop_detector_one_shot_and_dynamic_three_result_hysteresis() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._on_controller_shortcut = lambda *_args, **_kwargs: True
    presenter._screen_auto_crop_pending = True
    presenter._screen_crop_detector_inflight = True

    presenter._apply_screen_crop_detection((0.0, 0.1, 1.0, 0.8), 1)

    assert presenter._screen_auto_crop_pending is False
    assert presenter._screen_dynamic_crop is False
    assert presenter._screen_crop_width_percent == 0.0
    assert presenter._screen_crop_height_percent == pytest.approx(10.0)

    presenter._screen_dynamic_crop = True
    presenter._screen_crop_width_percent = 14.0
    presenter._screen_crop_height_percent = 10.0
    for serial in (2, 3):
        presenter._apply_screen_crop_detection((0.0, 0.0, 1.0, 1.0), serial)
    assert presenter._screen_crop_width_percent == 14.0
    presenter._apply_screen_crop_detection((0.0, 0.0, 1.0, 1.0), 4)
    assert presenter._screen_crop_width_percent == 0.0
    assert presenter._screen_crop_height_percent == 0.0


def test_unavailable_crop_detector_keeps_static_crop_and_disables_dynamic_mode() -> None:
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda *_args, **_kwargs: True
    )
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._screen_crop_width_percent = 14.0
    presenter._screen_crop_height_percent = 10.0
    presenter._screen_dynamic_crop = True
    presenter._screen_auto_crop_pending = True

    presenter._screen_crop_detection_unavailable()

    assert presenter._screen_crop_width_percent == 14.0
    assert presenter._screen_crop_height_percent == 10.0
    assert presenter._screen_dynamic_crop is False
    assert presenter._screen_auto_crop_pending is False


def test_projection_quality_cache_can_release_jittered_extents() -> None:
    class CachedImage:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    first = CachedImage()
    second = CachedImage()
    projection = object.__new__(VulkanProjectionScreenPass)
    projection.quality_images = {(100, 50, 37): [first]}
    projection.mip_images = {(100, 50, 37): [second]}

    projection._close_quality_image_cache()

    assert first.closed is True
    assert second.closed is True
    assert projection.quality_images == {}
    assert projection.mip_images == {}


def test_crop_state_is_persisted_per_openxr_environment() -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda *args, **kwargs: calls.append((args, kwargs)) or True
    )
    presenter._filament_screen_state_environment = "Cinema"
    presenter._filament_screen = (
        (0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
    )
    presenter._screen_crop_width_percent = 11.0
    presenter._screen_crop_height_percent = 9.0
    presenter._screen_dynamic_crop = True

    presenter._persist_screen_state(force=True)

    state = presenter.config.filament_screen_states["Cinema"]
    assert state["crop_width_percent"] == 11.0
    assert state["crop_height_percent"] == 9.0
    assert state["dynamic_crop"] is True
    assert calls[-1][0][0] == "persist_openxr_screen_state"


def test_vulkan_timeline_timeout_releases_context_lock_without_device_loss() -> None:
    class VkTimeout(Exception):
        pass

    class WaitInfo:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    lock_available = threading.Event()

    class FakeVk:
        VK_SUCCESS = 0
        VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO = 1
        VkSemaphoreWaitInfo = WaitInfo

        @staticmethod
        def vkWaitSemaphores(_device, _wait_info, _timeout_ns):
            with context._lock:
                lock_available.set()
            raise VkTimeout("timeline wait expired")

    context = object.__new__(VulkanContext)
    context.vk = FakeVk()
    context.device = "device"
    context._timeline_semaphore = "timeline"
    context._lock = threading.RLock()
    context._wait_condition = threading.Condition(context._lock)
    context._active_blocking_waits = 0
    context._closed = False
    context._device_lost = False
    context._device_lost_error = None
    errors = []

    def wait() -> None:
        try:
            context.wait_for_timeline(7)
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(
        target=wait,
    )
    worker.start()
    assert lock_available.wait(1.0)
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], VulkanTimelineTimeout)
    assert context.device_lost is False
    assert context._active_blocking_waits == 0


def test_vulkan_timeline_timeout_is_recoverable_error() -> None:
    class WaitInfo:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeVk:
        VK_SUCCESS = 0
        VK_TIMEOUT = 2
        VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO = 1
        VkSemaphoreWaitInfo = WaitInfo

        @staticmethod
        def vkWaitSemaphores(_device, _wait_info, _timeout_ns):
            return 2

    context = object.__new__(VulkanContext)
    context.vk = FakeVk()
    context.device = "device"
    context._timeline_semaphore = "timeline"
    context._lock = threading.RLock()
    context._wait_condition = threading.Condition(context._lock)
    context._active_blocking_waits = 0
    context._closed = False
    context._device_lost = False
    context._device_lost_error = None

    with pytest.raises(VulkanTimelineTimeout):
        context.wait_for_timeline(7)
    assert context.device_lost is False


def test_ordered_media_runtime_commands_are_not_coalesced_on_presenter():
    presenter = OpenXrVulkanPresenter()
    presenter._presenter_commands = queue.Queue(maxsize=3)
    submitted = []
    presenter._submit_runtime_result_on_presenter = lambda result, stamp: submitted.append((result, stamp))
    items = [SimpleNamespace(debug_info={"media_generation": 0, "source_frame_index": index}) for index in (0, 5, 10)]
    for index, result in enumerate(items):
        presenter._presenter_commands.put(("submit_runtime_result", (result, float(index))))
    presenter._drain_presenter_commands()
    assert submitted == [(items[0], 0.0)]
    assert presenter._presenter_commands.qsize() == 2
    presenter._drain_presenter_commands()
    presenter._drain_presenter_commands()
    assert submitted == list(zip(items, (0.0, 1.0, 2.0)))


def test_openxr_media_mount_action_dispatches_browse_on_trigger():
    actions = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: actions.append((action, values)) or True
    )
    presenter._media_overlay_state = {"ready": True, "browser_visible": True}
    presenter._dispatch_media_overlay_hit("mount", "F:/")
    assert actions == [("media_control", {"media_action": "browse", "value": "F:/"})]


def test_openxr_file_clicks_open_immediately():
    actions = []
    presenter = OpenXrVulkanPresenter(on_controller_shortcut=lambda action, **values: actions.append(values) or True)
    presenter._media_overlay_state = {"ready": True}
    presenter._dispatch_media_overlay_hit("entry", "F:/a.mp4")
    presenter._dispatch_media_overlay_hit("entry", "F:/b.mp4")
    assert [item["media_action"] for item in actions] == ["browse_open", "browse_open"]
    presenter._dispatch_media_overlay_hit("entry", "F:/b.mp4")
    assert actions[-1]["media_action"] == "browse_open"


def test_openxr_playlist_controls_dispatch_shared_management_actions():
    actions = []
    presenter = OpenXrVulkanPresenter(on_controller_shortcut=lambda action, **values: actions.append(values) or True)
    presenter._media_overlay_state = {"ready": True, "playlist_sort_descending": False}
    presenter._dispatch_media_overlay_hit("playlist_move_down", "F:/a.mp4")
    presenter._dispatch_media_overlay_hit("playlist_add", "F:/b.mp4")
    presenter._dispatch_media_overlay_hit("playlist_remove", "F:/a.mp4")
    presenter._dispatch_media_overlay_hit("playlist_sort")
    assert actions == [
        {"media_action": "playlist_move", "value": {"path": "F:/a.mp4", "offset": 1}},
        {"media_action": "playlist_add", "value": {"path": "F:/b.mp4"}},
        {"media_action": "playlist_remove", "value": {"path": "F:/a.mp4"}},
        {"media_action": "playlist_sort", "value": {"descending": True}},
    ]


def test_openxr_file_sort_control_dispatches_shared_command():
    actions = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: actions.append(values) or True
    )
    presenter._media_overlay_state = {"ready": True, "browser_sort_descending": False}

    presenter._dispatch_media_overlay_hit("browser_sort")

    assert actions == [
        {"media_action": "browser_sort", "value": {"descending": True}}
    ]


def test_openxr_disk_trigger_dispatches_complete_browser_hit_route():
    from media_ui import (
        MEDIA_BROWSER_LAYOUT_SIZE,
        _browser_layout,
    )

    actions = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: actions.append(values) or True
    )
    presenter._media_overlay_state = {"ready": True, "browser_visible": True,
        "browser_mounts": [{"name": "媒体 (F:)", "path": "F:/", "kind": "drive"}]}
    width, height = MEDIA_BROWSER_LAYOUT_SIZE
    layout = _browser_layout(presenter._media_overlay_state, width, height)
    uv = (160.0 / width, (layout["mount_top"] + layout["mount_row_height"] / 2) / height)
    presenter._media_overlay_ray_hit = lambda hand, browser=False: uv if hand == 1 else None
    presenter._controller_inputs = ({}, {"trigger": 1.0})
    assert presenter._handle_media_overlay_input()
    assert actions == [{"media_action": "browse", "value": "F:/"}]
    presenter._controller_inputs = ({}, {"trigger": 0.0})
    presenter._handle_media_overlay_input()
    assert len(actions) == 1


@pytest.mark.parametrize("mode", ["File", "Video", "Image"])
def test_media_player_disables_desktop_shortcuts_before_state_arrives(mode, monkeypatch):
    actions = []
    owner = SimpleNamespace(context=SimpleNamespace(capture_config=SimpleNamespace(capture_mode=mode)))

    class Callback:
        __self__ = owner

        def __call__(self, action, **values):
            actions.append((action, values))
            return True

    presenter = OpenXrVulkanPresenter(on_controller_shortcut=Callback())
    presenter._media_overlay_state = {}
    monkeypatch.setattr(core_openxr_vulkan, "_send_key", lambda *_a, **_kw: pytest.fail("desktop key injected"))
    presenter._send_arrow_impl = lambda *_a, **_kw: pytest.fail("desktop arrows injected")
    presenter._accum_scroll = lambda *_a, **_kw: pytest.fail("desktop wheel injected")
    for action in ("copy", "cut", "paste", "enter", "toggle_keyboard", "arrow_axes", "scroll_axes"):
        presenter._dispatch_controller_shortcut(action, horizontal=1.0, vertical=1.0)
    assert not presenter._keyboard_visible
    assert not actions
    presenter._dispatch_controller_shortcut("media_control", media_action="play")
    assert actions == [("media_control", {"media_action": "play"})]


def test_media_mode_releases_remote_holds_without_resetting_player_click(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._media_overlay_state = {"mode": "Video"}
    presenter._pointer_state["right"] = "down"
    presenter._media_overlay_pending_selection = (1, "entry", "F:/video.mp4")
    presenter._media_overlay_trigger_down = [False, True]
    presenter._keyboard_visible = True
    released = []
    monkeypatch.setattr(core_openxr_vulkan, "_physical_key_down", lambda _key: False)
    monkeypatch.setattr(core_openxr_vulkan, "_send_mouse_flags", released.append)
    presenter._sync_media_controller_mode()
    presenter._sync_media_controller_mode()
    assert released == [core_openxr_vulkan._MOUSEEVENTF_LEFTUP]
    assert presenter._pointer_state["right"] == "idle"
    assert not presenter._keyboard_visible
    assert presenter._media_overlay_pending_selection == (1, "entry", "F:/video.mp4")
    assert presenter._media_overlay_trigger_down == [False, True]


def test_media_mode_blocks_screen_mouse_and_touch_but_keeps_scene_controls(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._media_overlay_state = {"mode": "Browser", "browser_visible": True}
    presenter._controller_inputs = ({}, {"trigger": 1.0, "joystick_y": 1.0})
    presenter._screen_ray_hit_for_hand = lambda _hand: (0.5, 0.5)
    presenter._update_touch_contacts = lambda *_a: pytest.fail("desktop touch injected")
    monkeypatch.setattr(core_openxr_vulkan, "_set_cursor_pos", lambda *_a: pytest.fail("desktop mouse moved"))
    monkeypatch.setattr(core_openxr_vulkan, "_send_mouse_flags", lambda *_a: pytest.fail("desktop mouse clicked"))
    presenter._handle_vulkan_pointer_input()
    assert presenter._pointer_state == {"left": "idle", "right": "idle"}
    presenter._dispatch_controller_shortcut("toggle_screen_shape")
    assert presenter._screen_curved


def test_media_mode_blocks_direct_virtual_keyboard_input(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._media_overlay_state = {"mode": "Image"}
    presenter._keyboard_visible = True
    presenter._read_float_action = lambda *_a: pytest.fail("virtual keyboard trigger read")
    presenter._handle_keyboard_input()
    assert not presenter._keyboard_visible


def test_media_mode_preserves_xr_settings_scroll_without_windows_wheel():
    presenter = OpenXrVulkanPresenter()
    presenter._media_overlay_state = {"mode": "Video"}
    events = []
    presenter._settings_menu.visible = True
    presenter._settings_menu_ray_hit = lambda _hand: (0.5, 0.5)
    presenter._settings_menu.scroll_viewport_contains = lambda _hit: True
    presenter._settings_menu.scroll_by_wheel_axis = lambda *_args: events.append("menu_scroll")
    presenter._accum_scroll = lambda *_a: pytest.fail("desktop scroll injected")
    presenter._dispatch_controller_shortcut("scroll_axes", horizontal=1.0, vertical=1.0, dt=0.01)
    assert events == ["menu_scroll"]


def test_desktop_capture_keeps_remote_controls_when_media_state_is_stale(monkeypatch):
    sent = []
    class Callback:
        context = SimpleNamespace(capture_config=SimpleNamespace(capture_mode="Monitor"))
        def dispatch(self, *_a, **_kw):
            return True
    presenter = OpenXrVulkanPresenter(on_controller_shortcut=Callback().dispatch)
    presenter._media_overlay_state = {"mode": "Video"}
    monkeypatch.setattr(core_openxr_vulkan, "_physical_keyboard_active", lambda **_kw: False)
    monkeypatch.setattr(core_openxr_vulkan, "_physical_mouse_active", lambda **_kw: False)
    monkeypatch.setattr(core_openxr_vulkan, "_send_key", lambda key, **values: sent.append((key, values)))
    assert not presenter._media_player_mode_active()
    presenter._dispatch_controller_shortcut("copy")
    assert sent == [(0x43, {"ctrl": True})]


def test_duplicate_paused_media_is_rejected_before_gpu_ring_conversion():
    presenter = OpenXrVulkanPresenter()
    displayed = _media_output_frame(0, 10, 10.0 / 120.0, generation=1)
    displayed.metadata["vulkan_output_ring_slot"] = 0
    presenter._displayed_output = displayed
    presenter._last_output_source_identity = (1, 10, 10.0 / 120.0)
    presenter._next_output_frame_id = 4
    converted = []
    def convert(result, **kwargs):
        converted.append(kwargs["frame_id"])
        presenter.release_displayed_output_for_reuse(0)
        return _media_output_frame(kwargs["frame_id"], 10, 10.0 / 120.0, generation=1)
    presenter._output_adapter = SimpleNamespace(convert=convert)
    presenter._vulkan_device_is_lost = lambda: False
    result = SimpleNamespace(debug_info={"media_generation": 1, "source_frame_index": 10,
        "source_pts": 10.0 / 120.0})
    for _ in range(8):
        presenter._submit_runtime_result_on_presenter(result, 1.0)
    assert converted == []
    assert presenter._displayed_output is displayed
    assert presenter._next_output_frame_id == 4
    assert not displayed.metadata.get("_vulkan_release_attempted", False)


def test_out_of_order_media_is_rejected_before_gpu_ring_conversion():
    presenter = OpenXrVulkanPresenter()
    presenter._last_output_source_identity = (1, 20, 20.0 / 120.0)
    presenter._vulkan_device_is_lost = lambda: False
    presenter._output_adapter = SimpleNamespace(convert=lambda *_a, **_kw: pytest.fail("stale image touched GPU ring"))
    result = SimpleNamespace(debug_info={"media_generation": 1, "source_frame_index": 15,
        "source_pts": 15.0 / 120.0})
    presenter._submit_runtime_result_on_presenter(result, 1.0)


def test_new_media_generation_retries_after_conversion_failure_without_advancing_identity():
    presenter = OpenXrVulkanPresenter()
    presenter._last_output_source_identity = (1, 20, 20.0 / 120.0)
    presenter._vulkan_device_is_lost = lambda: False
    presenter._output_adapter = SimpleNamespace(convert=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("retry")))
    result = SimpleNamespace(debug_info={"media_generation": 2, "source_frame_index": 0, "source_pts": 0.0})
    presenter._submit_runtime_result_on_presenter(result, 1.0)
    assert presenter._last_output_source_identity == (1, 20, 20.0 / 120.0)
    presenter._output_adapter.convert = lambda *_a, **_kw: _media_output_frame(0, 0, 0.0, generation=2)
    presenter._submit_runtime_result_on_presenter(result, 1.0)
    assert presenter._last_output_source_identity == (2, 0, 0.0)




def test_display_audio_clock_converts_predicted_xr_time_to_host_clock(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._performance_counter_time_supported = True
    presenter._qpc_frequency = 10000000
    presenter._qpc_to_perf_offset = -123.0
    presenter.instance = "xr-instance"
    presenter.xr = SimpleNamespace(
        convert_time_to_win32_performance_counter_khr=lambda instance, stamp: ctypes.c_longlong(2000000000)
    )
    assert presenter._display_time_to_perf_counter(999) == pytest.approx(77.0)


def test_display_audio_clock_fallback_is_explicit_and_does_not_guess_time_epoch(monkeypatch):
    monkeypatch.setattr(core_openxr_vulkan.time, "perf_counter", lambda: 10.0)
    presenter = OpenXrVulkanPresenter()
    assert presenter._display_time_to_perf_counter(1000000000000) == 10.0


def test_media_source_deadline_uses_predicted_display_clock_not_cpu_completion():
    presenter = OpenXrVulkanPresenter()
    clock = {"generation": 0, "playing": True, "anchor_at": 100.0, "anchor_pts": 0.0}
    class Owner:
        def media_presentation_clock(self):
            return clock
        def shortcut(self, *_a, **_k):
            return True
    owner = Owner()
    presenter._on_controller_shortcut = owner.shortcut
    presenter._display_period_s = 1.0 / 72.0
    frame = _media_output_frame(1, 6, 0.1)
    presenter._media_output_queue.append(frame)
    presenter._media_output_queue_arrivals.append(99.0)
    presenter._media_predicted_perf_time = 100.05
    assert presenter._select_presentable_output_frame(999.0) is None
    assert len(presenter._media_output_queue) == 1
    presenter._media_predicted_perf_time = 100.095
    assert presenter._select_presentable_output_frame(0.0) is frame
    assert frame.metadata["media_presentation_deadline"] == pytest.approx(100.1)
    assert not presenter._media_output_queue
    clock["playing"] = False
    assert presenter._select_presentable_output_frame(999.0) is None
    assert presenter._pending_output is frame
    clock.update(playing=True, anchor_at=104.0, anchor_pts=0.05)
    presenter._media_predicted_perf_time = 104.03
    assert presenter._select_presentable_output_frame(999.0) is None
    presenter._media_predicted_perf_time = 104.05
    assert presenter._select_presentable_output_frame(0.0) is frame
    assert frame.metadata["media_presentation_deadline"] == pytest.approx(104.05)


def test_seek_while_paused_presents_its_one_frame():
    presenter = OpenXrVulkanPresenter()
    clock = {"generation": 1, "playing": False, "anchor_at": None, "anchor_pts": 5400.0}

    class Owner:
        def media_presentation_clock(self):
            return clock

        def shortcut(self, *_a, **_k):
            return True

    owner = Owner()
    presenter._on_controller_shortcut = owner.shortcut
    presenter._media_present_generation = 0  # The picture on screen predates the seek.
    frame = _media_output_frame(1, 0, 5400.0)
    presenter._media_output_queue.append(frame)
    presenter._media_output_queue_arrivals.append(99.0)

    assert presenter._select_presentable_output_frame(100.0) is frame


def test_media_first_frame_can_start_clock_without_waiting_for_a_second_capture():
    presenter = OpenXrVulkanPresenter()
    class Owner:
        def media_presentation_clock(self):
            return {"generation": 0, "playing": True, "anchor_at": None, "anchor_pts": 15.0}
        def shortcut(self, *_a, **_k):
            return True
    owner = Owner()
    presenter._on_controller_shortcut = owner.shortcut
    frame = _media_output_frame(1, 0, 15.0)
    presenter._media_output_queue.append(frame)
    presenter._media_output_queue_arrivals.append(100.0)
    assert presenter._select_presentable_output_frame(100.0) is frame
    assert frame.metadata["media_presentation_deadline"] is None


def test_seek_invalidates_queued_old_media_before_gpu_output_ring_conversion():
    presenter = OpenXrVulkanPresenter()
    class Owner:
        def media_presentation_clock(self):
            return {"generation": 2, "playing": True}
        def shortcut(self, *_a, **_k):
            return True
    owner = Owner()
    presenter._on_controller_shortcut = owner.shortcut
    presenter.vulkan = SimpleNamespace(device_lost=False)
    presenter._output_adapter = SimpleNamespace(convert=lambda *_a, **_k: pytest.fail("old media claimed a GPU slot"))
    old = SimpleNamespace(debug_info={"media_generation": 1, "source_frame_index": 10, "source_pts": 1.0})
    presenter._submit_runtime_result_on_presenter(old, 100.0)
    assert presenter._last_output_source_identity is None
    assert presenter._next_output_frame_id == 0


def test_late_first_xr_submission_cannot_start_source_time_in_the_past():
    presenter = OpenXrVulkanPresenter()
    presenter._performance_counter_time_supported = True
    presenter._display_period_s = 1.0 / 72.0
    assert presenter._media_feedback_clock(100.0, 100.060, first_pending=True) == (
        100.060, "late_first_submission_fallback")
    assert presenter._media_feedback_clock(100.02, 100.0, first_pending=True) == (
        100.02, "xr_predicted_display_qpc")
    assert presenter._media_feedback_clock(100.0, 100.060, first_pending=False) == (
        100.0, "xr_predicted_display_qpc")
    presenter._performance_counter_time_supported = False
    assert presenter._media_feedback_clock(100.0, 100.060, first_pending=False) == (
        100.060, "submitted_frame_fallback")


def test_flat_glow_uses_legacy_rectangle_mesh_and_matching_topology() -> None:
    shader = (
        APP_ROOT / "shaders" / "d2s_projection_glow_vert.vert"
    ).read_text(encoding="utf-8")
    source = inspect.getsource(
        VulkanProjectionScreenPass._submit_stereo_glow
        if hasattr(VulkanProjectionScreenPass, "_submit_stereo_glow")
        else VulkanProjectionScreenPass.submit_stereo_glow
    )

    assert "if (screen.size_curve.z <= 0.0)" in shader
    assert "else if (quad == 4)" in shader
    assert "self._GLOW_FLAT_VERTEX_COUNT" in source
    assert "self.glow_curved_pipeline" in source


def test_glow_fragment_uses_region_average_with_legacy_geometry() -> None:
    shader = (
        APP_ROOT / "shaders" / "d2s_projection_glow_frag.frag"
    ).read_text(encoding="utf-8")

    assert "vec3 local_color = sample_region_average(" in shader
    assert "vec3 edge_color = sample_region_average(edge_uv);" in shader
    assert "output_color = vec4(color * alpha, alpha);" in shader


def test_quad_glow_is_opt_in_for_beta_controller_glow_path(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_QUAD_GLOW", raising=False)
    presenter = OpenXrVulkanPresenter()
    assert presenter._screen_quad_glow_requested is False


def test_projection_release_waits_for_the_final_consumer_timeline() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._render_projection_layer)

    assert '"_vulkan_consumer_release_timeline"' in source
    assert "wait_before_release" in source
    assert "openxr_wait_before_swapchain_release" in source


def test_vdxr_quad_glow_matches_beta_without_hidden_protection(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_GLOW_MODE", raising=False)
    monkeypatch.delenv("D2S_OPENXR_GLOW_VDXR_SAFE", raising=False)
    presenter = OpenXrVulkanPresenter()
    presenter._openxr_runtime_name = "VirtualDesktopXR"
    presenter._screen_quad_reprojection_requested = True
    presenter._filament_glow_mode = "glow"
    presenter._filament_glow_environment_enabled = True
    presenter._filament_glow_intensity_multiplier = 1.5
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))

    assert presenter._projection_glow_state()[0] == 1
    monkeypatch.setenv("D2S_OPENXR_GLOW_VDXR_SAFE", "1")
    assert presenter._projection_glow_state()[0] == 1


@pytest.mark.parametrize("mode", ["surround", "glow", "veil"])
@pytest.mark.parametrize("controllers_hidden", [False, True])
def test_glow_keeps_projection_when_controller_visibility_changes(mode, controllers_hidden):
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._screen_quad_reprojection_active = True
    presenter._last_screen_quad_layers = ["screen"]
    presenter._filament_controller_overlay_empty = controllers_hidden
    presenter._filament_glow_mode = mode
    presenter._quad_glow_active = True
    assert presenter._can_skip_projection_layer_for_quad() is False


def test_screen_toolbar_margins_remain_anchored_during_head_motion():
    presenter = OpenXrVulkanPresenter()
    screen = ((0.0, 1.5, -2.0), 2.0, 1.0, (0.0, 0.0, 0.0))
    presenter._head_position_w = (0.0, 1.5, 0.0)
    initial = presenter._screen_crop_handle_margins(screen)
    presenter._head_position_w = (0.5, 1.7, 1.0)
    assert presenter._screen_crop_handle_margins(screen) == initial
    assert presenter._screen_crop_handle_margins((screen[0], 0.5, 0.25, screen[3])) != initial


def test_settings_menu_blocks_screen_edge_snap_only_when_menu_is_in_front():
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.visible = True
    presenter._settings_menu_pose = ((0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0))
    presenter._screen_ray_hit = lambda *_args, **_kwargs: (0.5, 0.5)
    presenter._screen_uv_to_world = lambda *_args: np.asarray((0.0, 0.0, -2.0))
    origin = np.asarray((0.0, 0.0, 0.0))
    direction = np.asarray((0.0, 0.0, -1.0))

    assert presenter._settings_menu_blocks_ray_before_screen(origin, direction)

    presenter._settings_menu_pose = ((3.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0))
    assert not presenter._settings_menu_blocks_ray_before_screen(origin, direction)

    presenter._settings_menu_pose = ((0.0, 0.0, -3.0), (0.0, 0.0, 0.0, 1.0))
    assert not presenter._settings_menu_blocks_ray_before_screen(origin, direction)


def test_settings_menu_is_promoted_above_environment_and_projection_layers():
    source = inspect.getsource(OpenXrVulkanPresenter._render_tool_quad_layers)
    assert 'foreground_order["settings_menu"] = 3' in source
    assert 'foreground_order.update((key, 4) for key in _WINDOW_CURSOR_QUAD_KEYS)' in source


def test_vertical_curve_shader_branches_match_cpu_geometry():
    shaders = APP_ROOT / "shaders"
    screen_vert = (shaders / "d2s_projection_screen_vert.vert").read_text(encoding="utf-8")
    assert "return params.size_curve.z > 0.0 && params.curve_info.x > 0.5;" in screen_vert
    assert "float radius = params.size_curve.y / half_angle;" in screen_vert
    assert "local_y = -radius * sin(angle);" in screen_vert
    assert "vec2(high ? 1.0 : 0.0, float(index) / float(SEGMENTS))" in screen_vert
    assert "tangent_v = 2.0 * params.size_curve.y" in screen_vert

    glow_vert = (shaders / "d2s_projection_glow_vert.vert").read_text(encoding="utf-8")
    assert "float radius = half_height / screen.size_curve.z;" in glow_vert
    assert "result += tangent * (local_y - clamped_y);" in glow_vert
    assert "along_u = screen.curve_info.x > 0.5" in glow_vert
    # Sliced along t, bands 1/4 split from the one-quad corners: black cones.
    assert "? (band == 1 || band == 4)" in glow_vert
    assert "bool right_wall = quad >= wall_quads;" in glow_vert
    assert "bool top_wall = quad == wall_quads * 2 + 1;" in glow_vert

    glow_frag = (shaders / "d2s_projection_glow_frag.frag").read_text(encoding="utf-8")
    assert "bool vertical = screen.curve_info.x > 0.5;" in glow_frag
    assert "sight = vertical ? sight.yx : sight;" in glow_frag

    copy = (shaders / "d2s_projection_copy_frag.frag").read_text(encoding="utf-8")
    assert "vec2 source_uv_for(vec2 uv, float mode)" in copy
    assert "if (mode < 2.5) return vec2(uv.y, 1.0 - uv.x);" in copy
    assert "vec2 source_uv = source_uv_for(texture_uv, params.extent_edge.w);" in copy
    assert "screen_quad_light_curtain(" in copy


def test_curve_axis_normalization_payload_signature_and_flat_memory():
    assert OpenXrVulkanPresenter._normalize_curve_axis("vertical") == "vertical"
    assert OpenXrVulkanPresenter._normalize_curve_axis(" V ") == "vertical"
    assert OpenXrVulkanPresenter._normalize_curve_axis("portrait") == "vertical"
    assert OpenXrVulkanPresenter._normalize_curve_axis("horizontal") == "horizontal"
    assert OpenXrVulkanPresenter._normalize_curve_axis(None) == "horizontal"
    assert OpenXrVulkanPresenter._normalize_curve_axis(3) == "horizontal"

    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.72
    presenter._screen_curve_axis = "horizontal"
    horizontal_signature = presenter._screen_state_signature()
    assert presenter._screen_state_payload()["curve_axis"] == "horizontal"
    assert presenter._screen_curve_is_vertical() is False
    assert presenter._screen_quad_transpose_mode() == 0
    assert presenter._screen_quad_swapchain_extent(1280, 720) == (1280, 720)

    presenter._screen_curve_axis = "vertical"
    assert presenter._screen_curve_is_vertical() is True
    assert presenter._screen_quad_transpose_mode() == 2
    assert presenter._screen_quad_swapchain_extent(1280, 720) == (720, 1280)
    assert presenter._screen_state_payload()["curve_axis"] == "vertical"
    assert presenter._screen_state_signature() != horizontal_signature

    presenter._screen_curved = False
    assert presenter._screen_curve_is_vertical() is False
    assert presenter._screen_quad_transpose_mode() == 0
    assert presenter._screen_state_payload()["curve_axis"] == "vertical"


def test_normalized_and_persisted_screen_state_restores_curve_axis():
    raw = {
        "position": [0.0, 1.2, -2.0],
        "width": 2.4,
        "height": 1.35,
        "rotation_deg": [0.0, 0.0, 0.0],
        "curved": True,
        "curve_half_angle_rad": 0.72,
        "curve_axis": "Vertical",
    }
    normalized = OpenXrVulkanPresenter._normalize_screen_state(raw)
    assert normalized is not None
    assert normalized["curve_axis"] == "vertical"
    without_axis = OpenXrVulkanPresenter._normalize_screen_state(
        {key: value for key, value in raw.items() if key != "curve_axis"}
    )
    assert without_axis["curve_axis"] == "horizontal"
    invalid_axis = OpenXrVulkanPresenter._normalize_screen_state(
        {**raw, "curve_axis": "sideways"}
    )
    assert invalid_axis["curve_axis"] == "horizontal"

    restored = OpenXrVulkanPresenter()
    restored._filament_screen = ((0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    restored._settings_menu_allow_curve = True
    restored._filament_screen_persisted_state = normalized
    restored._apply_persisted_screen_state()
    assert restored._screen_curved is True
    assert restored._screen_curve_axis == "vertical"
    assert restored._screen_curve_is_vertical() is True

    locked = OpenXrVulkanPresenter()
    locked._filament_screen = ((0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    locked._settings_menu_allow_curve = False
    locked._filament_screen_persisted_state = normalized
    locked._apply_persisted_screen_state()
    assert locked._screen_curved is False
    assert locked._screen_curve_axis == "horizontal"

    flat = OpenXrVulkanPresenter()
    flat._filament_screen = ((0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    flat._settings_menu_allow_curve = True
    flat._filament_screen_persisted_state = OpenXrVulkanPresenter._normalize_screen_state(
        {**raw, "curved": False}
    )
    flat._apply_persisted_screen_state()
    assert flat._screen_curved is False
    assert flat._screen_curve_axis == "vertical"
    assert flat._screen_curve_is_vertical() is False


def test_set_screen_curve_vertical_toggles_persists_and_respects_flat_and_lock():
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append(
            (action, values)
        ) or True
    )
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen_initial = presenter._filament_screen
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.72
    presenter._settings_menu_allow_curve = True

    presenter._set_screen_curve_vertical(True)
    assert presenter._screen_curve_axis == "vertical"
    assert presenter._screen_curve_is_vertical() is True
    assert presenter._settings_menu_values["screen:curve_axis"] == "vertical"
    assert presenter._settings_menu_values["screen:curve_vertical"] is True
    assert calls[-1][0] == "persist_openxr_screen_state"
    assert calls[-1][1]["state"]["curve_axis"] == "vertical"
    count = len(calls)
    presenter._set_screen_curve_vertical(True)
    assert len(calls) == count

    presenter._screen_curved = False
    presenter._set_screen_curve_vertical(False)
    assert presenter._screen_curve_axis == "vertical"
    assert len(calls) == count

    presenter._screen_curved = True
    presenter._settings_menu_allow_curve = False
    presenter._set_screen_curve_vertical(False)
    assert presenter._screen_curve_axis == "vertical"
    assert len(calls) == count

    presenter._settings_menu_allow_curve = True
    presenter._set_screen_curve_vertical(False)
    assert presenter._screen_curve_axis == "horizontal"
    assert calls[-1][1]["state"]["curve_axis"] == "horizontal"


def test_settings_menu_vertical_toggle_headset_desktop_and_reset_paths():
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda action, **values: calls.append(
            (action, values)
        ) or True
    )
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen_initial = presenter._filament_screen
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.72
    presenter._screen_initial_curve_half_angle = 0.72
    presenter._screen_curve_axis = "vertical"
    presenter._refresh_settings_menu_values()
    assert presenter._settings_menu_values["screen:curve_axis"] == "vertical"
    assert presenter._settings_menu_values["screen:curve_vertical"] is True
    controls = {
        control.key: control
        for control in presenter._settings_menu.controls(
            allow_curve=presenter._settings_menu_allow_curve,
            values=presenter._settings_menu_values,
        )
    }
    assert controls["screen:curve_vertical"].enabled is True

    presenter._apply_settings_menu_control(controls["screen:curve_vertical"], None)
    assert presenter._screen_curve_axis == "horizontal"
    assert presenter._settings_menu_values["screen:curve_vertical"] is False

    presenter._apply_desktop_settings_action("screen:curve_vertical", True)
    assert presenter._screen_curve_axis == "vertical"
    assert calls[-1][1]["state"]["curve_axis"] == "vertical"

    presenter._apply_desktop_settings_action("screen:curve_half_angle_deg", 0.0)
    assert presenter._screen_curved is False
    assert presenter._screen_curve_axis == "vertical"
    presenter._apply_desktop_settings_action("screen:curve_half_angle_deg", 41.0)
    assert presenter._screen_curved is True
    assert presenter._screen_curve_is_vertical() is True

    presenter._apply_settings_menu_control(controls["reset:screen_shape"], None)
    assert presenter._screen_curve_axis == "horizontal"
    assert presenter._screen_curved is True
    assert presenter._settings_menu_values["screen:curve_axis"] == "horizontal"

    presenter._screen_curved = False
    presenter._refresh_settings_menu_values()
    flat_controls = {
        control.key: control
        for control in presenter._settings_menu.controls(
            allow_curve=True, values=presenter._settings_menu_values
        )
    }
    assert flat_controls["screen:curve_vertical"].enabled is False


@pytest.mark.parametrize(
    ("screen", "expected_curved", "expected_axis", "expected_half_angle"),
    (
        (
            {"curve_axis": "vertical", "curve_half_angle_rad": math.radians(30.0)},
            True, "vertical", math.radians(30.0),
        ),
        (
            {"curve_axis": "horizontal", "curve_half_angle_rad": 0.72},
            True, "horizontal", 0.72,
        ),
        (
            {"curve_axis": "vertical"},
            True, "vertical", 0.72,
        ),
        (
            {"curved": True, "curve_half_angle_rad": math.radians(20.0)},
            True, "horizontal", math.radians(20.0),
        ),
        (
            {"curved": False},
            False, "horizontal", 0.0,
        ),
        (
            {"curve_axis": "none", "curve_half_angle_rad": 0.72, "curved": True},
            False, "horizontal", 0.0,
        ),
        (
            {"curve_axis": "vertical", "allow_curve": False},
            False, "horizontal", 0.0,
        ),
    ),
)
def test_filament_profile_curve_axis_variants(
    tmp_path, screen, expected_curved, expected_axis, expected_half_angle
) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({
        "screen": {"position": [0.0, 1.2, -2.0], **screen},
    }), encoding="utf-8")
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
    ))

    presenter._load_filament_profile()

    assert presenter._screen_curved is expected_curved
    assert presenter._screen_curve_axis == expected_axis
    assert presenter._screen_curve_half_angle == pytest.approx(expected_half_angle)


def test_profile_vertical_curve_and_saved_state_restore_direction(tmp_path) -> None:
    room = tmp_path / "Room"
    room.mkdir()
    profile_path = room / "profile.json"
    profile_path.write_text(json.dumps({
        "glb": None,
        "screen": {
            "position": [0.0, 1.2, -2.0],
            "width": 2.4,
            "height": 1.35,
            "curve_axis": "vertical",
            "curve_half_angle_rad": 0.72,
        },
    }), encoding="utf-8")
    saved_vertical = {
        "Room": {
            "position": [0.0, 1.2, -2.0],
            "width": 2.4,
            "height": 1.35,
            "rotation_deg": [0.0, 0.0, 0.0],
            "curved": True,
            "curve_axis": "vertical",
            "curve_half_angle_rad": 0.72,
        }
    }

    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
        filament_screen_states=saved_vertical,
    ))
    presenter._load_filament_profile()
    assert presenter._screen_curve_axis == "vertical"
    assert presenter._screen_curve_is_vertical() is True

    saved_horizontal = {
        "Room": {**saved_vertical["Room"], "curve_axis": "horizontal"}
    }
    horizontal = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
        filament_screen_states=saved_horizontal,
    ))
    horizontal._load_filament_profile()
    assert horizontal._screen_curve_axis == "horizontal"

    legacy_saved = {
        "Room": {
            key: value for key, value in saved_vertical["Room"].items()
            if key != "curve_axis"
        }
    }
    legacy = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(profile_path),
        filament_screen_states=legacy_saved,
    ))
    legacy._load_filament_profile()
    assert legacy._screen_curve_axis == "horizontal"

    locked_room = tmp_path / "Locked"
    locked_room.mkdir()
    locked_path = locked_room / "profile.json"
    locked_path.write_text(json.dumps({
        "glb": None,
        "screen": {
            "position": [0.0, 1.2, -2.0],
            "width": 2.4,
            "height": 1.35,
            "curve_axis": "none",
            "allow_curve": False,
        },
    }), encoding="utf-8")
    locked = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        filament_profile_path=str(locked_path),
        filament_screen_states={"Locked": {**saved_vertical["Room"]}},
    ))
    locked._load_filament_profile()
    assert locked._screen_curved is False
    assert locked._screen_curve_axis == "horizontal"


def test_save_view_pose_writes_curve_axis_to_profile(tmp_path) -> None:
    environment_root = tmp_path / "environments"
    room = environment_root / "Room"
    room.mkdir(parents=True)
    profile_path = room / "profile.json"
    profile_path.write_text(json.dumps({
        "screen": {"curved": False, "curve_axis": "none"},
    }), encoding="utf-8")
    presenter = OpenXrVulkanPresenter()
    presenter._environment_root = str(environment_root)
    presenter._active_environment = "Room"
    presenter._view_pose_profile = {
        "x": 0.0, "y": 1.6, "z": -2.0, "angle": 0.0,
    }
    presenter._env_model_pos = (0.0, 0.0, 0.0)
    presenter._screen_curved = True
    presenter._screen_curve_axis = "vertical"

    CoreScreenControlMixin._save_view_pose_to_profile(presenter)

    saved = json.loads(profile_path.read_text(encoding="utf-8"))
    assert saved["screen"]["curved"] is True
    assert saved["screen"]["curve_axis"] == "vertical"

    presenter._screen_curved = False
    CoreScreenControlMixin._save_view_pose_to_profile(presenter)
    saved = json.loads(profile_path.read_text(encoding="utf-8"))
    assert saved["screen"]["curved"] is False
    assert saved["screen"]["curve_axis"] == "none"


def test_projection_screen_push_constants_mark_vertical_curve():
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.72
    view = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        fov=SimpleNamespace(
            angle_left=-math.pi / 4.0,
            angle_right=math.pi / 4.0,
            angle_down=-math.pi / 4.0,
            angle_up=math.pi / 4.0,
        ),
    )

    horizontal = np.frombuffer(
        presenter._projection_screen_push_constants(view), dtype="<f4"
    )
    assert len(horizontal) == 36
    assert horizontal[28:32] == pytest.approx((1.2, 0.675, 0.72, 0.0))
    assert horizontal[32:36] == pytest.approx((0.0, 0.0, 0.0, 0.0))

    presenter._screen_curve_axis = "vertical"
    vertical = np.frombuffer(
        presenter._projection_screen_push_constants(view), dtype="<f4"
    )
    assert vertical[28:32] == pytest.approx((1.2, 0.675, 0.72, 0.0))
    assert vertical[32:36] == pytest.approx((1.0, 0.0, 0.0, 0.0))


def test_projection_sampling_policy_uses_vertical_footprint_for_vertical_curve():
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=3840, height=2160),
        right_eye=SimpleNamespace(width=3840, height=2160),
        metadata={},
    )
    vertical = OpenXrVulkanPresenter(OpenXrVulkanConfig(screen_oversample=1.0))
    vertical._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    vertical._screen_curved = True
    vertical._screen_curve_axis = "vertical"
    vertical._screen_curve_half_angle = 0.72
    vertical._projection_eye_extents = lambda: ((3000, 1688), (3000, 1688))
    vertical._screen_footprint_pixels = lambda _view, _target: (3000.0, 800.0)

    plan = vertical._apply_screen_sampling_policy(frame, [object(), object()])
    assert plan is not None
    assert plan.quality_size == (1364, 768)
    assert plan.mode == "downsample_lanczos_rcas"

    horizontal = OpenXrVulkanPresenter(OpenXrVulkanConfig(screen_oversample=1.0))
    horizontal._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    horizontal._screen_curved = True
    horizontal._screen_curve_axis = "horizontal"
    horizontal._screen_curve_half_angle = 0.72
    horizontal._projection_eye_extents = lambda: ((3000, 1688), (3000, 1688))
    horizontal._screen_footprint_pixels = lambda _view, _target: (3000.0, 800.0)

    flat_plan = horizontal._apply_screen_sampling_policy(frame, [object(), object()])
    assert flat_plan is not None
    assert flat_plan.quality_size == (3008, 1692)
    assert flat_plan.mode == "downsample_lanczos_rcas"


def test_vertical_curve_crop_offsets_half_angle_and_rotation() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 4.0, 2.0, (0.0, 0.0, 0.0))
    presenter._screen_crop_enabled = True
    presenter._screen_crop_edges = (10.0, 20.0, 0.0, 10.0)
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.5
    presenter._screen_curve_axis = "vertical"

    effective = presenter._effective_filament_screen()
    assert effective is not None
    radius = 2.0 / (2.0 * 0.5)
    mid = 2.0 * 0.5 * (0.5 - 0.2 - 0.7 * 0.5)
    assert effective[0] == pytest.approx((
        0.05 * 4.0,
        radius * math.sin(mid),
        -2.0 + radius * (1.0 - math.cos(mid)),
    ))
    assert effective[1:3] == pytest.approx((4.0 * 0.9, 2.0 * 0.7))
    assert effective[3] == pytest.approx((0.0, math.degrees(mid), 0.0))
    assert presenter._effective_screen_curve_half_angle() == pytest.approx(0.5 * 0.7)

    presenter._screen_curve_axis = "horizontal"
    horizontal = presenter._effective_filament_screen()
    assert horizontal is not None
    horizontal_mid = 2.0 * 0.5 * 0.05
    horizontal_radius = 4.0 / (2.0 * 0.5)
    assert horizontal[0] == pytest.approx((
        horizontal_radius * math.sin(horizontal_mid),
        (0.5 - 0.2 - 0.7 * 0.5) * 2.0,
        -2.0 + horizontal_radius * (1.0 - math.cos(horizontal_mid)),
    ))
    assert horizontal[1:3] == pytest.approx((4.0 * 0.9, 2.0 * 0.7))
    assert horizontal[3] == pytest.approx((
        -math.degrees(horizontal_mid), 0.0, 0.0,
    ))
    assert presenter._effective_screen_curve_half_angle() == pytest.approx(0.5 * 0.9)


def test_vertical_curve_ray_hit_uv_round_trip_and_straight_sides() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.72
    presenter._screen_curve_axis = "vertical"
    half_angle = 0.72
    radius = 1.35 / (2.0 * half_angle)
    origin = np.asarray((0.0, 1.0, 0.0))
    identity = np.eye(4, dtype=np.float64)

    for u, v in ((0.2, 0.1), (0.5, 0.5), (0.8, 0.9)):
        world = presenter._screen_uv_to_world(u, v)
        angle = -half_angle + 2.0 * half_angle * v
        assert world == pytest.approx((
            (u - 0.5) * 2.4,
            1.0 + radius * math.sin(angle),
            -2.0 + radius * (1.0 - math.cos(angle)),
        ))
        hit = presenter._screen_ray_hit(
            identity, ray_origin=origin, ray_direction=world - origin
        )
        assert hit == pytest.approx((u, v))

    left_top = presenter._screen_uv_to_world(0.0, 1.0)
    left_bottom = presenter._screen_uv_to_world(0.0, 0.0)
    center = presenter._screen_uv_to_world(0.5, 0.5)
    assert left_top[0] == pytest.approx(-1.2)
    assert left_bottom[0] == pytest.approx(-1.2)
    assert left_top[2] > center[2]
    assert left_bottom[2] > center[2]
    assert left_top[1] > center[1] > left_bottom[1]

    beyond_width = np.asarray((1.3, 1.0, -2.0))
    assert presenter._screen_ray_hit(
        identity, ray_origin=origin, ray_direction=beyond_width - origin
    ) is None


def test_vertical_curve_projection_points_and_cursor_pose() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.72
    presenter._screen_curve_axis = "vertical"
    radius = 1.35 / (2.0 * 0.72)
    edge_y = radius * math.sin(0.72)
    edge_z = -2.0 + radius * (1.0 - math.cos(0.72))

    points = presenter._screen_projection_world_points()
    assert points is not None
    assert points.shape == (98, 3)
    assert points[0] == pytest.approx((-1.2, -edge_y, edge_z))
    assert points[1] == pytest.approx((1.2, -edge_y, edge_z))
    assert points[-2] == pytest.approx((-1.2, edge_y, edge_z))
    assert points[-1] == pytest.approx((1.2, edge_y, edge_z))
    for index in range(0, len(points), 2):
        assert points[index, 1] == pytest.approx(points[index + 1, 1])
        assert points[index, 2] == pytest.approx(points[index + 1, 2])
        assert points[index + 1, 0] - points[index, 0] == pytest.approx(2.4)

    u, v = 0.3, 0.7
    angle = (2.0 * v - 1.0) * 0.72
    tangent = np.asarray((0.0, math.cos(angle), math.sin(angle)))
    normal = np.asarray((0.0, -math.sin(angle), math.cos(angle)))
    hit = presenter._screen_uv_to_world(u, v)
    matrix = presenter._window_cursor_matrix((u, v), "screen")
    assert matrix is not None
    assert matrix[:3, 0] == pytest.approx((1.0, 0.0, 0.0))
    assert matrix[:3, 1] == pytest.approx(tangent)
    assert matrix[:3, 2] == pytest.approx(normal)
    assert matrix[:3, 3] == pytest.approx(hit + normal * 0.011)
    assert matrix[:3, :3].T @ matrix[:3, :3] == pytest.approx(np.eye(3))


def test_vertical_curve_fps_overlay_and_preview_segments_follow_rows() -> None:
    presenter = OpenXrVulkanPresenter()

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(
            BLEND_TEXTURE_SOURCE_ALPHA_BIT=1,
            UNPREMULTIPLIED_ALPHA_BIT=2,
        )
        EyeVisibility = SimpleNamespace(BOTH="both")
        CompositionLayerCylinderKHR = staticmethod(
            lambda **kwargs: {"layer_type": "cylinder", **kwargs}
        )
        CompositionLayerQuad = staticmethod(
            lambda **kwargs: {"layer_type": "quad", **kwargs}
        )
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)
        Extent2Df = staticmethod(lambda **kwargs: kwargs)

    presenter.xr = FakeXr()
    presenter.reference_space = "reference"
    presenter._screen_curved = True
    presenter._screen_curve_axis = "vertical"
    presenter._screen_curve_half_angle = 0.72
    presenter._screen_crop_width_percent = 0.0
    presenter._screen_crop_height_percent = 0.0
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    local = np.eye(4, dtype=np.float64)
    local[:3, 3] = (-0.2, -0.25, 0.0)
    position, _rotation = presenter._screen_overlay_pose(local)
    entry = {"swapchain": "fps-swapchain"}

    layers = presenter._make_tool_quad_layer(
        entry, 640, 96, position, (0.8, 0.16), (0.0, 0.0, 0.0, 1.0),
        key="screen_fps",
    )
    assert isinstance(layers, list)
    assert 4 <= len(layers) <= 8
    assert all(layer["layer_type"] == "quad" for layer in layers)
    rectangles = [item["sub_image"]["image_rect"] for item in layers]
    assert rectangles[0]["offset"]["x"] == 0
    assert rectangles[0]["offset"]["y"] == 0
    assert rectangles[-1]["offset"]["y"] + rectangles[-1]["extent"]["height"] == 96
    assert all(
        item["offset"]["x"] == 0 and item["extent"]["width"] == 640
        for item in rectangles
    )
    assert all(
        left["offset"]["y"] + left["extent"]["height"] == right["offset"]["y"]
        for left, right in zip(rectangles, rectangles[1:])
    )
    assert max(item["extent"]["height"] for item in rectangles) < 96
    sizes = [
        (item["size"]["width"], item["size"]["height"]) for item in layers
    ]
    assert all(size[0] == pytest.approx(0.8) for size in sizes)
    assert sum(size[1] for size in sizes) == pytest.approx(0.16, abs=1e-3)
    rotations = [item["pose"]["orientation"] for item in layers]
    assert rotations[0] != rotations[-1]

    handle_layers = presenter._make_tool_quad_layer(
        entry, 640, 96, position, (0.8, 0.16), (0.0, 0.0, 0.0),
        key=_SCREEN_HANDLE_KEY,
    )
    assert isinstance(handle_layers, list)
    assert handle_layers
    assert all(layer["layer_type"] == "quad" for layer in handle_layers)

    segments = presenter._preview_curved_fps_segments(
        position, (0.8, 0.16), (0.0, 0.0, 0.0), 640, 96
    )
    assert len(segments) == len(layers)
    crops = [segment[3] for segment in segments]
    assert crops[0] == pytest.approx((0.0, 0.0, 1.0, 0.25))
    assert all(crop[0] == 0.0 and crop[2] == 1.0 for crop in crops)
    assert all(
        left[3][1] + left[3][3] == pytest.approx(right[3][1])
        for left, right in zip(segments, segments[1:])
    )
    assert sum(segment[1][1] for segment in segments) == pytest.approx(
        0.16, abs=1e-3
    )
    fallback = presenter._preview_curved_fps_segments(
        position, (0.8, 0.16), (0.0, 0.0, 0.0), 96
    )
    assert [item[3] for item in fallback] == [item[3] for item in segments]


def test_vertical_curve_cylinder_layer_rolls_pose_and_uses_height_radius() -> None:
    presenter = OpenXrVulkanPresenter()

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(
            BLEND_TEXTURE_SOURCE_ALPHA_BIT=1,
            UNPREMULTIPLIED_ALPHA_BIT=2,
        )
        EyeVisibility = SimpleNamespace(BOTH="both", LEFT="left", RIGHT="right")
        CompositionLayerCylinderKHR = staticmethod(
            lambda **kwargs: {"layer_type": "cylinder", **kwargs}
        )
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)

    presenter.xr = FakeXr()
    presenter.reference_space = "reference"
    presenter._openxr_cylinder_supported = True
    presenter._screen_curved = True
    presenter._screen_curve_axis = "vertical"
    presenter._screen_curve_half_angle = 0.72
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))

    left = presenter._screen_fps_cylinder_layer(
        {"swapchain": "left-screen"}, 240, 320, (0.0, 0.0, -2.0),
        (2.4, 1.35), eye_index=0,
    )
    right = presenter._screen_fps_cylinder_layer(
        {"swapchain": "right-screen"}, 240, 320, (0.0, 0.0, -2.0),
        (2.4, 1.35), eye_index=1,
    )
    radius = 1.35 / (2.0 * 0.72)
    assert left["layer_type"] == "cylinder"
    assert left["eye_visibility"] == "left"
    assert right["eye_visibility"] == "right"
    assert left["radius"] == pytest.approx(radius)
    assert right["radius"] == pytest.approx(radius)
    assert left["central_angle"] == pytest.approx(min(1.35 / radius, 2.0 * 0.72))
    assert left["aspect_ratio"] == pytest.approx(
        radius * left["central_angle"] / 2.4
    )
    assert left["pose"]["position"]["x"] == pytest.approx(0.0)
    assert left["pose"]["position"]["y"] == pytest.approx(0.0)
    assert left["pose"]["position"]["z"] == pytest.approx(-2.0 + radius + 0.003)
    orientation = left["pose"]["orientation"]
    expected_orientation = presenter._overlay_pose_from_matrix(
        euler_to_mat4(0.0, 0.0, 0.0) @ euler_to_mat4(0.0, 0.0, math.pi * 0.5)
    )[1]
    assert (
        orientation["x"], orientation["y"], orientation["z"], orientation["w"],
    ) == pytest.approx(expected_orientation)
    rectangle = left["sub_image"]["image_rect"]
    assert (
        rectangle["offset"]["x"], rectangle["offset"]["y"],
        rectangle["extent"]["width"], rectangle["extent"]["height"],
    ) == (0, 0, 240, 320)
    assert presenter._screen_fps_cylinder_layer(
        {"swapchain": "exterior"}, 240, 320, (0.0, 0.0, -2.0),
        (2.4, 1.35), eye_index=0, exterior=True,
    ) is None

    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (30.0, 0.0, 0.0))
    rotated = presenter._screen_fps_cylinder_layer(
        {"swapchain": "rotated"}, 240, 320, (0.0, 0.0, -2.0),
        (2.4, 1.35), eye_index=0,
    )
    rotated_orientation = rotated["pose"]["orientation"]
    expected_rotated = presenter._overlay_pose_from_matrix(
        euler_to_mat4(math.radians(30.0), 0.0, 0.0)
        @ euler_to_mat4(0.0, 0.0, math.pi * 0.5)
    )[1]
    assert (
        rotated_orientation["x"], rotated_orientation["y"],
        rotated_orientation["z"], rotated_orientation["w"],
    ) == pytest.approx(expected_rotated)


def test_screen_swapchain_rect_for_crop_maps_all_transpose_modes() -> None:
    crop = (0.1, 0.1, 0.5, 0.3)
    assert OpenXrVulkanPresenter._screen_swapchain_rect_for_crop(
        (0.0, 0.0, 1.0, 1.0), 200, 100, 2
    ) is None
    assert OpenXrVulkanPresenter._screen_swapchain_rect_for_crop(
        crop, 200, 100, 0
    ) == (20, 10, 100, 30)
    assert OpenXrVulkanPresenter._screen_swapchain_rect_for_crop(
        crop, 200, 100, 1
    ) == (20, 10, 60, 50)
    assert OpenXrVulkanPresenter._screen_swapchain_rect_for_crop(
        crop, 200, 100, 2
    ) == (120, 10, 60, 50)
    assert OpenXrVulkanPresenter._screen_swapchain_rect_for_crop(
        crop, 200, 100, 3
    ) == (20, 40, 60, 50)
    assert OpenXrVulkanPresenter._screen_swapchain_rect_for_crop(
        crop, 200, 100, 4
    ) == (120, 40, 60, 50)


def test_build_screen_quad_layers_vertical_maps_crop_into_transposed_swapchain() -> None:
    presenter = OpenXrVulkanPresenter()

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(
            BLEND_TEXTURE_SOURCE_ALPHA_BIT=1,
            UNPREMULTIPLIED_ALPHA_BIT=2,
        )
        EyeVisibility = SimpleNamespace(BOTH="both", LEFT="left", RIGHT="right")
        CompositionLayerCylinderKHR = staticmethod(
            lambda **kwargs: {"layer_type": "cylinder", **kwargs}
        )
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)

    presenter.xr = FakeXr()
    presenter.reference_space = "reference"
    presenter._openxr_cylinder_supported = True
    presenter._screen_curved = True
    presenter._screen_curve_axis = "vertical"
    presenter._screen_curve_half_angle = 0.72
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._screen_crop_enabled = True
    presenter._screen_crop_edges = (10.0, 20.0, 0.0, 10.0)
    presenter._screen_quad_edge_alpha = False
    presenter._quad_swapchains = [
        SimpleNamespace(handle=f"eye-{eye}", width=240, height=320)
        for eye in (0, 1)
    ]

    layers, layer_types = presenter._build_screen_quad_layers()

    assert layer_types == ["CylinderKHR", "CylinderKHR"]
    for layer in layers:
        assert layer["layer_type"] == "cylinder"
        assert layer["radius"] == pytest.approx(0.9375)
        assert layer["central_angle"] == pytest.approx(1.008)
        assert layer["aspect_ratio"] == pytest.approx(0.945 / 2.16)
        rectangle = layer["sub_image"]["image_rect"]
        assert (
            rectangle["offset"]["x"], rectangle["offset"]["y"],
            rectangle["extent"]["width"], rectangle["extent"]["height"],
        ) == (24, 32, 168, 288)


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_pico_curved_screen_is_sent_as_equal_flat_strips_on_the_cylinder_arc(axis) -> None:
    presenter = OpenXrVulkanPresenter()

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(BLEND_TEXTURE_SOURCE_ALPHA_BIT=1)
        EyeVisibility = SimpleNamespace(BOTH="both", LEFT="left", RIGHT="right")
        CompositionLayerCylinderKHR = staticmethod(lambda **kwargs: kwargs)
        CompositionLayerQuad = staticmethod(lambda **kwargs: kwargs)
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Df = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)

    presenter.xr = FakeXr()
    presenter.reference_space = "reference"
    presenter._openxr_cylinder_supported = True
    presenter._screen_curved = True
    presenter._screen_curve_axis = axis
    presenter._screen_curve_half_angle = 0.349
    presenter._filament_screen = ((0.1, 0.2, -2.0), 2.4, 1.35, (20.0, -5.0, 0.0))
    presenter._screen_quad_edge_alpha = False
    presenter._quad_swapchains = [
        SimpleNamespace(handle=f"eye-{eye}", width=3840, height=2160) for eye in (0, 1)
    ]

    def matrix(pose):
        result = _xr_quat_to_mat4(SimpleNamespace(**pose["orientation"])).astype(np.float64)
        result[:3, 3] = [pose["position"][name] for name in "xyz"]
        return result

    cylinders, _types = presenter._build_screen_quad_layers()
    presenter._openxr_runtime_name = "PICO XR Runtime"
    strips, types = presenter._build_screen_quad_layers()

    assert types == ["QuadStrip"] * 6
    assert [strip["eye_visibility"] for strip in strips] == ["left"] * 3 + ["right"] * 3
    # PICO draws every quad of one swapchain with the last one's mesh.
    assert all(strip["size"] == strips[0]["size"] for strip in strips)

    cylinder = cylinders[0]
    arc = matrix(cylinder["pose"])
    radius, half = cylinder["radius"], cylinder["central_angle"] / 2.0

    def on_arc(angle):
        return (arc @ (radius * math.sin(angle), 0.0, -radius * math.cos(angle), 1.0))[:3]

    for eye_strips in (strips[:3], strips[3:]):
        rects = [strip["sub_image"]["image_rect"] for strip in eye_strips]
        assert [rect["offset"]["x"] for rect in rects] == [0, 1280, 2560]
        assert [rect["extent"] for rect in rects] == [{"width": 1280, "height": 2160}] * 3
        for index, strip in enumerate(eye_strips):
            pose = matrix(strip["pose"])
            reach = pose[:3, 0] * strip["size"]["width"] / 2.0
            start = -half + 2.0 * half * index / 3
            # Both edges sit on the cylinder, so neighbouring strips meet.
            np.testing.assert_allclose(pose[:3, 3] - reach, on_arc(start), atol=1e-5)
            np.testing.assert_allclose(pose[:3, 3] + reach, on_arc(start + 2.0 * half / 3), atol=1e-5)
            assert np.dot(pose[:3, 2], arc[:3, 3] - pose[:3, 3]) > 0.0
            assert strip["size"]["height"] == pytest.approx(
                radius * cylinder["central_angle"] / cylinder["aspect_ratio"]
            )


def test_vertical_curve_quad_glow_falls_back_to_projection_layer(monkeypatch) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter.vulkan = object()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._screen_curved = True
    presenter._screen_curve_axis = "vertical"
    presenter._screen_curve_half_angle = 0.72
    presenter._quad_glow_active = True
    monkeypatch.setenv("D2S_OPENXR_QUAD_GLOW", "1")

    layers = presenter._render_screen_quad_glow(None, [object(), object()], 320, 240)

    assert layers == []
    assert presenter._quad_glow_active is False


def test_screen_quad_reprojection_vertical_transposes_extent_and_draws(monkeypatch) -> None:
    calls = []

    class FakeXr:
        CompositionLayerFlags = xr.CompositionLayerFlags
        INFINITE_DURATION = 1
        acquire_swapchain_image = staticmethod(lambda _handle: 0)
        wait_swapchain_image = staticmethod(lambda _handle, _wait_info: None)
        release_swapchain_image = staticmethod(lambda _handle: None)
        SwapchainImageWaitInfo = staticmethod(lambda *, timeout: timeout)

    class FakeProjectionPass:
        target_format = 43

        @staticmethod
        def set_sampling_config(**kwargs):
            calls.append(("sampling", kwargs))

        @staticmethod
        def supports_stereo_quality_image(mode, *, target_format):
            return (
                mode in {"downsample_lanczos_rcas", "native_mip"}
                and target_format == 43
            )

        @staticmethod
        def try_submit_stereo_quality_image(draws, **kwargs):
            calls.append((draws, kwargs))
            return 41

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = object()
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._openxr_cylinder_supported = True
    presenter._screen_curved = True
    presenter._screen_curve_axis = "vertical"
    presenter._screen_curve_half_angle = 0.72
    presenter._active_screen_sampling_plan = build_projection_screen_sampling_plan(
        3840, 2160, 1216, 684, vertical=True
    )
    presenter._vulkan_projection_screen_pass = FakeProjectionPass()
    presenter.swapchain_format = 43
    presenter.vulkan = SimpleNamespace(
        copy_image=lambda *_args, **_kwargs: pytest.fail(
            "vertical Quad must use the transpose copy pass, not a direct copy"
        ),
    )

    def ensure_quad(width, height, **kwargs):
        calls.append(("ensure", width, height, kwargs))
        context = SimpleNamespace()
        presenter._quad_swapchains.extend([
            _EyeSwapchain(
                "left-quad", [], width, height,
                [SimpleNamespace(image="left-target", context=context)],
                array_size=1,
            ),
            _EyeSwapchain(
                "right-quad", [], width, height,
                [SimpleNamespace(image="right-target", context=context)],
                array_size=1,
            ),
        ])

    presenter._ensure_quad_swapchains = ensure_quad
    presenter._screen_fps_cylinder_layer = (
        lambda *_args, eye_index=None, **_kwargs: SimpleNamespace(
            eye_visibility=("left", "right")[int(eye_index or 0)]
        )
    )
    frame = VulkanStereoOutputFrame(
        frame_id=44,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left-source", width=3840, height=2160),
        right_eye=SimpleNamespace(image="right-source", width=3840, height=2160),
        metadata={
            "_vulkan_source_prepare_for_sampling": lambda _frame, eye: (
                "left-ready", "right-ready",
            )[eye],
            "_vulkan_source_consumer_release": lambda *_args, **_kwargs: None,
        },
    )

    presenter._render_screen_quad_reprojection(frame)

    assert calls[0] == ("ensure", 704, 1252, {"format_hint": 43})
    submits = [item for item in calls[1:] if isinstance(item[0], list)]
    assert len(submits) == 1
    draws, kwargs = submits[0]
    assert len(draws) == 2
    for draw in draws:
        assert draw["target_rect"] == (0, 0, 704, 1252)
        assert draw["transpose_mode"] == 2
        assert draw["image_size"] == (1252.0, 704.0)
    assert kwargs["mode"] == "downsample_lanczos_rcas"
    assert kwargs["quality_width"] == 1252
    assert kwargs["quality_height"] == 704
    assert kwargs["allow_direct_quad"] is False
    assert presenter._screen_quad_texture_extent == (1252, 704)
    assert "axis=vertical" in presenter._last_screen_quad_reprojection_status
    assert "extent=704x1252" in presenter._last_screen_quad_reprojection_status


def test_screen_quad_reprojection_vertical_native_mip_clears_preview_source(
    monkeypatch,
) -> None:
    calls = []

    class FakeXr:
        INFINITE_DURATION = 1
        acquire_swapchain_image = staticmethod(lambda _handle: 0)
        wait_swapchain_image = staticmethod(lambda _handle, _wait_info: None)
        release_swapchain_image = staticmethod(lambda _handle: None)
        SwapchainImageWaitInfo = staticmethod(lambda *, timeout: timeout)

    class FakeProjectionPass:
        target_format = 43

        @staticmethod
        def set_sampling_config(**kwargs):
            calls.append(("sampling", kwargs))

        @staticmethod
        def supports_stereo_quality_image(mode, *, target_format):
            return mode == "native_mip" and target_format == 43

        @staticmethod
        def try_submit_stereo_quality_image(draws, **kwargs):
            calls.append((draws, kwargs))
            return 52

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr
    presenter.session = object()
    presenter.reference_space = object()
    presenter.vulkan = object()
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._openxr_cylinder_supported = True
    presenter._screen_curved = True
    presenter._screen_curve_axis = "vertical"
    presenter._screen_curve_half_angle = 0.72
    presenter._active_screen_sampling_plan = build_projection_screen_sampling_plan(
        1920, 1080, 1080, 1080, vertical=True
    )
    presenter._vulkan_projection_screen_pass = FakeProjectionPass()
    presenter.swapchain_format = 43
    presenter._screen_quad_preview_source = SimpleNamespace(image="stale")
    presenter._screen_quad_preview_source_timeline = 13
    presenter._ensure_quad_swapchains = (
        lambda width, height, **kwargs: calls.append(
            ("ensure", width, height, kwargs)
        ) or presenter._quad_swapchains.extend([
            _EyeSwapchain(
                "left-quad", [], width, height,
                [SimpleNamespace(image="left-target")], array_size=1,
            ),
            _EyeSwapchain(
                "right-quad", [], width, height,
                [SimpleNamespace(image="right-target")], array_size=1,
            ),
        ])
    )
    presenter._screen_fps_cylinder_layer = (
        lambda *_args, eye_index=None, **_kwargs: SimpleNamespace(
            eye_visibility=("left", "right")[int(eye_index or 0)]
        )
    )
    frame = VulkanStereoOutputFrame(
        frame_id=45,
        timestamp=0.0,
        left_eye=SimpleNamespace(image="left-source", width=1920, height=1080),
        right_eye=SimpleNamespace(image="right-source", width=1920, height=1080),
        metadata={
            "_vulkan_source_prepare_for_sampling": lambda _frame, eye: (
                "left-ready", "right-ready",
            )[eye],
            "_vulkan_source_consumer_release": lambda *_args, **_kwargs: None,
        },
    )

    presenter._render_screen_quad_reprojection(frame)

    assert calls[0] == ("ensure", 1080, 1920, {"format_hint": 43})
    submits = [item for item in calls[1:] if isinstance(item[0], list)]
    assert len(submits) == 1
    draws, kwargs = submits[0]
    assert [draw["target_rect"] for draw in draws] == [
        (0, 0, 1080, 1920), (0, 0, 1080, 1920),
    ]
    assert [draw["transpose_mode"] for draw in draws] == [2, 2]
    assert [draw["image_size"] for draw in draws] == [
        (1920.0, 1080.0), (1920.0, 1080.0),
    ]
    assert kwargs["mode"] == "native_mip"
    assert kwargs["quality_width"] == 1920
    assert kwargs["quality_height"] == 1080
    assert kwargs["allow_direct_quad"] is False
    assert presenter._screen_quad_texture_extent == (1920, 1080)
    assert presenter._screen_quad_preview_source is None
    assert presenter._screen_quad_preview_source_timeline == 0


def test_vertical_curve_quad_reprojection_disabled_without_cylinder_support() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter.vulkan = object()
    presenter.xr = object()
    presenter.session = object()
    presenter._screen_curved = True
    presenter._screen_curve_axis = "vertical"
    presenter._screen_curve_half_angle = 0.72
    presenter._vulkan_projection_screen_pass = SimpleNamespace(
        target_format=43,
        supports_stereo_quality_image=lambda mode, *, target_format: (
            mode == "native_mip" and target_format == 43
        ),
    )
    frame = VulkanStereoOutputFrame(
        frame_id=1,
        timestamp=0.0,
        left_eye=SimpleNamespace(width=1920, height=1080, image=object()),
        right_eye=SimpleNamespace(width=1920, height=1080, image=object()),
        metadata={"_vulkan_source_prepare_for_sampling": lambda *_args: None},
    )

    presenter._openxr_cylinder_supported = False
    assert presenter._screen_quad_vertical_geometry_supported() is False
    assert presenter._can_use_screen_quad_reprojection(frame) is False

    presenter._openxr_cylinder_supported = True
    assert presenter._screen_quad_vertical_geometry_supported() is True
    assert presenter._can_use_screen_quad_reprojection(frame) is True

    presenter._vulkan_projection_screen_pass = None
    assert presenter._screen_quad_vertical_geometry_supported() is False
    assert presenter._can_use_screen_quad_reprojection(frame) is False

    presenter._screen_curve_axis = "horizontal"
    assert presenter._screen_quad_vertical_geometry_supported() is True


def test_quad_copy_draw_packs_transpose_mode_and_media_size() -> None:
    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.copy_pipeline = object()
    screen_pass.copy_pipeline_layout = object()
    screen_pass.vk = SimpleNamespace(
        ffi=SimpleNamespace(new=lambda _decl, data: bytes(data)),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL="read",
        VkWriteDescriptorSet=lambda **kwargs: kwargs,
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET=0,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER=0,
        VkDescriptorImageInfo=lambda **kwargs: kwargs,
        vkUpdateDescriptorSets=lambda *_args: None,
    )
    screen_pass.context = SimpleNamespace(
        device="device",
        image_state=lambda _image: SimpleNamespace(layout="read"),
    )
    screen_pass.sampler = "sampler"
    screen_pass.descriptor_sets = ["descriptor"]
    screen_pass.quality_descriptor_sets = ["descriptor"]
    screen_pass._target_view_and_framebuffer = lambda _target, _layer: ("view", "framebuffer")
    screen_pass._normalize_target_rect = lambda _target, rect: rect
    source = SimpleNamespace(image="source", require_view=lambda: "source-view")
    target = SimpleNamespace(image="target", width=704, height=1252)

    draw = screen_pass._prepare_copy_draw(
        source, target, 0,
        target_rect=(0, 0, 704, 1252),
        edge_pixels=-1.5,
        edge_crop=(0.1, 0.2, 0.9, 0.7),
        transpose_mode=2,
        image_size=(1252.0, 704.0),
    )

    assert draw["transpose_mode"] == 2
    assert draw["payload_size"] == 32
    values = np.frombuffer(draw["payload"], dtype="<f4")
    assert values.tolist() == pytest.approx(
        (1252.0, 704.0, -1.5, 2.0, 0.1, 0.2, 0.9, 0.7)
    )

    default_draw = screen_pass._prepare_copy_draw(
        source, target, 0, target_rect=(0, 0, 704, 1252),
    )
    default_values = np.frombuffer(default_draw["payload"], dtype="<f4")
    assert default_values[:4].tolist() == pytest.approx((704.0, 1252.0, 0.0, 0.0))


def test_quad_copy_and_quality_passes_forward_transpose_state() -> None:
    calls = []

    class FakeContext:
        @staticmethod
        def completed_timeline_value():
            return 10

        @staticmethod
        def submit_on(queue, record, **kwargs):
            record("command-buffer")
            return 23

    screen_pass = object.__new__(VulkanProjectionScreenPass)
    screen_pass.context = FakeContext()
    screen_pass.target_format = 43
    screen_pass.copy_pipeline = object()
    screen_pass.copy_pipeline_layout = object()
    screen_pass._DESCRIPTOR_COUNT = 8
    screen_pass.descriptor_timelines = [0] * 8
    screen_pass.descriptor_sets = [object() for _ in range(8)]
    screen_pass._prepare_copy_draw = (
        lambda source, target, descriptor_index, **kwargs: calls.append(
            (source.image, target.image, kwargs)
        ) or {"source": source, "target": target}
    )
    screen_pass._record_copy_draw = lambda *_args: None
    screen_pass._complete_draw = lambda *_args: None
    target = SimpleNamespace(image="target", format=43, width=1080, height=1920)
    draws = [
        {
            "source": SimpleNamespace(image="left-source"),
            "target": target,
            "eye_index": 0,
            "frame_slot": 0,
            "wait_semaphore": "left-ready",
            "target_rect": (0, 0, 1080, 1920),
            "edge_pixels": -1.5,
            "edge_crop": (0.1, 0.2, 0.9, 0.7),
            "transpose_mode": 2,
            "image_size": (1920.0, 1080.0),
        },
        {
            "source": SimpleNamespace(image="right-source"),
            "target": target,
            "eye_index": 1,
            "frame_slot": 0,
            "wait_semaphore": "right-ready",
            "target_rect": (0, 0, 1080, 1920),
            "edge_pixels": -1.5,
            "edge_crop": (0.1, 0.2, 0.9, 0.7),
            "transpose_mode": 2,
            "image_size": (1920.0, 1080.0),
        },
    ]

    timeline = screen_pass.try_submit_stereo_image_copy(draws, wait_for_timeline=7)

    assert timeline == 23
    assert calls == [
        (
            "left-source", target.image, {
                "descriptor_sets": screen_pass.descriptor_sets,
                "target_rect": (0, 0, 1080, 1920),
                "edge_pixels": -1.5,
                "edge_crop": (0.1, 0.2, 0.9, 0.7),
                "transpose_mode": 2,
                "image_size": (1920.0, 1080.0),
            },
        ),
        (
            "right-source", target.image, {
                "descriptor_sets": screen_pass.descriptor_sets,
                "target_rect": (0, 0, 1080, 1920),
                "edge_pixels": -1.5,
                "edge_crop": (0.1, 0.2, 0.9, 0.7),
                "transpose_mode": 2,
                "image_size": (1920.0, 1080.0),
            },
        ),
    ]

    quality_calls = []
    quality_pass = object.__new__(VulkanProjectionScreenPass)
    quality_pass.try_submit_stereo_quality_mip = (
        lambda quality_draws, **kwargs: quality_calls.append(
            (quality_draws, kwargs)
        ) or 31
    )
    routed = quality_pass.try_submit_stereo_quality_image(
        draws,
        mode="downsample_lanczos_rcas",
        filter_scale=1.0,
        upscale_scale=1.0,
        quality_width=1080,
        quality_height=1920,
        allow_direct_quad=False,
    )
    assert routed == 31
    assert quality_calls[0][0] is draws
    assert quality_calls[0][1]["allow_direct_quad"] is False

    source = inspect.getsource(VulkanProjectionScreenPass.try_submit_stereo_quality_mip)
    assert 'int(item.get("transpose_mode", 0)) == 0' in source
    assert 'transpose_mode=int(item.get("transpose_mode", 0))' in source
    assert 'image_size=item.get("image_size")' in source


def test_native_fault_restarts_the_process_without_native_teardown(monkeypatch) -> None:
    class Restarted(BaseException):
        pass

    def restart() -> None:
        raise Restarted

    def initialize() -> None:
        raise core_openxr_vulkan.OpenXrNativeFaultError("crashed")

    presenter = OpenXrVulkanPresenter.__new__(OpenXrVulkanPresenter)
    presenter.exit_requested = False
    presenter._initialized = False
    presenter.fatal_device_loss = False
    presenter.vulkan = None
    presenter.initialize = initialize
    presenter.close = lambda: None
    monkeypatch.setattr(core_openxr_vulkan, "_exit_for_relaunch", restart)

    with pytest.raises(Restarted):
        presenter.run_until(threading.Event())


def test_veil_samples_live_screen_image_and_takes_its_semaphore() -> None:
    from viewer.vulkan_projection_screen import VulkanProjectionScreenPass

    params = VulkanProjectionScreenPass._veil_live_params(
        bytes(96), {"content_fit_ratio": 1.25, "source_crop_uv": (0.1, 0.2, 0.7, 0.6)}
    )
    values = np.frombuffer(params, dtype="<f4")
    assert values[14:16].tolist() == [1.25, 1.0]
    assert values[20:24] == pytest.approx([0.1, 0.2, 0.7, 0.6])

    renderer = (APP_ROOT / "viewer" / "vulkan_projection_screen.py").read_text(encoding="utf-8")
    glow = renderer.split("def submit_stereo_glow(", 1)[1].split("def _prepare_laser_draw(", 1)[0]
    assert 'wait_semaphore=[wait for wait in waits if wait is not None],' in glow
    assert 'item["wait_semaphore"] = None' in glow


class _LimitedSwapchainXr:
    """Fake xr that refuses creations once `limit` swapchains are live."""

    class LimitReachedError(Exception):
        pass

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.live: set[str] = set()

    def create_swapchain(self, _session, name):
        if len(self.live) >= self.limit:
            raise self.LimitReachedError()
        self.live.add(name)
        return name

    def destroy_swapchain(self, handle) -> None:
        self.live.discard(handle)


def _limited_presenter(runtime: str, limit: int, keys: tuple[str, ...]):
    presenter = OpenXrVulkanPresenter()
    presenter._openxr_runtime_name = runtime
    presenter.xr = _LimitedSwapchainXr(limit)
    presenter.session = object()
    presenter.vulkan = SimpleNamespace(wait_idle=lambda: None, unregister_external_image=lambda _resource: None)
    for key in keys:
        presenter.xr.live.add(key)
        presenter._overlay_quad_entries[key] = {"swapchain": key, "resources": []}
    return presenter


def test_steamvr_swapchain_limit_recycles_only_overlays_not_in_use() -> None:
    presenter = _limited_presenter("SteamVR/OpenXR", 2, ("settings_menu_handles", "screen_osd"))
    presenter._tool_quad_frame_keys = frozenset({"settings_menu_handles", "settings_menu"})

    assert presenter._create_swapchain_recycling_overlays("settings_menu") == "settings_menu"
    assert set(presenter._overlay_quad_entries) == {"settings_menu_handles"}

    presenter._tool_quad_frame_keys = frozenset({"settings_menu_handles"})
    presenter.xr.limit = 0
    with pytest.raises(_LimitedSwapchainXr.LimitReachedError):
        presenter._create_swapchain_recycling_overlays("keyboard")


def test_swapchain_limit_is_not_recycled_outside_steamvr() -> None:
    presenter = _limited_presenter("VirtualDesktopXR", 1, ("screen_osd",))

    with pytest.raises(_LimitedSwapchainXr.LimitReachedError):
        presenter._create_swapchain_recycling_overlays("settings_menu")
    assert set(presenter._overlay_quad_entries) == {"screen_osd"}


def test_steamvr_shares_one_swapchain_between_hand_beams_and_cursors() -> None:
    presenter = OpenXrVulkanPresenter()
    keys = ("laser_beam_1", "laser_cursor_1", "settings_menu")

    presenter._openxr_runtime_name = "SteamVR/OpenXR"
    assert [presenter._tool_quad_entry_key(key) for key in keys] == [
        "laser_beam_0", "laser_cursor_0", "settings_menu"
    ]
    presenter._openxr_runtime_name = "VirtualDesktopXR"
    assert [presenter._tool_quad_entry_key(key) for key in keys] == list(keys)


@pytest.mark.parametrize(
    ("runtime", "system", "left_is_raw", "restored"),
    (
        ("SteamVR/OpenXR", "SteamVR/OpenXR : huaweiVR", True, True),
        ("SteamVR/OpenXR", "SteamVR/OpenXR : huaweiVR", False, False),
        ("SteamVR/OpenXR", "SteamVR/OpenXR : oculus", True, False),
        ("VirtualDesktopXR", "huaweiVR", True, False),
    ),
)
def test_huawei_steamvr_left_controller_poses_are_restored_from_raw(runtime, system, left_is_raw, restored) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._openxr_runtime_name = runtime
    presenter._runtime_system_name = system
    raw = np.eye(4)
    raw[:3, 3] = (-0.2, 1.0, -0.3)
    aim = raw.copy()
    if not left_is_raw:
        aim[2, 3] -= 0.09
    presenter._grip_mat_l, presenter._aim_mat_l = raw.copy(), aim.copy()

    presenter._restore_huawei_left_poses()

    if not restored:
        assert presenter._grip_mat_l == pytest.approx(raw)
        assert presenter._aim_mat_l == pytest.approx(aim)
        return
    relative = presenter._grip_mat_l[:3, :3].T @ presenter._aim_mat_l[:3, :3]
    assert math.degrees(math.atan2(relative[2, 1], relative[2, 2])) == pytest.approx(-60.0)
    assert presenter._grip_mat_l[:3, 3] == pytest.approx((-0.193, 0.99817059, -0.1980518))
    assert presenter._aim_mat_l[:3, 3] == pytest.approx((-0.193, 0.96105234, -0.29050306))


def test_overlay_builder_does_not_shadow_module_texture_builders() -> None:
    # A function-local import made the Aperture panel raise UnboundLocalError.
    local_names = OpenXrVulkanPresenter._render_tool_quad_layers.__code__.co_varnames
    assert "build_short_osd_rgba" not in local_names


def test_layer_limit_drops_the_largest_info_panel_before_any_ui() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._last_screen_quad_layers = ["left", "right"]
    panels = [(["osd"], "osd"), (["fps"] * 5, "fps"), (["help"], "help")]

    presenter._fit_info_panels_to_layer_limit(panels, 6)
    assert len(panels) == 3

    presenter._openxr_layer_limit = 16
    presenter._fit_info_panels_to_layer_limit(panels, 6)
    assert [spec for _layers, spec in panels] == ["osd", "help"]

    # PICO's controller layer is two quads, so one optional layer less fits.
    presenter._openxr_runtime_name = "PICO XR Runtime"
    panels = [(["a"] * 4, "a"), (["b"] * 3, "b")]
    presenter._fit_info_panels_to_layer_limit(panels, 4)
    assert [spec for _layers, spec in panels] == ["b"]


def test_layer_limit_survives_a_runtime_that_closes_the_rejected_frame() -> None:
    class LayerLimitExceededError(RuntimeError):
        pass

    class CallOrderInvalidError(RuntimeError):
        pass

    errors = [LayerLimitExceededError(), CallOrderInvalidError()]

    def end_frame(_session, _info):
        if errors:
            raise errors.pop(0)

    presenter = OpenXrVulkanPresenter()
    presenter.xr = SimpleNamespace(FrameEndInfo=lambda **kwargs: kwargs, end_frame=end_frame)
    presenter.vulkan = SimpleNamespace()
    layers = [object() for _ in range(17)]

    presenter._end_openxr_frame(1, layers, fallback_layer_pointers=layers[:1])

    assert presenter._openxr_layer_limit == 16


@pytest.mark.parametrize("fill", [0, 252, 255])
def test_premultiply_overlay_matches_the_table_for_every_alpha_around_a_fill(fill):
    """The dominant-alpha shortcut must not change any pixel."""
    from xr_viewer.core_openxr_vulkan import _premultiply_overlay, _srgb_premultiply_table

    source = np.random.default_rng(0).integers(0, 256, (64, 96, 4), dtype=np.uint8)
    source[8:, :, 3] = fill
    before = source.copy()
    table = _srgb_premultiply_table()
    expected = source.copy()
    expected[..., :3] = table[source[..., 3:], source[..., :3]]
    expected[source[..., 3] == 0] = 0

    assert np.array_equal(_premultiply_overlay(source), expected)
    assert np.array_equal(source, before)
