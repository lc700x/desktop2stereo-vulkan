from __future__ import annotations

import inspect
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from app_runtime.output_contract import VulkanStereoOutputFrame
from viewer.vulkan_resources import VulkanImageResource
from xr_viewer.core_openxr_vulkan import (
    OpenXrCompositionBuilder,
    OpenXrVulkanPresenter,
    _acquired_swapchain_pair,
)


@pytest.mark.parametrize(("runtime_name", "as_quads"), [("SteamVR/OpenXR", True), ("Oculus", False)])
def test_steamvr_controller_layer_is_one_frustum_filling_quad_per_eye(
    monkeypatch, runtime_name: str, as_quads: bool
) -> None:
    xr = pytest.importorskip("xr")
    monkeypatch.setattr(OpenXrCompositionBuilder, "projection_layer", lambda *_a, **_k: "projection")
    presenter = OpenXrVulkanPresenter()
    presenter._openxr_runtime_name = runtime_name
    presenter.xr = xr
    presenter.reference_space = None
    # Eye turned 90 degrees to the left (about +Y), with an asymmetric frustum.
    half = np.sqrt(0.5)
    view = SimpleNamespace(
        pose=xr.Posef(
            orientation=xr.Quaternionf(x=0.0, y=half, z=0.0, w=half),
            position=xr.Vector3f(x=1.0, y=2.0, z=3.0),
        ),
        fov=xr.Fovf(angle_left=-np.pi / 4, angle_right=np.arctan(0.5), angle_up=np.pi / 4, angle_down=-np.pi / 4),
    )
    swapchain = SimpleNamespace(handle=xr.Swapchain(), width=64, height=32, array_size=1)

    layer = presenter._controller_overlay_layer([view, view], [swapchain, swapchain])

    if not as_quads:
        assert layer == "projection"
        return
    assert [quad.eye_visibility for quad in layer] == [xr.EyeVisibility.LEFT, xr.EyeVisibility.RIGHT]
    distance = presenter._CONTROLLER_QUAD_DISTANCE_M
    quad = layer[0]
    assert (quad.size.width, quad.size.height) == pytest.approx((1.5 * distance, 2.0 * distance))
    # Forward is -X after the turn; the narrower right edge pulls the centre left (+Z).
    assert (quad.pose.position.x, quad.pose.position.y, quad.pose.position.z) == pytest.approx(
        (1.0 - distance, 2.0, 3.0 + 0.25 * distance)
    )


def test_quad_glow_is_opt_in(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_QUAD_GLOW", raising=False)
    assert not OpenXrVulkanPresenter()._screen_quad_glow_requested

    monkeypatch.setenv("D2S_OPENXR_QUAD_GLOW", "1")
    assert OpenXrVulkanPresenter()._screen_quad_glow_requested


def test_nvidia_static_controller_guide_uses_openxr_quad(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._rocm_backend = False
    presenter._vulkan_controller_proxy_enabled = False
    presenter._vulkan_msdf_quad_renderer = object()
    presenter.filament_bridge = SimpleNamespace(controller_guide_abi_available=True)

    presenter._configure_controller_guide_quad_fallback()

    assert presenter._controller_guide_quad_fallback is True


def test_ready_full_controller_projection_does_not_force_screen_projection() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_eye_composition_available = True
    presenter._vulkan_controller_proxy_enabled = False
    presenter._controller_input_disabled = False
    presenter.filament_bridge = SimpleNamespace(controller_overlay_abi_available=True)
    presenter._frame_now = 5.0
    presenter._grip_mat_l = np.eye(4)
    presenter._grip_mat_r = None
    presenter._laser_last_move_l = 5.0
    presenter._controller_guide_quad_fallback = False
    presenter._controller_guide_diagnostics = {}

    assert presenter._controller_overlay_requires_projection_screen() is False

    presenter._controller_eye_composition_available = False
    assert presenter._controller_overlay_requires_projection_screen() is True


def test_full_controller_projection_is_inserted_before_foreground_tool_quads() -> None:
    presenter = OpenXrVulkanPresenter()
    screen_quad, guide_quad, foreground_menu_quad = object(), object(), object()
    controller_projection = object()
    presenter._last_quad_layers = [screen_quad, guide_quad, foreground_menu_quad]
    presenter._foreground_quad_count = 1

    ordered = presenter._order_quad_and_controller_layers(controller_projection)

    assert ordered == [screen_quad, guide_quad, controller_projection, foreground_menu_quad]


def test_full_controller_projection_renders_both_eye_swapchains(monkeypatch) -> None:
    acquired: list[object] = []
    selected_eyes: list[int] = []
    rendered: list[tuple[int, int]] = []

    @contextmanager
    def acquire(_xr, swapchain):
        acquired.append(swapchain.handle)
        yield int(swapchain.handle)

    class Bridge:
        def set_active_eye(self, eye_index: int) -> None:
            selected_eyes.append(eye_index)

        def render_controller_overlay_eye(self, eye_index: int, image_index: int) -> None:
            rendered.append((eye_index, image_index))

    monkeypatch.setattr("xr_viewer.core_openxr_vulkan._acquired_swapchain_image", acquire)
    monkeypatch.setattr("xr_viewer.core_openxr_vulkan._update_filament_camera", lambda *_a, **_k: None)
    monkeypatch.setattr(
        OpenXrCompositionBuilder,
        "projection_layer",
        lambda _self, views, swapchains, **_kwargs: (views, swapchains),
    )
    presenter = OpenXrVulkanPresenter()
    presenter._controller_eye_composition_available = True
    presenter._controller_eye_composition_swapchains = [
        SimpleNamespace(handle=0), SimpleNamespace(handle=1)
    ]
    presenter.filament_bridge = Bridge()
    presenter._profile_near_plane = 0.05
    presenter._profile_far_plane = 100.0
    presenter._controller_composition_layer_logged = False
    presenter.xr = SimpleNamespace(
        CompositionLayerFlags=SimpleNamespace(BLEND_TEXTURE_SOURCE_ALPHA_BIT=7)
    )
    presenter.reference_space = object()

    layer = presenter._render_controller_composition_layer([object(), object()])

    assert layer is not None
    assert acquired == [0, 1]
    assert selected_eyes == [0, 1]
    assert rendered == [(0, 0), (1, 1)]


def test_failed_full_controller_projection_disables_quad_split_for_next_frame(
    monkeypatch,
) -> None:
    @contextmanager
    def acquire(_xr, swapchain):
        yield int(swapchain.handle)

    class Bridge:
        def set_active_eye(self, _eye_index: int) -> None:
            pass

        def render_controller_overlay_eye(self, eye_index: int, _image_index: int) -> None:
            if eye_index == 1:
                raise RuntimeError("right eye render failed")

    monkeypatch.setattr("xr_viewer.core_openxr_vulkan._acquired_swapchain_image", acquire)
    monkeypatch.setattr("xr_viewer.core_openxr_vulkan._update_filament_camera", lambda *_a, **_k: None)
    presenter = OpenXrVulkanPresenter()
    presenter._controller_eye_composition_available = True
    presenter._controller_eye_composition_swapchains = [
        SimpleNamespace(handle=0), SimpleNamespace(handle=1)
    ]
    presenter.filament_bridge = Bridge()
    presenter._profile_near_plane = 0.05
    presenter._profile_far_plane = 100.0
    presenter.xr = SimpleNamespace()
    presenter.reference_space = object()

    assert presenter._render_controller_composition_layer([object(), object()]) is None
    assert presenter._controller_eye_composition_available is False


def _lazy_controller_presenter(monkeypatch, created: list, *, fail: bool = False):
    @contextmanager
    def acquire(_xr, swapchain):
        yield 0

    def create_swapchain(width, height, **_kwargs):
        created.append((width, height))
        if fail:
            raise RuntimeError("out of device memory")
        return SimpleNamespace(handle=len(created), images=[], width=width, height=height)

    monkeypatch.setattr("xr_viewer.core_openxr_vulkan._acquired_swapchain_image", acquire)
    monkeypatch.setattr("xr_viewer.core_openxr_vulkan._update_filament_camera", lambda *_a, **_k: None)
    monkeypatch.setattr(OpenXrCompositionBuilder, "projection_layer", lambda *_a, **_k: "controller-layer")
    presenter = OpenXrVulkanPresenter()
    presenter._create_projection_swapchain = create_swapchain
    presenter._destroy_projection_swapchain = lambda _eye: None
    presenter._can_skip_filament_background = lambda: True
    presenter.swapchains = [SimpleNamespace(width=64, height=32), SimpleNamespace(width=64, height=32)]
    presenter.swapchain_format = 43
    presenter._controller_brand = SimpleNamespace(left_glb="left", right_glb="right")
    presenter.xr = SimpleNamespace(CompositionLayerFlags=SimpleNamespace(BLEND_TEXTURE_SOURCE_ALPHA_BIT=7))
    presenter.reference_space = object()
    presenter.filament_bridge = SimpleNamespace(
        controller_abi_available=True,
        controller_eye_composition_layer_abi_available=True,
        set_active_eye=lambda _eye: None,
        create_controller_overlay_eye_swapchain=lambda *_a, **_k: None,
        render_controller_overlay_eye=lambda *_a: None,
    )
    presenter._initialize_controller_eye_composition_layers(presenter.filament_bridge)
    return presenter


def test_controller_layer_is_allocated_on_first_visible_controller(monkeypatch) -> None:
    created: list = []
    presenter = _lazy_controller_presenter(monkeypatch, created)
    views = [object(), object()]

    # Available before allocation, so the screen stays on its own Quad/Cylinder.
    assert presenter._controller_eye_composition_available is True
    presenter._filament_controller_overlay_empty = True
    assert presenter._render_controller_composition_layer(views) is None
    assert created == []

    presenter._filament_controller_overlay_empty = False
    assert presenter._render_controller_composition_layer(views) == "controller-layer"
    assert presenter._render_controller_composition_layer(views) == "controller-layer"
    assert created == [(64, 32), (64, 32)]

    presenter._filament_controller_overlay_empty = True
    assert presenter._render_controller_composition_layer(views) is None


def test_controller_layer_allocation_failure_returns_screen_to_projection(monkeypatch) -> None:
    created: list = []
    presenter = _lazy_controller_presenter(monkeypatch, created, fail=True)
    presenter._filament_controller_overlay_empty = False

    assert presenter._render_controller_composition_layer([object(), object()]) is None
    assert presenter._controller_eye_composition_available is False
    assert presenter._controller_eye_composition_swapchains == []


def test_projection_skip_ignores_tracked_grip_without_visible_overlay() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._screen_quad_reprojection_active = True
    presenter._last_screen_quad_layers = ["screen"]
    presenter._filament_controller_overlay_empty = True
    presenter._filament_glow_mode = "off"
    presenter._grip_mat_l = None
    presenter._grip_mat_r = np.eye(4)
    presenter._frame_now = 100.0
    presenter._laser_last_move_r = 0.0  # tracked but idle

    assert presenter._can_skip_projection_layer_for_quad() is True

    presenter._filament_controller_overlay_empty = False
    assert presenter._can_skip_projection_layer_for_quad() is False


@pytest.mark.parametrize("mode", ["off", "surround", "glow", "veil"])
def test_world_glow_routes_screen_by_occlusion(mode) -> None:
    """Glow/Veil keep the screen in its Quad/Cylinder layer while the effect
    renders separately in the eye Projection layer behind the screen."""
    presenter = OpenXrVulkanPresenter()
    presenter.swapchains = [SimpleNamespace(handle=object()), SimpleNamespace(handle=object())]
    presenter.xr = SimpleNamespace(
        acquire_swapchain_image=lambda _handle: pytest.fail(
            "Quad screen path must not acquire a projection image"
        )
    )
    presenter._screen_quad_reprojection_requested = True
    presenter._last_screen_quad_layers = [object(), object()]
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._set_filament_glow_mode(mode)
    presenter._can_skip_projection_layer_for_quad = lambda: True
    metrics = {}
    presenter._on_breakdown_inc = lambda name, count: metrics.__setitem__(name, count)

    assert presenter._render_projection_layer([object(), object()], None) is None
    assert not presenter._projection_busy.is_set()
    assert metrics["openxr_reused_screen_frame"] == 1
    source = inspect.getsource(OpenXrVulkanPresenter._render_projection_layer)
    assert "glow_requires_projection" not in source
    assert "and (not controller_depth_overlay or passthrough_quad_screen)" in source


@pytest.mark.parametrize("mode", ["glow", "veil"])
def test_glow_and_veil_keep_projection_layer_with_quad_screen(mode) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._screen_quad_reprojection_active = True
    presenter._last_screen_quad_layers = ["screen"]
    presenter._filament_controller_overlay_empty = True
    presenter._filament_glow_mode = mode
    presenter._quad_glow_active = False

    assert presenter._can_skip_projection_layer_for_quad() is False


def test_authored_dark_room_skips_empty_filament_background_during_projection() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._filament_profile_data = {"dark_room_background": True}
    presenter.filament_bridge = SimpleNamespace(controller_overlay_abi_available=True)
    presenter._filament_background_frame_count = 8

    assert presenter._can_skip_filament_background()


def test_quad_only_preview_uses_the_source_still_visible_in_the_headset() -> None:
    presenter = OpenXrVulkanPresenter()
    image = VulkanImageResource(None, object(), None, 960, 540, 43, 0, 0, 0, 0)
    displayed = VulkanStereoOutputFrame(
        frame_id=2, timestamp=0.0, left_eye=image, right_eye=image, metadata={},
    )
    skipped = VulkanStereoOutputFrame(
        frame_id=3, timestamp=0.0, left_eye=image, right_eye=image, metadata={},
    )
    presenter._displayed_output = displayed
    presenter._screen_quad_reprojection_frame_id = displayed.frame_id
    submitted = []
    presenter._submit_xr_left_eye_preview = lambda *args, **kwargs: submitted.append((args, kwargs))

    views = [object(), object()]
    presenter._submit_quad_only_preview(views, skipped)

    assert submitted == [((displayed, None, views, 0), {"screen_in_projection": False})]


@pytest.mark.parametrize("slot_available", [True, False])
def test_quad_keeps_sampled_extent_when_screen_temporarily_leaves_view(slot_available) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._can_use_screen_quad_reprojection = lambda _frame: True
    presenter._screen_quad_sampled_texture_requested = True
    presenter._screen_quad_texture_extent = (3072, 1728)
    presenter._screen_quad_sampling_mode = "downsample_lanczos_rcas"
    presenter._active_screen_sampling_plan = SimpleNamespace(quality_size=None)
    presenter._last_screen_quad_layers = [object(), object()]
    reused = []
    presenter._reuse_screen_quad_layers = lambda: reused.append(True)
    presenter._quad_swapchains = [SimpleNamespace(handle=eye, resources=[object()]) for eye in (0, 1)]
    presenter.xr = SimpleNamespace(
        acquire_swapchain_image=lambda _handle: 0,
        wait_swapchain_image=lambda *_args: None,
        release_swapchain_image=lambda _handle: None,
        SwapchainImageWaitInfo=lambda **kwargs: kwargs,
        INFINITE_DURATION=1,
    )
    ensured = []
    presenter._ensure_quad_swapchains = lambda width, height, **_kwargs: ensured.append((width, height))
    presenter._build_screen_quad_layers = lambda: ([object(), object()], ["Quad", "Quad"])
    presenter._vulkan_projection_screen_pass = SimpleNamespace(
        target_format=43,
        supports_stereo_quality_image=lambda *_args, **_kwargs: True,
        screen_quad_quality_slot_available=lambda *_args: slot_available,
        try_submit_stereo_quality_image=lambda *_args, **_kwargs: 7,
    )
    image = SimpleNamespace(width=3840, height=2160)
    frame = VulkanStereoOutputFrame(
        frame_id=1, timestamp=0.0, left_eye=image, right_eye=image,
        metadata={"_vulkan_source_prepare_for_sampling": lambda *_args: None},
    )

    presenter._render_screen_quad_reprojection(frame)

    if slot_available:
        assert ensured == [(3072, 1728)]
        assert frame.metadata["_vulkan_consumer_release_timeline"] == 7
    else:
        assert ensured == []
        assert reused == [True]
        assert "_vulkan_consumer_release_timeline" not in frame.metadata


@pytest.mark.parametrize("layer_settings", [False, True])
def test_quad_publishes_the_footprint_size_as_the_source_limit(layer_settings) -> None:
    published = []
    presenter = OpenXrVulkanPresenter(on_source_fit_size=published.append)
    presenter._can_use_screen_quad_reprojection = lambda _frame: True
    presenter._screen_quad_sampled_texture_requested = True
    presenter._composition_layer_settings_supported = layer_settings
    # The plan is made from the full-size frame, even when a resized one arrives.
    presenter._active_screen_sampling_plan = SimpleNamespace(
        quality_size=(1216, 684), source_width=3840, source_height=2160
    )
    presenter._quad_swapchains = [SimpleNamespace(handle=eye, resources=[object()]) for eye in (0, 1)]
    presenter.xr = SimpleNamespace(
        acquire_swapchain_image=lambda _handle: 0,
        wait_swapchain_image=lambda *_args: None,
        release_swapchain_image=lambda _handle: None,
        SwapchainImageWaitInfo=lambda **kwargs: kwargs,
        INFINITE_DURATION=1,
    )
    presenter.vulkan = SimpleNamespace(copy_image=lambda *_args, **_kwargs: 7)
    ensured = []
    presenter._ensure_quad_swapchains = lambda width, height, **_kwargs: ensured.append((width, height))
    presenter._build_screen_quad_layers = lambda: ([object(), object()], ["Quad", "Quad"])
    modes = []
    presenter._vulkan_projection_screen_pass = SimpleNamespace(
        target_format=43,
        supports_stereo_quality_image=lambda *_args, **_kwargs: True,
        screen_quad_quality_slot_available=lambda *_args: True,
        try_submit_stereo_quality_image=lambda _draws, **kwargs: modes.append(kwargs["mode"]) or 7,
    )
    frame_ids = iter(range(1, 10))

    def render(width, height):
        image = SimpleNamespace(width=width, height=height, image="source")
        presenter._render_screen_quad_reprojection(
            VulkanStereoOutputFrame(
                frame_id=next(frame_ids), timestamp=0.0, left_eye=image, right_eye=image,
                metadata={
                    "_vulkan_source_prepare_for_sampling": lambda *_args: None,
                    "_vulkan_source_consumer_release": lambda *_args, **_kwargs: None,
                },
            )
        )

    render(3840, 2160)
    assert published == [(1216, 684)]
    assert ensured[-1] == ((3840, 2160) if layer_settings else (1216, 684))

    if not layer_settings:
        # A resized source keeps the sharpening pass and cannot shrink the limit.
        render(1216, 684)
        assert modes[-1] == "downsample_lanczos_rcas"
        assert published == [(1216, 684)]

    # A rebuilt Quad publishes again, even if only a resized frame is left
    # (an idle desktop sends no new one).
    presenter._quad_swapchains.clear()
    presenter._destroy_quad_swapchains()
    assert published[-1] is None
    presenter._quad_swapchains = [SimpleNamespace(handle=eye, resources=[object()]) for eye in (0, 1)]
    presenter._active_screen_sampling_plan = SimpleNamespace(
        quality_size=(1824, 1026), source_width=3840, source_height=2160
    )
    render(1216, 684)
    assert published[-1] == (1824, 1026)
    assert ensured[-1] == ((1216, 684) if layer_settings else (1824, 1026))


def test_quad_source_limit_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("D2S_OPENXR_SOURCE_FIT", "0")
    published = []
    presenter = OpenXrVulkanPresenter(on_source_fit_size=published.append)

    presenter._publish_source_fit((1216, 684))

    assert published == []


def test_stereo_swapchain_pair_only_releases_images_that_were_waited() -> None:
    eyes = tuple(SimpleNamespace(handle=eye, resources=[]) for eye in (0, 1))
    released = []

    def wait_for_eye(handle, _info):
        if handle == 1:
            raise TimeoutError("right eye is unavailable")

    xr = SimpleNamespace(
        acquire_swapchain_image=lambda _handle: 0,
        wait_swapchain_image=wait_for_eye,
        release_swapchain_image=released.append,
        SwapchainImageWaitInfo=lambda **kwargs: kwargs,
        INFINITE_DURATION=1,
    )
    with pytest.raises(TimeoutError), _acquired_swapchain_pair(xr, eyes):
        pytest.fail("Both eye images must be ready before rendering")
    assert released == [0]


def test_desktop_feather_slider_drives_the_screen_quad_feather() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.set_tab("screen")

    presenter._apply_desktop_settings_action("screen:feather", 15.0)
    assert presenter._screen_feather == pytest.approx(0.15)
    assert presenter._settings_menu_values["screen:feather"] == pytest.approx(15.0)

    presenter._apply_desktop_settings_action("screen:feather", 0.0)
    assert presenter._screen_feather == 0.0


@pytest.mark.parametrize(("idle_seconds", "skips"), ((0.0, False), (30.0, True)))
def test_moving_controller_brings_projection_back_to_refresh_visibility(idle_seconds, skips) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._screen_quad_reprojection_active = True
    presenter._last_screen_quad_layers = ["screen"]
    presenter._screen_curved = False
    presenter._filament_glow_mode = "off"
    presenter._filament_controller_overlay_empty = True
    presenter._grip_mat_l = None
    presenter._grip_mat_r = np.eye(4)
    presenter._frame_now = 100.0
    presenter._laser_last_move_r = 100.0 - idle_seconds

    assert presenter._can_skip_projection_layer_for_quad() is skips


@pytest.mark.parametrize(
    ("runtime", "separate_layer"), (("PICO XR Runtime", False), ("SteamVR/OpenXR", True))
)
def test_pico_runtime_gets_no_second_projection_layer(monkeypatch, runtime, separate_layer) -> None:
    presenter = _lazy_controller_presenter(monkeypatch, [])
    presenter._openxr_runtime_name = runtime

    presenter._initialize_controller_eye_composition_layers(presenter.filament_bridge)

    assert presenter._controller_eye_composition_available is separate_layer


@pytest.mark.parametrize(("idle_seconds", "shown"), ((0.0, True), (30.0, False)))
def test_b_tooltip_hides_with_the_idle_right_controller(idle_seconds, shown) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_brand = None
    presenter._controller_calibration_rotation_deg = 0.0
    presenter._grip_mat_r = _right_grip_pitched(_FACE_TO_HEAD_DEG)
    presenter._head_position_w = np.asarray((0.0, 0.3, 0.4))
    presenter._frame_now = 100.0
    presenter._laser_last_move_r = 100.0 - idle_seconds

    assert (presenter._controller_guide_geometry() is not None) is shown


# Pitches the fallback face normal (0, 0.8, -0.6) to point along +Z.
_FACE_TO_HEAD_DEG = 126.87


def _right_grip_pitched(degrees: float) -> np.ndarray:
    grip = np.eye(4)
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    grip[1:3, 1:3] = ((c, -s), (s, c))
    return grip


@pytest.mark.parametrize(
    ("turned_away_deg", "shown"),
    ((0.0, True), (40.0, True), (-40.0, True), (60.0, False), (-60.0, False), (180.0, False)),
)
def test_b_tooltip_needs_the_button_face_upright_toward_the_head(turned_away_deg, shown) -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._controller_brand = None
    presenter._controller_calibration_rotation_deg = 0.0
    presenter._grip_mat_r = _right_grip_pitched(_FACE_TO_HEAD_DEG + turned_away_deg)
    presenter._head_position_w = np.asarray((0.0, 0.3, 0.4))

    assert (presenter._controller_guide_geometry() is not None) is shown
