from contextlib import ExitStack
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ("locked_extent", "expected_extent"),
    ((None, (1024, 576)), ((960, 540), (960, 540))),
)
def test_screen_quad_minifies_to_the_runtime_limit_or_locked_extent(monkeypatch, locked_extent, expected_extent):
    from utils.screen_resolution_policy import build_projection_screen_sampling_plan
    from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter

    monkeypatch.setenv("D2S_OPENXR_SCREEN_QUAD_FULL_SOURCE", "0")
    monkeypatch.setenv("D2S_OPENXR_SCREEN_QUAD_SAMPLED_TEXTURE", "1")
    presenter = OpenXrVulkanPresenter()
    presenter._active_screen_sampling_plan = build_projection_screen_sampling_plan(3840, 2160, 3840, 2160)
    presenter._screen_quad_texture_extent = locked_extent
    presenter._screen_quad_max_extent = (1024, 768)
    checked = []
    presenter._vulkan_projection_screen_pass = SimpleNamespace(
        target_format=43,
        supports_stereo_quality_image=lambda mode, **_kwargs: checked.append(mode) or True,
    )
    monkeypatch.setattr(presenter, "_can_use_screen_quad_reprojection", lambda _frame: True)
    monkeypatch.setattr(
        presenter, "_ensure_quad_swapchains", lambda w, h, **_kwargs: checked.append((w, h))
    )
    eye = SimpleNamespace(width=3840, height=2160)
    frame = SimpleNamespace(frame_id=1, left_eye=eye, right_eye=eye)

    with pytest.raises(RuntimeError, match="screen Quad swapchains are unavailable"):
        presenter._render_screen_quad_reprojection(frame)

    assert checked == ["downsample_lanczos_rcas", expected_extent]


@pytest.mark.parametrize(
    ("target_width", "target_height"),
    ((48, 32), (96, 72)),
)
def test_stereo_minification_integrates_the_destination_pixel_footprint(
    monkeypatch, target_width, target_height
):
    np = pytest.importorskip("numpy")
    pytest.importorskip("vulkan")
    from viewer.vulkan_context import VulkanCapabilityError, VulkanContext, VulkanUnavailableError
    from viewer.vulkan_projection_screen import VulkanProjectionScreenPass
    from viewer.vulkan_resources import VulkanHostImage, VulkanHostReadbackBuffer, VulkanTransientImage

    monkeypatch.setenv("D2S_VULKAN_PROJECTION_RCAS_SHARPNESS", "0")
    try:
        context = VulkanContext.create()
    except (VulkanCapabilityError, VulkanUnavailableError) as exc:
        pytest.skip(f"Compatible Vulkan device unavailable: {exc}")

    with context, ExitStack() as resources:
        fmt = context.vk.VK_FORMAT_R8G8B8A8_UNORM
        upload = VulkanHostImage(context, 128, 96, format=fmt, label="minification-upload")
        resources.callback(upload.close)
        readback = VulkanHostReadbackBuffer(context, target_width, target_height, label="minification-readback")
        resources.callback(readback.close)
        draws = []
        for eye_index in range(2):
            source = VulkanTransientImage(context, 128, 96, format=fmt, label=f"minification-source-{eye_index}")
            resources.callback(source.close)
            target = VulkanTransientImage(context, target_width, target_height, format=fmt, label=f"minification-target-{eye_index}")
            resources.callback(target.close)
            rgba = np.full((96, 128, 4), 255, dtype=np.uint8)
            rgba[:, :, :3] = ((np.arange(128) + eye_index) % 2)[None, :, None] * 255
            upload.upload(rgba)
            context.wait_for_timeline(context.copy_image(upload.resource, source.resource, destination_sampled=True))
            draws.append({
                "source": source.resource,
                "target": target.resource,
                "target_rect": (0, 0, target_width, target_height),
                "eye_index": eye_index,
                "frame_slot": 0,
                "wait_semaphore": None,
            })
        quality = VulkanProjectionScreenPass(context, fmt)
        resources.callback(quality.close)
        timeline = quality.try_submit_stereo_quality_image(
            draws, mode="downsample_lanczos_rcas", filter_scale=128 / target_width,
            upscale_scale=1.0, quality_width=target_width, quality_height=target_height,
        )
        assert timeline is not None
        context.wait_for_timeline(timeline)

        # Periodic one-pixel lines, integrated over every fractional source interval.
        edges = np.linspace(0, 128, target_width + 1)
        white_coverage = np.floor(edges / 2) + np.clip(edges % 2 - 1, 0, 1)
        left = 255 * np.diff(white_coverage) / np.diff(edges)
        for draw, expected in zip(draws, (left, 255 - left), strict=True):
            context.wait_for_timeline(context.copy_image_to_host_buffer(draw["target"], readback))
            rgba = readback.read_rgba()
            assert np.max(np.abs(rgba[..., :3] - expected[None, :, None])) <= 2
            assert np.all(rgba[..., 3] == 255)


def test_preview_overlay_preserves_transparent_source_alpha(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("vulkan")
    from viewer.vulkan_context import VulkanCapabilityError, VulkanContext, VulkanUnavailableError
    from viewer.vulkan_projection_screen import VulkanProjectionScreenPass
    from viewer.vulkan_resources import VulkanHostImage, VulkanHostReadbackBuffer, VulkanTransientImage

    try:
        context = VulkanContext.create()
    except (VulkanCapabilityError, VulkanUnavailableError) as exc:
        pytest.skip(f"Compatible Vulkan device unavailable: {exc}")

    with context, ExitStack() as resources:
        vk = context.vk
        fmt = vk.VK_FORMAT_R8G8B8A8_UNORM
        upload = VulkanHostImage(context, 16, 16, format=fmt, label="preview-callout-upload")
        resources.callback(upload.close)
        source = VulkanTransientImage(context, 16, 16, format=fmt, label="preview-callout-source")
        resources.callback(source.close)
        target = VulkanTransientImage(context, 64, 64, format=fmt, label="preview-callout-target")
        resources.callback(target.close)
        readback = VulkanHostReadbackBuffer(context, 64, 64, label="preview-callout-readback")
        resources.callback(readback.close)

        rgba = np.full((16, 16, 4), 255, dtype=np.uint8)
        rgba[..., 3] = 0
        rgba[6:10, 6:10, :3] = (240, 40, 20)
        rgba[6:10, 6:10, 3] = 255
        upload.upload(rgba)
        context.wait_for_timeline(
            context.copy_image(upload.resource, source.resource, destination_sampled=True)
        )
        preview_source = source.resource
        clear_timeline = context.clear_color_image(
            target.image, (0.0, 0.0, 0.0, 1.0)
        )

        view_projection = np.eye(4, dtype=np.float32).reshape(-1, order="F")
        push_constants = np.concatenate((
            view_projection,
            np.asarray((0.0, 0.0, 0.0, 0.0), dtype=np.float32),
            np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32),
            np.asarray((0.0, 1.0, 0.0, 0.0), dtype=np.float32),
            np.asarray((0.5, 0.5, 0.0, 0.0), dtype=np.float32),
            np.asarray((0.0, 0.0, 0.0, 0.0), dtype=np.float32),
        )).astype("<f4", copy=False).tobytes()
        projection = VulkanProjectionScreenPass(context, fmt)
        resources.callback(projection.close)
        timeline = projection.submit_overlay_quads(
            target.resource,
            [
                {
                    "source": preview_source,
                    "push_constants": push_constants,
                    "source_crop_uv": (0.0, 0.0, 1.0, 1.0),
                    "content_fit_ratio": 1.0,
                    "edge_softening": False,
                }
            ],
            wait_for_timeline=clear_timeline,
        )
        context.wait_for_timeline(
            context.copy_image_to_host_buffer(
                target.resource, readback, wait_for_timeline=timeline
            )
        )
        rendered = readback.read_rgba()

        # Transparent texels are white by design to avoid dark colour fringes.
        # The preview pipeline must still use their zero alpha rather than
        # producing the solid white Quad reported in the desktop preview.
        assert np.max(rendered[20:27, 20:44, :3]) <= 2
        assert np.max(rendered[20:28, 20:44, :3]) <= 80
        assert int(rendered[32, 32, 0]) >= 200
        assert int(rendered[32, 32, 1]) <= 80


@pytest.mark.parametrize("mode", ("downsample_lanczos_rcas", "native_mip"))
def test_soft_screen_edge_fades_alpha_only_and_leaves_no_dark_pixels(mode):
    np = pytest.importorskip("numpy")
    pytest.importorskip("vulkan")
    from viewer.vulkan_context import VulkanCapabilityError, VulkanContext, VulkanUnavailableError
    from viewer.vulkan_projection_screen import VulkanProjectionScreenPass
    from viewer.vulkan_resources import VulkanHostImage, VulkanHostReadbackBuffer, VulkanTransientImage

    try:
        context = VulkanContext.create()
    except (VulkanCapabilityError, VulkanUnavailableError) as exc:
        pytest.skip(f"Compatible Vulkan device unavailable: {exc}")

    width, height = (480, 270) if mode == "downsample_lanczos_rcas" else (960, 540)
    colour = np.array((200, 120, 60), dtype=np.int16)
    with context, ExitStack() as resources:
        fmt = context.vk.VK_FORMAT_R8G8B8A8_UNORM
        upload = VulkanHostImage(context, 960, 540, format=fmt, label="feather-upload")
        resources.callback(upload.close)
        rgba = np.full((540, 960, 4), 255, dtype=np.uint8)
        rgba[..., :3] = colour
        upload.upload(rgba)
        readback = VulkanHostReadbackBuffer(context, width, height, label="feather-readback")
        resources.callback(readback.close)
        sources, targets = [], []
        for eye in range(2):
            source = VulkanTransientImage(context, 960, 540, format=fmt, label=f"feather-source-{eye}")
            resources.callback(source.close)
            context.wait_for_timeline(context.copy_image(upload.resource, source.resource, destination_sampled=True))
            sources.append(source)
            target = VulkanTransientImage(context, width, height, format=fmt, label=f"feather-target-{eye}")
            resources.callback(target.close)
            targets.append(target)
        screen_pass = VulkanProjectionScreenPass(context, fmt)
        resources.callback(screen_pass.close)

        def render(frame_slot, edge_pixels):
            draws = [{
                "source": sources[eye].resource, "target": targets[eye].resource,
                "target_rect": (0, 0, width, height), "eye_index": eye, "frame_slot": frame_slot,
                "wait_semaphore": None, "edge_pixels": edge_pixels,
            } for eye in range(2)]
            timeline = screen_pass.try_submit_stereo_quality_image(
                draws, mode=mode, filter_scale=960 / width, upscale_scale=1.0,
                quality_width=width, quality_height=height,
            )
            assert timeline is not None
            context.wait_for_timeline(timeline)
            images = []
            for target in targets:
                context.wait_for_timeline(context.copy_image_to_host_buffer(target.resource, readback))
                images.append(readback.read_rgba().astype(np.int16))
            return images

        # Soft, hard, soft again: the mip cache has to follow the toggle.
        band = 0.14 * height
        first, hard, again = render(0, -band), render(1, 1.5), render(2, -band)

        for soft in (*first, *again):
            # The colour never darkens or shifts anywhere; only the alpha fades.
            assert np.max(np.abs(soft[..., :3] - colour)) <= 3
            alpha = soft[..., 3]
            assert np.all(alpha[height // 3:2 * height // 3, width // 3:2 * width // 3] == 255)
            assert np.max(alpha[:, 0]) <= 2 and np.max(alpha[0, :]) <= 2
            for line in (alpha[height // 2, : width // 2], alpha[: height // 2, width // 2]):
                steps = np.diff(line)
                assert steps.min() >= -1 and steps.max() <= 4 * 255 / band
            # Rounded corner: as far in as a mid-edge pixel that already shows.
            inset = int(band / 2)
            assert alpha[inset, inset] <= 2 < alpha[height // 2, inset]
        for plain in hard:
            assert np.all(plain[4:-4, 4:-4, 3] == 255)
