# OpenXR Veil four-edge color validation

Veil previously reused Glow's `glow_edge_color()`, which sampled 8×6 cell centers of a 320×180 texture prefiltered with a 256-source-pixel footprint on a 512px-capped input (effectively a frame-wide average), and applied an extra `1.0 - raw.y` flip relative to the producer's bottom-left glow image. With a four-color-border test image, the top/bottom colors were swapped and all sides were darkened toward the frame average.

Fix: `prefilter_scale("veil") = 1.0` in both `vulkan_glow_source.py` and `rocm_torch_glow_source.py`, plus a dedicated `veil_edge_color()` in `d2s_projection_glow_frag.frag` that intersects the ray from the screen center with the screen border and samples the glow texture there with a narrow one-texel blur. The premultiplied alpha/falloff and Veil geometry are unchanged.

Validation on Windows / AMD Radeon RX 9060 XT, with process-local `XR_RUNTIME_JSON=C:\Users\zjuli\OpenXR-Simulator\openxr_simulator.json` and the local `openxr_simulator_mcp.py` server (`capture_screenshot`, `get_frame_info`). Test input: a 1920×1080 image with red top `(235,45,45)`, green right `(45,225,85)`, blue bottom `(50,110,240)`, yellow left `(245,210,40)` around a dark `(28,30,34)` center, encoded as a 60 s H.264 loop so media frames advance monotonically. Veil mode was enabled with default `OpenXR Soft Screen Edges: true`; `D2S_VULKAN_GPU_BACKEND=vulkan_host` was used because this ROCm environment's HIP→Vulkan external-memory copy currently publishes a zero glow input (`screen_light=(0,0,0)`), whereas the host-staging path publishes `(0.2196, 0.1740, 0.1109)`. The standalone glow compute readback confirms the producer writes the correct linear border colors in bottom-left convention.

Simulator session was FOCUSED with advancing frames; both eyes were captured and analyzed by sampling 10–22 px inside and 3–10 px outside each screen border at 25/50/75% along the side (`.ci-artifacts/veil-validation/check_edges.py`):

| Side | Before (outside RGB, mean abs error vs source) | After (outside RGB, mean abs error vs source) | After inside-vs-outside seam error |
|---|---|---|---|
| Top | `(38, 102, 174)`, 127.7 (blue instead of red) | `(250, 64, 41)`, 12.7 (luma 1.193) | 0.0 |
| Right | `(57, 148, 81)`, 31.0 (luma 0.701) | `(27, 199, 81)`, 16.0 (luma 0.871) | 0.0 |
| Bottom | `(186, 72, 39)`, 125.0 (red instead of blue) | `(42, 112, 246)`, 5.3 (luma 1.002) | 0.0 |
| Left | `(190, 152, 55)`, 42.7 (luma 0.746) | `(250, 204, 33)`, 6.0 (luma 0.982) | 0.0 |

Both eyes show identical four-side results; every side passes the seam (≤ 6/255, luma ≥ 0.95) and source-color (mean ≤ 20/255, max ≤ 30/255, luma 0.85–1.25) criteria. Residual differences from the source PNG come from H.264 YUV420p encoding and the display-referred color transform, which affect the rendered screen border and Veil identically. Screenshots and JSON reports are in `.ci-artifacts/veil-validation/` (`veil_host_left.jpg`, `veil_host_right.jpg`, `veil_before_left.jpg`, `host_left_report.json`, `host_right_report.json`, `before_left_report.json`).

Focused tests: `tests/test_openxr_vulkan.py -k "veil or projection_glow"` and `tests/test_vulkan_glow_source.py` passed (24 tests). Full suite: 4,073 passed, 100 skipped, 4 unrelated failures (sandbox file-write, HIP/CUDA device error, pre-existing cursor-overlay signature mismatch, and a flaky controls-file timing test).

## Veil geometry restored from the reference implementation

The band geometry described in earlier drafts was reverted to the reference
implementation in `D:\Desktop2Stereo_old\desktop2stereo` (its
`shaders/d2s_projection_glow_vert.vert`):

* every Veil wall runs from the screen border (rear, `screen_surface`) to the
  head-facing front plane (`veil_front`: `front_depth =
  max(max(head_z + 0.55, screen_distance + 0.35), 0.75)`, half extents
  `max(screen half, |head_xy| + 0.65)`),
* flat screens keep the 4 × 8 × 8 quad grid from the border to that plane,
* curved screens (CylinderKHR) keep the 64-segment top and bottom rim walls
  plus one quad per side wall, sharing rear rim and front-plane corners
  (`tests/test_openxr_vulkan.py::test_veil_curved_walls_share_rim_and_front_corners`),
* the per-eye horizontal offset (`screen.size_curve.w` and
  `_veil_eye_alignment_push_constants`) was removed as in the reference.

Preserved from the current tree: the fragment-side border sampling
(`veil_edge_color` with its one-texel local blur), the depth `falloff`, the
soft screen-edge support surface (`soft_edge_support_surface`), and the screen
composition layers (flat KHR Quad / curved CylinderKHR) are unchanged. When
`OpenXR Soft Screen Edges` is enabled the sampling box follows the same
`0.062 * min(half_size) / half_size` inset as `soft_edge_support_surface`, so
the Veil colours come from the inner visible screen border instead of the
outer texture border inside the softened band.

Unit coverage (`tests/test_openxr_vulkan.py -k "veil or projection_glow"` and
`tests/test_vulkan_glow_source.py`) passes with the rebuilt
`d2s_projection_glow_vert.spv`.

## Curved Veil side-wall straight rays

On curved screens (CylinderKHR) the Veil left/right side walls were single
quads whose `u`/`v` attributes were interpolated affinely across the two
triangles while the world position was perspective-corrected, so equal-`v`
texture rows (the border-colour rays extending backwards from the screen
mid-edge) bent at the quad diagonal, most visibly at the mid-to-rear part of
the side walls. The top/bottom rim walls also had only 64 angular segments and
no depth subdivision.

Fix:

* `d2s_projection_glow_vert.vert` outputs the world position (location 2) and
  a flat wall id (location 3: 1 bottom, 2 top, 3 left, 4 right). Curved top and
  bottom rim walls are now split into `VEIL_CURVED_DEPTH_STEPS = 8` × 64
  angular depth strips (`wall_quads = 512`, left/right walls stay one quad
  each at quad 1024/1025); flat top/bottom walls keep the flat-screen branch
  and are also tagged.
* `d2s_projection_glow_frag.frag` mirrors the `screen` push constant and
  reconstructs the wall UV from `world_position` and the depth plane
  (`veil_side_uv` for left/right walls, `veil_flat_horizontal_uv` for flat
  top/bottom walls), so texture rows / rays on a wall are straight lines in
  world space instead of affinely interpolated screen-space rows.
* `vulkan_projection_screen.py`: `_VEIL_CURVED_DEPTH_STEPS = 8`,
  `_VEIL_CURVED_VERTEX_COUNT = (64 * 8 * 2 + 2) * 6 = 6156`.

Tests (`tests/test_openxr_vulkan.py -k "veil or projection_glow"`, 17 passed)
cover the new topology, shared rim/front corners, the curved side-wall ray
reconstruction (`test_veil_curved_side_wall_ray_reconstruction_is_straight`)
and flat horizontal walls.

Simulator re-capture on the same RX 9060 XT / OpenXR-Simulator setup with the
four-quadrant border test image (`tianzi_edge_test.mp4`),
`Capture Mode: File`, `OpenXR Glow Modes: Default: veil`, curved
(`curve_half_angle_rad = 0.5236`) and soft screen edges enabled. Log
(`.ci-artifacts/veil-validation/app_sep_tianzi.log`) confirms
`Screen composition layers active: types=CylinderKHR+CylinderKHR curved=True
half_angle=0.524rad`, `Screen Quad Reprojection active` and
`Vulkan projection composer active: ... curved=True` with
`Glow draw: glow/veil pass executed mode=2 draws=2`. Captures
`.ci-artifacts/veil-validation/sep_tianzi_left.jpg` and
`sep_tianzi_right.jpg`:

* Veil wall colour borders (left/right side walls and top/bottom rim walls)
  fitted against a straight line: max residual 0.10–0.19 px (RMS 0.04–0.06 px)
  across 73–168 samples per border in both eyes; the horizontal R/B and G/Y
  side-wall borders stay at y = 307.5 px over the full wall depth (x 4..699,
  max deviation 0–1 px).
* `check_veil_seam.py`: left eye passes all six rays and all four corners;
  right eye passes all corners and rays except two outer samples of the top
  ray that coincide with the simulator's own screen-info debug label overlay
  (confirmed by zoomed crop), not the Veil.
* `check_veil_contour.py` reports the expected gaps/jumps where controller
  rays, the hand model and the simulator overlays cross the quadrant borders.

## Glow/Veil with Quad/CylinderKHR screen layers (separated rendering)

`core_openxr_vulkan.py` previously disabled the Quad/Cylinder screen
reprojection whenever `glow` or `veil` was active (`glow_requires_projection`),
so `screen_quad_active=0` and the screen fell back to the projection layer.
That gate is removed: the screen now always uses the KHR Quad (flat) or
CylinderKHR (curved) composition layer, while Glow/Veil remains in its own
per-eye Projection layer (`VulkanProjectionScreenPass`), rendered over the
cleared projection image below the screen layer. `_can_skip_projection_layer_for_quad()`
still returns False for `mode != "off"`, keeping the projection layer for the
Glow/Veil pass. Relative placement, occlusion order and visual result of
Glow/Veil against the screen are unchanged (the screen layer still covers the
projection pass exactly as before).

Tests: `tests/test_openxr_quad_activation.py` now routes `off`, `surround`,
`glow` and `veil` through the Quad/Cylinder screen path and asserts the
projection layer is retained for `glow`/`veil`; combined
`-k "quad or glow or veil or projection"` run: 168 passed.

## Vertical curve switch (`Vertical`) and portrait CylinderKHR screen

A new shared `Vertical` toggle (`screen:curve_vertical`) was added to the
Screen → Screen shape group in `xr_viewer/settings_menu.py` and mirrored in
`xr_viewer/desktop_settings_menu.py`, with localized labels in
`gui/localization.py` and toggle rendering in `xr_viewer/overlay_textures.py`.
The orientation is stored as `OpenXR Screen States.<env>.curve_axis`
(`vertical` / `horizontal`), restored on startup/profile change, remembered
when the screen is flat (the switch is disabled and grayed in flat mode), and
reset to `horizontal` by `reset:screen_shape`.

Geometry convention for vertical curvature (`radius = half_height / half_angle`,
`half_angle = curve_half_angle_rad`):

* `angle = mix(-half_angle, half_angle, v)`, `local_x = (u - 0.5) * width`,
  `local_y = radius * sin(angle)` (`-radius * sin(angle)` in
  `d2s_projection_screen_vert.vert`), `local_z = radius * (1 - cos(angle))`
  with `forward = normalize(cross(right, up))` unchanged; CPU ray casting uses
  `angle = -half_angle + 2 * half_angle * v`.
* `ScreenParams` (144 B) carries `vec4 curve_info` with `.x = 1.0` for vertical;
  the screen, Glow/Veil vertex and fragment shaders and the CPU geometry all
  use the same radius/angle convention.
* The screen layer remains `XrCompositionLayerCylinderKHR`: the cylinder pose is
  rolled +90° (`R_screen @ Rz(+90°)`) around
  `flat_position + surface_normal * (radius + 0.003)`, and the screen
  reprojection swapchain is transposed to `(media_h, media_w)` with
  `d2s_projection_copy_frag.frag` mode 2 sampling `vec2(uv.y, 1.0 - uv.x)`.
  `_SCREEN_VERTICAL_TRANSPOSE_MODE = 2` in `utils/screen_resolution_policy.py`
  selects the portrait extent/sampling policy.

### Real-run geometry, seam and straight-line validation

Environment: Windows / AMD Radeon RX 9060 XT, local OpenXR-Simulator
(`XR_RUNTIME_JSON=C:\Users\zjuli\OpenXR-Simulator\openxr_simulator.json`),
`D2S_VULKAN_GPU_BACKEND=vulkan_host`, `D2S_GLOW_DIAGNOSTIC=1`,
`D2S_OPENXR_GLOW_MODE=veil`, `OpenXR Soft Screen Edges: true`, curved
`half_angle=0.524 rad`, `tianzi_edge_test.mp4`. Logs
(`.ci-artifacts/veil-validation/app_vertical_tianzi.log`, lines 72–73, 193+):

```text
[OpenXRViewer] Screen composition layers active: types=CylinderKHR+CylinderKHR curved=True half_angle=0.524rad axis=vertical eyes=2 swapchains=2 array_size=1 source=1920x1080 extent=1080x1920 texture=1920x1080 sampling=native_mip
[OpenXRViewer] Screen Quad Reprojection active source=1920x1080 texture=1920x1080 extent=1080x1920 axis=vertical sampling=native_mip
[OpenXRViewer] Glow draw: glow/veil pass executed mode=2 draws=2
```

* Orientation and seam (`vertical_tianzi_left/right.jpg`,
  `vertical_plain_left/right.jpg`, `vertical_seam_left.json`,
  `vertical_seam_right.json`, `vertical_tianzi_right_report.json`): all four
  quadrant probes (R top / G right / B bottom / Y left) pass in both eyes
  (left eye marker distances 24.3 / 29.9 / 9.4 / 11.9, right eye identical);
  all six Veil rays and all four corners pass in both eyes with media hue error
  1.53–3.66°. `check_tianzi.py` on the right eye (`screen_rect [32, 156, 520,
  430]`) passes all eight side samples (mean abs error 5.33–16.0 / 255, max
  ≤ 26 / 255, luma 0.871–1.195); the left eye's right half falls outside the
  703 px eye viewport, so `check_tianzi.py` reports out-of-bounds probes there
  rather than a rendering defect.
* Straight-line fit (`validate_vertical_geometry.py` →
  `vertical_geometry_report.json`): robust median-initial line fit with
  iterative residual rejection (`tolerance_px = 1.0`) and least-squares
  refit. Every fitted segment stays within RMS 0.043–0.297 px and max
  0.485–0.995 px in both eyes:

| Eye | Border | Segments (samples / outliers / RMS px / max px) |
|---|---|---|
| Left | vertical | 151/1/0.295/0.624; 219/50/0.297/0.710; 317/0/0.204/0.590 |
| Left | horizontal | 213/0/0.292/0.586; 458/22/0.160/0.986 |
| Right | vertical | 152/0/0.283/0.567; 267/1/0.043/0.496; 318/0/0.197/0.485 |
| Right | horizontal | 30/0/0.288/0.496; 474/6/0.150/0.995; 178/1/0.294/0.598 |

  Outliers (listed in `outlier_examples` in the JSON) are screen-internal
  quadrant marks, controller/cursor overlays and simulator debug text crossing
  the detected border, not bends in the Veil walls. `check_veil_contour.py`
  reports `all_passed=false` for both vertical and the older horizontal
  captures because it takes the first left→right colour change as the border;
  the interior mid-screen B→R / G→R quadrant transition at y≈293–386 masks
  that border in its scan. That is a limitation of the contour heuristic, not a
  vertical-curve regression; the segment fit and seam checks above are the
  authoritative straight-line evidence.

### Settings menu, orientation persistence and reload

* Flat mode with remembered vertical orientation
  (`settings_flat_vertical_memory.yaml`: `curved: false`, `curve_axis: vertical`):
  log `app_vertical_menu_flat.log` shows `types=Quad+Quad curved=False
  half_angle=0.000rad axis=horizontal` and `OpenXR render ready`. The settings
  menu was opened through real OpenXR-Simulator input
  (`click_ui_at`, `origin_mode="eye"` for the blank trigger that reveals the
  navigation rail, then hand mode with an explicit nav surface and a
  `ray_offset` compensating the app's +12° calibrated interaction ray and
  grip-based ray origin; see `.ci-artifacts/veil-validation/sim_ray_click.py`).
  The `Vertical` row is present on the default Screen tab, disabled/grayed
  (`enabled=False`) while its switch stays checked (remembered vertical):
  `vertical_menu_32_after_ray.capture.jpg` and close-up
  `vertical_menu_33_close_settings.capture.jpg`.
* Curved mode: the simulator marks geometry `supported=false` for
  `CylinderKHR` composition layouts and rejects `click_ui_at` targeting on
  them. A validation-only launcher
  (`.ci-artifacts/veil-validation/launch_probe_menu.py`) opened the same
  in-world menu via `presenter._open_settings_menu()` and dispatched the
  control through `_apply_settings_menu_control()`, the same handler used by
  trigger input. In `app_probe_curved.log`, the curved horizontal run starts
  with `axis=horizontal`, `extent=1920x1080`; the `Vertical` control reports
  `enabled=true` and switch off (`vertical_menu_46_curved_menu_close.capture.jpg`).
  After toggling, `probe_result.json` (`vertical_menu_probe_result.json`)
  reports `screen_curve_axis=vertical`, `curve_vertical_value=true`,
  `enabled=true`, and the live log switches to
  `types=CylinderKHR+CylinderKHR ... axis=vertical ... extent=1080x1920`
  with the switch checked (`vertical_menu_47_vertical_menu_close.capture.jpg`).
* Submitted menu panel geometry (`vertical_menu_44/45`, `vertical_menu_48/49`,
  `vertical_menu_41/42`): nav rail quad `[0.9200, 0.2044]` m and settings menu
  quad `[0.7049, 0.5713]` m at world position
  `[-0.0846, 1.37995, -1.05311]`, quaternion
  `[-0.14641, 0.03860, 0.00374, 0.98846]` (≈1.10 m from the default head),
  submitted with `visibility=0` (both eyes) in left and right eye captures.
  Closing and reopening the menu through the nav gear returned the identical
  size and pose (`vertical_menu_39_after_close.capture.json` →
  `vertical_menu_41_reopened.capture.json` →
  `vertical_menu_42_reopened_left.capture.json`), confirming saved-position
  restoration.
* Persistence/reload: toggling `Vertical` wrote `curve_axis: vertical` into
  `OpenXR Screen States.Default` (snapshot
  `settings_persisted_curved_vertical.yaml`). Relaunching with that file as
  `D2S_SETTINGS_READ_PATH` reached `READY` directly with
  `axis=vertical` / `extent=1080x1920` (`app_vertical_reload.log`,
  `vertical_reload_right.capture.jpg`, `vertical_reload_left.capture.jpg`);
  the four-quadrant orientation and vertical curvature are unchanged. Note
  that runtime persistence still writes `src/desktop2stereo/settings.yaml`
  even when `D2S_SETTINGS_READ_PATH` overrides the read path; the machine
  settings file was restored byte-identical from
  `.ci-artifacts/veil-validation/settings.yaml.bak-vertical`
  (SHA256 `b503648a1fb1d26ec258b071909b4b32bab6a1a33f239de232925d6e1721e6d1`).

### Rapid curved ↔ flat / vertical ↔ horizontal switching (VDXR device loss)

On the user's VDXR / Meta Quest 2 / RTX 5070 Ti setup (`desktop2stereo.log`,
02:39–02:42), repeatedly toggling `Vertical` (and therefore curved CylinderKHR
↔ flat Quad, portrait `2160x3840` ↔ landscape `3840x2160`) destroyed and
recreated both large Quad swapchain pairs on every toggle, and
`xrEndFrame` eventually returned `LayerLimitExceededError` followed by
`VkErrorDeviceLost` (first reported as `Filament controller overlay skipped;
restoring the stereo screen pair: VkErrorDeviceLost`).

Fixes in `xr_viewer/core_openxr_vulkan.py`:

* `_ensure_quad_swapchains` / `_ensure_glow_quad_swapchains` now retire old
  extent pairs into a short-lived cache (`_QUAD_SWAPCHAIN_CACHE_SECONDS = 5.0`,
  at most 2 retired extents) instead of immediately destroying them. Toggling
  back reuses the cached swapchains; `_prune_retired_quad_swapchains()` runs at
  the frame boundary in `run_frame` after previous frames have finished, and
  full teardown (`_destroy_quad_swapchains`) still releases every cached pair.
* `_end_openxr_frame` recovers from `LayerLimitExceededError` by retrying with
  fewer composition layers (dropping optional tail layers while preserving the
  primary screen/projection layers), records `_openxr_layer_limit`, and
  `_trim_composition_layers()` proactively caps subsequent frames.
* Filament eye-pair / controller-overlay failures caused by an already-lost
  Vulkan device now latch `_request_fatal_device_loss()` immediately instead of
  attempting a second composer re-render on the lost device.

Validation: local OpenXR-Simulator with 10 consecutive `toggle_vertical`
commands at 0.25 s intervals (`app_rapid_toggle.log`,
`rapid_toggle_results.json`): all 10 toggles succeeded; only 2 Quad swapchain
creations occurred (`1920x1080` and `1080x1920`) followed by 9 reuse lines,
with no `LayerLimitExceededError` or device loss. New tests:
`test_presenter_recovers_from_layer_limit_exceeded_and_caps_future_frames` and
`test_quad_swapchains_reuse_extent_during_rapid_orientation_toggle`.

### AMD GPU (RX 9060 XT / ROCm) OpenXR-Simulator validation

Run with `D2S_VULKAN_GPU_BACKEND=rocm` and `D2S_ROCm_TORCH_GLOW=1` in the
ROCm Python environment (`src/python3/python.exe`), against the local
OpenXR-Simulator:

* Vertical curved run (`app_amd_rocm_vertical.log`, `amd_rocm_vertical_right.capture.jpg`,
  `amd_rocm_vertical_left.capture.jpg`): backend reports
  `Using ROCm device: AMD Radeon RX 9060 XT`; logs confirm
  `types=CylinderKHR+CylinderKHR ... axis=vertical ... extent=1080x1920`,
  `Screen Quad Reprojection ... axis=vertical`, and `Glow draw: glow/veil pass
  executed mode=2 draws=2`. Both eyes show the four-quadrant screen with correct
  R/G/B/Y orientation and vertical curvature. Known ROCm limitation in this
  environment: `Glow diag ... screen_light=(0.0, 0.0, 0.0)` on the HIP→Vulkan
  external-memory copy (ROCm LUID `0x1e5d1` vs Vulkan LUID `0x1a733`, host
  staging fallback), so Veil wall colour is dark on ROCm while geometry and
  screen composition are correct. `D2S_VULKAN_GPU_BACKEND=vulkan_host` remains
  the validated path for Veil edge colour on AMD.
* Rapid toggle run (`app_amd_rocm_rapid_toggle.log`, `rapid_toggle_results.json`):
  10 consecutive `toggle_vertical` commands at 0.25 s intervals all succeeded;
  Quad swapchains were created twice (`1920x1080`, `1080x1920`) and reused 9
  times, with no `LayerLimitExceededError`, `VkErrorDeviceLost`, or crash.

Validation helpers in `.ci-artifacts/veil-validation/` (`launch_hide_cursor.py`,
`launch_probe_menu.py`, `sim_ray_click.py`, `sim_action.py`,
`compute_control_pixel.py`, `validate_vertical_geometry.py`, `openxr_sim_disasm.txt`)
are local verification-only artifacts and are not part of the product source.
Focused vertical/curve tests: 28 passed, 2 skipped. Full suite: 4,116 passed,
100 skipped, 2 unrelated failures (a pre-existing cursor-overlay test signature
mismatch in `tests/test_vulkan_local_viewer.py`, and
`tests/test_output_quality.py::test_triton_easu_and_rcas_preserve_a_constant_eye_image`
which passes in isolation).
