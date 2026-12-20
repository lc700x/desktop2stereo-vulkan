# OpenXR panel ray occlusion validation

The controller beam previously used a fixed 0.4 m length even when it crossed a nearby navigation/settings panel. The screen interaction path also did not consistently reject a hit behind the bottom panel.

The fix intersects the full finite panel surfaces, selects the nearest positive distance, and ends the beam 2 mm before that surface. It rejects screen hits behind that panel and disables screen-edge attraction while pointing at the panel. Filament, Vulkan proxy, and Quad beam geometry use the same transform.

Validation on Windows / AMD Radeon RX 9060 XT, with process-local `XR_RUNTIME_JSON` selecting the local OpenXR-Simulator:

- `src/tools/openxr_interaction_functional.py --inspect-ray --inspect-seconds 45`: 49/49 checks passed; 4,211 frames submitted; exit code 0.
- Simulator MCP stereo capture `d4cc6987f8b7457e9e4c31e804aa5f0e`: both eyes show the navigation rail and main settings panel. Submitted navigation size 0.92 × 0.2044 m; beam size 0.012 × 0.188 m. The ray origin is 0.3 m from the target plane, with a 0.11 m grip offset, leaving a 0.002 m gap before the panel. Its geometry therefore ends before the panel instead of continuing behind it.
- Live simulator diagnostics were FOCUSED, Vulkan, with no errors or warnings.
- Unit regressions cover both hands, navigation/settings panels, screen-input blocking, and a ray outside the finite panel bounds.
- Complete OpenXR test module: 575 passed, 1 skipped. Full repository suite: 4,058 passed, 99 skipped, two existing MSS deprecation warnings.
- Ruff findings compared with HEAD: no new findings in the modified runtime, test module, or functional check script.

The user's existing VDXR process was not restarted; restart the development app to load this fix. The existing v3.0beta4 archives predate this source change.
