# Same monitor live cursor alignment fix

This fix is for live Monitor capture shown in Local Viewer when capture and output use the same display. In Half-SBS, it maps the physical pointer from the complete captured desktop into both eye viewports. It no longer folds the pointer into the half of the packed output where the cursor happens to be. This prevents horizontal scaling and a wrap at the center line.

Media playback keeps its separate pointer mapping. Window capture and different input/output displays also keep their existing cursor mapping.

## Apply to a Windows portable package

1. Fully close Desktop2Stereo.
2. Extract this patch at the package root.
3. Run `apply-same-monitor-cursor-fix.bat`. It copies the three changed Python files and saves the prior files under `backup-before-same-monitor-cursor-fix`.
4. Restart Desktop2Stereo and use Monitor capture → Local Viewer → Half-SBS on the same display.

## Verify

Use a desktop grid or buttons at the center, quarter points, edges and corners. Move the physical mouse smoothly across the center line. The drawn cursor should follow the desktop pointer in both eyes without stretching or jumping. Repeat in windowed and fullscreen Viewer modes and after resizing the Viewer.

Check media playback and a different input/output monitor pair separately. Their pointer behavior should remain unchanged. Automated mapping tests cover source coordinates, the legacy half-eye mapping and the mode boundary; physical multi-DPI display checks require the corresponding Windows displays.

## Roll back

With Desktop2Stereo closed, copy the three files from `backup-before-same-monitor-cursor-fix\src\desktop2stereo` back to the matching paths under `src\desktop2stereo`.
