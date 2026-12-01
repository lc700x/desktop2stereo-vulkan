# Windows Graphics Capture session filtering

This directory vendors the MIT-licensed `windows-capture` 2.0.0 crate. The
small local additions expose monitor-session window exclusions, each frame's
configuration iteration, and the caller-selected native minimum update interval.
`native/wgc_capture_exclusion.cpp` supplies the WGC
interfaces missing from the Windows SDK projection used by the GPU bindings.

The GPU wrappers are based on these upstream revisions:

- `wc_rocm` 0.1.4 at `6a1eadf180547414be44633de3313098ce528af5`
- `wc_cuda` 0.1.4 at `fce30deae4b00e5ff6d28a414b9729d746a48633`

Both GPU wrappers resolve the selected compute device to its DXGI LUID and
create the WGC D3D11 device on that adapter. This allows a monitor driven by a
different adapter to be captured and consumed on the selected CUDA or ROCm
device. That cross-adapter path is functional; WGC/DWM performs the adapter
transfer, so it is not a zero-copy same-adapter path.

The checked-in Cargo lockfiles pin the Rust dependency graph. The bundled
install patch scripts build the matching extension before replacing the
runtime's existing `.pyd` file. If Cargo is absent, the app keeps its
`WDA_EXCLUDEFROMCAPTURE` fallback.
