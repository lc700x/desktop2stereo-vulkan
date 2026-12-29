"""Use HIP adapter LUIDs for multi-GPU capture and pace bundled transfers.

Apply this patch only to the ROCm Python runtime bundled with Desktop2Stereo.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROCM_ADAPTER_LUID_PATCH = """# D2S: use HIP's per-device graphics LUID (works with multiple AMD GPUs).
def _d2s_get_luid(device_id: int = 0):
    try:
        luid = ctypes.create_string_buffer(8)
        node_mask = ctypes.c_uint()
        hip = _get_hip()
        get_device_luid = hip.hipDeviceGetLuid
        get_device_luid.argtypes = [
            ctypes.POINTER(ctypes.c_char), ctypes.POINTER(ctypes.c_uint), ctypes.c_int,
        ]
        get_device_luid.restype = ctypes.c_int
        if get_device_luid(luid, ctypes.byref(node_mask), int(device_id)) != 0:
            return (0, 0)
        packed = int.from_bytes(luid.raw, \"little\")
        low = packed & 0xFFFFFFFF
        high = ctypes.c_int32(packed >> 32).value
        return (low, high)
    except Exception:
        return (0, 0)


get_luid = _d2s_get_luid
"""
_ROCM_WINDOW_EXCLUSION_HELPER = """# D2S: global capture fallback.


def _d2s_set_window_capture_affinity(hwnd, affinity):
    try:
        setter = ctypes.windll.user32.SetWindowDisplayAffinity
        setter.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        setter.restype = ctypes.c_int
        return bool(setter(ctypes.c_void_p(int(hwnd)), int(affinity)))
    except Exception:
        return False
"""
_OLD_ROCM_ADAPTER_LUID_MARKER = "# D2S: map HIP ordinals to AMD DXGI adapter identities."
_ROCM_ADAPTER_LUID_MARKER = "# D2S: use HIP's per-device graphics LUID (works with multiple AMD GPUs)."
_ROCM_BUFFER_POOL_MARKER = "# D2S: GPU-resident frame pool with async backpressure."


def _patch_rocm_buffer_pool(source: str, newline: str) -> str:
    """Preallocate a small tensor pool and backpressure only on slot wrap.

    The native WGC producer already uses two shared D3D11 textures. Each
    Python bridge used exactly two tensors and overwrote a tensor as soon as
    its turn came, even if the consumer was still using it. This patch keeps a
    bounded pool and waits on the consumer stream only when a slot is reused.
    """
    if _ROCM_BUFFER_POOL_MARKER in source:
        # Migrate the first pool revision, which still used a two-slot modulo-2
        # increment, without duplicating the rest of the patch.
        return source.replace(
            f"        self._idx ^= 1  # swap to the other buffer for next frame{newline}",
            f"        self._idx = (self._idx + 1) % len(self._tensors){newline}",
        )
    if "class _HipD3D11Bridge:" not in source:
        return source

    bridge_header = (
        f"class _HipD3D11Bridge:{newline}"
        f"    \"\"\"{newline}"
        f"    Imports a D3D11 shared texture into HIP once, then DMAs into a pair of{newline}"
        f"    pre-allocated ROCm tensors (double-buffer) so update() never needs clone().{newline}"
        f"    \"\"\"{newline}"
        f"{newline}"
        f"    def __init__(self, shared_handle_int: int, width: int, height: int, device_id: int):{newline}"
    )
    bridge_header_new = (
        f"class _HipD3D11Bridge:{newline}"
        f"    {_ROCM_BUFFER_POOL_MARKER}{newline}"
        f"    \"\"\"Import a shared D3D11 texture into a bounded GPU tensor pool.\"\"\"{newline}"
        f"{newline}"
        f"    def __init__(self, shared_handle_int: int, width: int, height: int, device_id: int, output_buffer_count: int = 6):{newline}"
    )
    bridge_init = (
        f"        self._hip    = _get_hip(){newline}"
        f"        self._hip.hipSetDevice(device_id){newline}"
    )
    bridge_init_new = (
        bridge_init
        + f"        self._device_id = int(device_id){newline}"
        + f"        self._output_buffer_count = max(2, min(12, int(output_buffer_count))){newline}"
        + f"        self._writes = 0{newline}"
    )
    old_tensors = (
        f"        # Double-buffer: two tensors ping-pong so update() never needs .clone(){newline}"
        f"        self._tensors = [{newline}"
        f"            torch.empty((height, width, 4), dtype=torch.uint8, device=f\"cuda:{{device_id}}\"),{newline}"
        f"            torch.empty((height, width, 4), dtype=torch.uint8, device=f\"cuda:{{device_id}}\"),{newline}"
        f"        ]{newline}"
    )
    new_tensors = (
        f"        # Preallocate the bounded GPU-resident pool once per D3D11 texture.{newline}"
        f"        self._tensors = [{newline}"
        f"            torch.empty((height, width, 4), dtype=torch.uint8, device=f\"cuda:{{device_id}}\"){newline}"
        f"            for _ in range(self._output_buffer_count){newline}"
        f"        ]{newline}"
    )
    old_update = (
        f"    def update(self, stream, synchronize: bool = False) -> torch.Tensor:{newline}"
        f"        \"\"\"Async DMA into the current buffer and optionally synchronize stream.\"\"\"{newline}"
        f"        err = self._hip.hipMemcpy2DFromArrayAsync({newline}"
    )
    new_update = (
        f"    def update(self, stream, synchronize: bool = False) -> torch.Tensor:{newline}"
        f"        \"\"\"Async DMA into the current buffer and optionally synchronize stream.\"\"\"{newline}"
        f"        if self._writes >= len(self._tensors):{newline}"
        f"            # The slot is being reused. Wait on the consumer stream instead{newline}"
        f"            # of stalling the capture thread; the wait is GPU-side only.{newline}"
        f"            consumer_stream = torch.cuda.current_stream(self._device_id){newline}"
        f"            stream.wait_stream(consumer_stream){newline}"
        f"            self._writes = 0{newline}"
        f"        err = self._hip.hipMemcpy2DFromArrayAsync({newline}"
    )
    old_swap = f"        self._idx ^= 1  # swap to the other buffer for next frame{newline}"
    new_swap = (
        f"        self._idx = (self._idx + 1) % len(self._tensors){newline}"
        f"        self._writes += 1{newline}"
    )

    if source.count(bridge_header) != 1:
        raise ValueError("Unsupported wc-rocm source layout; bridge header not found")
    source = source.replace(bridge_header, bridge_header_new, 1)
    if source.count(bridge_init) != 1:
        raise ValueError("Unsupported wc-rocm source layout; bridge init not found")
    source = source.replace(bridge_init, bridge_init_new, 1)
    if source.count(old_tensors) != 1:
        raise ValueError("Unsupported wc-rocm source layout; bridge tensors not found")
    source = source.replace(old_tensors, new_tensors, 1)
    if source.count(old_update) != 1:
        raise ValueError("Unsupported wc-rocm source layout; bridge update not found")
    source = source.replace(old_update, new_update, 1)
    if source.count(old_swap) != 1:
        raise ValueError("Unsupported wc-rocm source layout; bridge swap not found")
    source = source.replace(old_swap, new_swap, 1)

    constructor_old = (
        f"        excluded_window_handles: Optional[list[int]] = None,{newline}"
        f"    ):{newline}"
    )
    constructor_new = (
        f"        excluded_window_handles: Optional[list[int]] = None,{newline}"
        f"        output_buffer_count: int = 6,{newline}"
        f"    ):{newline}"
    )
    if source.count(constructor_old) != 1:
        # Some upstream releases use the plain capture signature. The bridge
        # still gets its six-buffer default; only an unavailable constructor
        # argument is skipped.
        constructor_old = f"        use_gpu_fence: bool = True,{newline}    ):{newline}"
        constructor_new = (
            f"        use_gpu_fence: bool = True,{newline}"
            f"        output_buffer_count: int = 6,{newline}"
            f"    ):{newline}"
        )
    if source.count(constructor_old) != 1:
        raise ValueError("Unsupported wc-rocm source layout; capture constructor not found")
    source = source.replace(constructor_old, constructor_new, 1)

    output_count_anchor = f"        self._required_configuration_iteration = 0{newline}"
    if source.count(output_count_anchor) != 1:
        raise ValueError("Unsupported wc-rocm source layout; buffer count anchor not found")
    source = source.replace(
        output_count_anchor,
        output_count_anchor
        + f"        self._output_buffer_count = max(2, min(12, int(output_buffer_count))){newline}",
        1,
    )
    bridge_ctor_old = (
        f"                    self._bridges[buf_idx] = _HipD3D11Bridge({newline}"
        f"                        gpu_frame.shared_handle, w, h, self.device_id{newline}"
        f"                    ){newline}"
    )
    bridge_ctor_new = (
        f"                    self._bridges[buf_idx] = _HipD3D11Bridge({newline}"
        f"                        gpu_frame.shared_handle, w, h, self.device_id,{newline}"
        f"                        output_buffer_count=self._output_buffer_count,{newline}"
        f"                    ){newline}"
    )
    if source.count(bridge_ctor_old) != 1:
        raise ValueError("Unsupported wc-rocm source layout; bridge call site not found")
    source = source.replace(bridge_ctor_old, bridge_ctor_new, 1)
    return source


def patched_source(source: str) -> str:
    newline = "\r\n" if "\r\n" in source else "\n"
    has_capture_binding = "class WindowsCapture:" in source and "_NativeWcCapture" in source
    changes = (
        (
            (
                f"class Frame:{newline}"
                f"    def __init__(self, tensor: torch.Tensor, width: int, height: int):{newline}"
                f"        self.frame_buffer = tensor  # uint8 BGRA tensor on ROCm device{newline}"
                f"        self.width        = width{newline}"
                f"        self.height       = height{newline}"
            ),
            (
                f"class Frame:{newline}"
                f"    def __init__(self, tensor: torch.Tensor, width: int, height: int, configuration_iteration: int = 0):{newline}"
                f"        self.frame_buffer = tensor  # uint8 BGRA tensor on ROCm device{newline}"
                f"        self.width        = width{newline}"
                f"        self.height       = height{newline}"
                f"        self.configuration_iteration = int(configuration_iteration){newline}"
            ),
        ),
        (
            (
                f"        use_gpu_fence: bool = True,{newline}"
                f"    ):{newline}"
            ),
            (
                f"        use_gpu_fence: bool = True,{newline}"
                f"        excluded_window_handles: Optional[list[int]] = None,{newline}"
                f"    ):{newline}"
            ),
        ),
        (
            f"        self._window_hwnd = window_hwnd{newline}",
            f"        self._window_hwnd = window_hwnd{newline}"
            f"        self._cursor_capture = bool(cursor_capture){newline}"
            f"        self._native_window_exclusion_available = callable(getattr(_NativeWcCapture, 'set_excluded_windows', None)){newline}"
            f"        self._excluded_window_handles = tuple(sorted({{int(hwnd) for hwnd in (excluded_window_handles or ())}})){newline}"
            f"        if any(hwnd <= 0 for hwnd in self._excluded_window_handles):{newline}"
            f"            raise ValueError('Window handles must be positive'){newline}"
            f"        self._window_exclusion_requested = excluded_window_handles is not None{newline}"
            f"        self._required_configuration_iteration = 0{newline}",
        ),
        (
            (
                f"            use_gpu_fence=use_gpu_fence,{newline}"
                f"        ){newline}"
            ),
            (
                f"            use_gpu_fence=use_gpu_fence,{newline}"
                f"            cursor_capture=self._cursor_capture,{newline}"
                f"            excluded_window_handles=({newline}"
                f"                list(self._excluded_window_handles){newline}"
                f"                if self._window_exclusion_requested and self._native_window_exclusion_available{newline}"
                f"                else None{newline}"
                f"            ),{newline}"
                f"        ){newline}"
            ),
        ),
        (
            f"    def _make_inner(self, use_gpu_fence: bool):{newline}",
            f"    @property{newline}"
            f"    def window_exclusion_available(self) -> bool:{newline}"
            f"        return self._native_window_exclusion_available{newline}"
            f"{newline}"
            f"    @property{newline}"
            f"    def window_exclusion_configuration_iteration(self) -> int:{newline}"
            f"        native_value = getattr(self._inner, 'required_configuration_iteration', 0){newline}"
            f"        native_iteration = int(native_value() if callable(native_value) else native_value) or 0{newline}"
            f"        if native_iteration > self._required_configuration_iteration:{newline}"
            f"            self._required_configuration_iteration = native_iteration{newline}"
            f"        return self._required_configuration_iteration{newline}"
            f"{newline}"
            f"    def set_excluded_windows(self, window_handles) -> int:{newline}"
            f"        if not self._native_window_exclusion_available:{newline}"
            f"            raise RuntimeError('Native WGC window exclusion is unavailable'){newline}"
            f"        handles = tuple(sorted({{int(hwnd) for hwnd in window_handles}})){newline}"
            f"        if any(hwnd <= 0 for hwnd in handles):{newline}"
            f"            raise ValueError('Window handles must be positive'){newline}"
            f"        iteration = int(self._inner.set_excluded_windows(list(handles))){newline}"
            f"        self._excluded_window_handles = handles{newline}"
            f"        self._window_exclusion_requested = True{newline}"
            f"        self._required_configuration_iteration = iteration{newline}"
            f"        return iteration{newline}"
            f"{newline}"
            f"    def _make_inner(self, use_gpu_fence: bool):{newline}"
        ),
        (
            f"                buf_idx = gpu_frame.buf_idx  # 0 or 1, set by Rust ping-pong{newline}",
            f"                buf_idx = gpu_frame.buf_idx  # 0 or 1, set by Rust ping-pong{newline}"
            f"                native_value = getattr(self._inner, 'required_configuration_iteration', 0){newline}"
            f"                native_iteration = int(native_value() if callable(native_value) else native_value) or 0{newline}"
            f"                if native_iteration > self._required_configuration_iteration:{newline}"
            f"                    self._required_configuration_iteration = native_iteration{newline}"
            f"                if int(getattr(gpu_frame, 'configuration_iteration', 0)) < self._required_configuration_iteration:{newline}"
            f"                    continue{newline}",
        ),
        (
            f"                self.frame_handler(Frame(tensor[:oh, :ow], ow, oh), self._control){newline}",
            f"                self.frame_handler(Frame({newline}"
            f"                    tensor[:oh, :ow], ow, oh,{newline}"
            f"                    int(getattr(gpu_frame, 'configuration_iteration', 0)),{newline}"
            f"                ), self._control){newline}",
        ),
        (
            f"        self._stream        = None{newline}",
            (
                f"        self._stream        = None{newline}"
                f"        self._minimum_update_interval_s = max(0.0, float(minimum_update_interval or 0) / 1000.0){newline}"
            ),
        ),
        (
            f"            self.use_gpu_fence = False{newline}",
            (
                f"            self.use_gpu_fence = False{newline}"
                f"            self.synchronize_copy = True{newline}"
                f"            # Without a shared fence, keep the legacy fallback safe; this{newline}"
                f"            # path is rare and must not expose an in-flight shared texture.{newline}"
            ),
        ),
        (
            (
                f"            while self._running:{newline}"
                f"                res = self._inner.get_frame(self._last_id, timeout=0.1){newline}"
            ),
            (
                f"            next_transfer_time = 0.0{newline}"
                f"            while self._running:{newline}"
                f"                # Pace before fetching and importing the next D3D11 frame.{newline}"
                f"                if self._minimum_update_interval_s > 0.0:{newline}"
                f"                    delay = next_transfer_time - time.perf_counter(){newline}"
                f"                    if delay > 0.0:{newline}"
                f"                        time.sleep(delay){newline}"
                f"                    if not self._running:{newline}"
                f"                        break{newline}"
                f"                    next_transfer_time = time.perf_counter() + self._minimum_update_interval_s{newline}"
                f"                res = self._inner.get_frame(self._last_id, timeout=0.1){newline}"
            ),
        ),
        (
            f"    def _make_inner(self, use_gpu_fence: bool):{newline}",
            f"    def _d2s_apply_global_window_exclusion(self):{newline}"
            f"        if not self._window_exclusion_requested:{newline}"
            f"            return{newline}"
            f"        failed = [hwnd for hwnd in self._excluded_window_handles{newline}"
            f"                  if not _d2s_set_window_capture_affinity(hwnd, 0x11)]{newline}"
            f"        print('[wc-rocm] Falling back to global capture exclusion; remote SBS will be hidden', flush=True){newline}"
            f"        if failed:{newline}"
            f"            print(f'[wc-rocm] Could not exclude HWNDs {{failed}} from capture', flush=True){newline}"
            f"{newline}"
            f"    def _make_inner(self, use_gpu_fence: bool):{newline}"
        ),
        (
            f"        self._inner.start(){newline}",
            f"        if self._window_exclusion_requested and not self._native_window_exclusion_available:{newline}"
            f"            self._d2s_apply_global_window_exclusion(){newline}"
            f"        try:{newline}"
            f"            self._inner.start(){newline}"
            f"        except Exception:{newline}"
            f"            self._d2s_apply_global_window_exclusion(){newline}"
            f"            raise{newline}",
        ),
        (
            f"            err = self._inner.get_last_error(){newline}"
            f"            if err:{newline}"
            f"                raise RuntimeError(err){newline}",
            f"            err = self._inner.get_last_error(){newline}"
            f"            if err:{newline}"
            f"                self._d2s_apply_global_window_exclusion(){newline}"
            f"                raise RuntimeError(err){newline}",
        ),
        (
            f"                        err = self._inner.get_last_error(){newline}"
            f"                        if err:{newline}"
            f"                            raise RuntimeError(err){newline}",
            f"                        err = self._inner.get_last_error(){newline}"
            f"                        if err:{newline}"
            f"                            self._d2s_apply_global_window_exclusion(){newline}"
            f"                            raise RuntimeError(err){newline}",
        ),
    )
    for old, new in changes:
        if not has_capture_binding and any(
            marker in old + new
            for marker in (
                "excluded_window_handles",
                "window_exclusion",
                "configuration_iteration",
                "set_excluded_windows",
                "self._bridges",
                "consumer_stream",
                "self._stream   = torch.cuda.current_stream",
                "use_gpu_fence = False",
            )
        ):
            continue
        if (
            "def set_excluded_windows(self, window_handles)" in source
            and old.strip() == "def _make_inner(self, use_gpu_fence: bool):"
            and "def window_exclusion_available" in new
        ):
            continue
        if new in source:
            continue
        if source.count(old) != 1:
            # The constructor is intentionally extended by the bounded-pool
            # patch below. Treat an already-extended signature as satisfied.
            if (
                old.startswith("        use_gpu_fence: bool = True")
                and "excluded_window_handles: Optional[list[int]] = None" in source
                and "output_buffer_count: int = 6" in source
            ):
                continue
            if (
                old.startswith("            use_gpu_fence=use_gpu_fence")
                and "minimum_update_interval_ms=self._minimum_update_interval_ms" in source
            ):
                continue
            raise ValueError(
                "Unsupported wc-rocm source layout; no file was changed. "
                f"Missing unique source block {old!r}"
            )
        source = source.replace(old, new, 1)
    source = _patch_rocm_buffer_pool(source, newline)
    if has_capture_binding:
        property_anchor = f"    def set_excluded_windows(self, window_handles) -> int:{newline}"
        property_source = (
            f"    @property{newline}"
            f"    def window_exclusion_configuration_iteration(self) -> int:{newline}"
            f"        native_value = getattr(self._inner, 'required_configuration_iteration', 0){newline}"
            f"        native_iteration = int(native_value() if callable(native_value) else native_value) or 0{newline}"
            f"        if native_iteration > self._required_configuration_iteration:{newline}"
            f"            self._required_configuration_iteration = native_iteration{newline}"
            f"        return self._required_configuration_iteration{newline}"
            f"{newline}"
        )
        if "def window_exclusion_configuration_iteration" not in source:
            if source.count(property_anchor) != 1:
                raise ValueError(
                    "Unsupported wc-rocm source layout; no file was changed. "
                    "Missing unique window-exclusion property anchor"
                )
            source = source.replace(
                property_anchor,
                property_source + property_anchor,
                1,
            )
        iteration_anchor = (
            f"                if int(getattr(gpu_frame, 'configuration_iteration', 0)) "
            f"< self._required_configuration_iteration:{newline}"
        )
        iteration_source = (
            f"                native_value = getattr(self._inner, "
            f"'required_configuration_iteration', 0){newline}"
            f"                native_iteration = int(native_value() if callable(native_value) else native_value) or 0{newline}"
            f"                if native_iteration > self._required_configuration_iteration:{newline}"
            f"                    self._required_configuration_iteration = native_iteration{newline}"
        )
        if "native_value = getattr(self._inner" not in source:
            if source.count(iteration_anchor) != 1:
                raise ValueError(
                    "Unsupported wc-rocm source layout; no file was changed. "
                    "Missing unique configuration-iteration gate"
                )
            source = source.replace(
                iteration_anchor,
                iteration_source + iteration_anchor,
                1,
            )
    old_patch_offset = source.rfind(_OLD_ROCM_ADAPTER_LUID_MARKER)
    if old_patch_offset >= 0:
        source = source[:old_patch_offset]
    if _ROCM_ADAPTER_LUID_MARKER not in source:
        if not source.endswith(("\n", "\r")):
            source += newline
        source += newline + _ROCM_ADAPTER_LUID_PATCH.replace("\n", newline) + newline
    if "# D2S: global capture fallback." not in source:
        if not source.endswith(("\n", "\r")):
            source += newline
        source += newline + _ROCM_WINDOW_EXCLUSION_HELPER.replace("\n", newline) + newline
    if has_capture_binding:
        # Pass the display-derived interval into the native WGC session.
        if "self._minimum_update_interval_ms =" not in source:
            inner_anchor = f"        self._inner = self._make_inner(use_gpu_fence){newline}"
            if source.count(inner_anchor) != 1:
                raise ValueError(
                    "Unsupported wc-rocm source layout; missing native capture anchor"
                )
            source = source.replace(
                inner_anchor,
                f"        self._minimum_update_interval_ms = max(0, int(minimum_update_interval or 0)){newline}"
                + inner_anchor,
                1,
            )
        native_arg = f"            minimum_update_interval_ms=self._minimum_update_interval_ms,{newline}"
        if native_arg not in source:
            use_fence_anchor = f"            use_gpu_fence=use_gpu_fence,{newline}"
            if source.count(use_fence_anchor) != 1:
                raise ValueError(
                    "Unsupported wc-rocm source layout; missing native interval anchor"
                )
            source = source.replace(use_fence_anchor, use_fence_anchor + native_arg, 1)
        old_interval = (
            "self._minimum_update_interval_s = max(0.0, float(minimum_update_interval or 0) / 1000.0)"
        )
        new_interval = (
            "self._minimum_update_interval_s = self._minimum_update_interval_ms / 1000.0"
        )
        if old_interval in source:
            source = source.replace(old_interval, new_interval, 1)
        elif new_interval not in source:
            raise ValueError(
                "Unsupported wc-rocm source layout; missing software pacing interval"
            )
    compile(source, "wc_rocm/__init__.py", "exec")
    return source


def cross_patched_source(source: str) -> str:
    """Route frames captured on the monitor's card through ``cross.py``.

    Applies on top of ``patched_source``. Older native modules never set
    ``cross_slot``, so the patched wrapper keeps working with them.
    """
    if "_CrossBridge" in source:
        return source
    newline = "\r\n" if "\r\n" in source else "\n"
    source = source.replace("\r\n", "\n")

    def replace(old: str, new: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(
                "Unsupported wc-rocm source layout; no file was changed. "
                f"Missing unique source block {old!r}"
            )
        source = source.replace(old, new, 1)

    native_import = "from ._wc_rocm import WcCapture as _NativeWcCapture\n"
    replace(
        native_import,
        native_import + "from .cross import CrossBridge as _CrossBridge, HipRuntime as _HipRuntime\n",
    )
    replace("        self._semaphore     = None\n", "        self._semaphore     = None\n        self._cross = None\n")
    start = "                if (w, h) != self._last_wh:\n"
    end = "                    self._stream, synchronize=self.synchronize_copy\n                )\n"
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError("Unsupported wc-rocm source layout; missing the D3D11 bridge block")
    block = source[source.index(start):source.index(end)]
    indented = "".join(f"    {line}" if line.strip() else line for line in (block + end).splitlines(True))
    replace(
        block + end,
        "                if getattr(gpu_frame, 'cross_slot', -1) >= 0:\n"
        "                    # Captured on the monitor's card.\n"
        "                    if self._cross is None:\n"
        "                        self._cross = _CrossBridge(\n"
        "                            self._inner, _HipRuntime(_find_hip_dll()), self.device_id,\n"
        "                            # Waiting here would hold the frame until the queued inference ends.\n"
        "                            defer_sync=True,\n"
        "                        )\n"
        "                    bridge = self._cross.select(gpu_frame)\n"
        "                    if bridge is None:\n"
        "                        continue\n"
        "                    tensor = bridge.update(self._stream)\n"
        "                else:\n" + indented,
    )
    next_frame = "                res = self._inner.get_frame(self._last_id, timeout=0.1)\n"
    replace(
        next_frame,
        "                if self._cross is not None:\n"
        "                    self._cross.wait()  # taking a frame frees the previous slot\n" + next_frame,
    )
    replace(
        "        finally:\n            self.stop()\n",
        "        finally:\n"
        "            if self._cross is not None:\n"
        "                self._cross.close()\n"
        "                self._cross = None\n"
        "            self.stop()\n",
    )
    compile(source, "wc_rocm/__init__.py", "exec")
    return source.replace("\n", newline)


def main() -> int:
    if sys.platform != "win32":
        return 0
    from wc_capture_build import build_native_capture

    runtime = Path(sys.executable).resolve().parent
    bundled_root = Path(__file__).resolve().parents[1]
    if runtime.parent != bundled_root or runtime.name != "python3":
        raise RuntimeError("Run this patch using the bundled src/python3 runtime")

    target = (runtime / "Lib/site-packages/wc_rocm/__init__.py").resolve()
    target.relative_to(runtime)
    original = target.read_bytes()
    source = original.decode("utf-8")
    patched = patched_source(source)
    native_capture_built = build_native_capture(
        runtime,
        crate_name="wc_rocm",
        package_name="wc_rocm",
        module_name="_wc_rocm",
    )
    if "_NativeWcCapture" in patched:
        patched = cross_patched_source(patched)
        cross_source = Path(__file__).with_name("wc_cuda_cross.py").read_bytes()
        target.with_name("cross.py").write_bytes(cross_source)
    if patched != source:
        target.write_bytes(patched.encode("utf-8"))
    print(
        "[wc-rocm] bundled HIP capture ready; "
        f"WGC window exclusions {'enabled' if native_capture_built else 'unavailable'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
