"""AMD HIP runtime interop for exportable Vulkan image and buffer slots."""

from __future__ import annotations

import ctypes
import glob
import os
import time
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Any

from runtime_paths import python_site_packages

from .vulkan_interop import VulkanInteropCapabilities, VulkanInteropMode
from .vulkan_resources import VulkanExportableImage, VulkanExportableSemaphore


class RocmVulkanInteropError(RuntimeError):
    pass


class RocmHipError(RocmVulkanInteropError):
    def __init__(self, operation: str, code: int | None = None):
        self.code = code
        super().__init__(operation if code is None else f"{operation} failed with HIP error {code}")


class RocmCompletionEventError(RocmHipError):
    """HIP could not establish whether the frame is ready to consume."""


def is_fatal_rocm_error(exc: BaseException) -> bool:
    if isinstance(exc, RocmCompletionEventError):
        return True
    if isinstance(exc, RocmHipError):
        return exc.code in {214, 700, 709, 710, 719}
    # PyTorch on HIP reports some of these errors under its CUDA API names.
    message = str(exc).casefold()
    return any(marker in message for marker in (
        "hiperrorlaunchfailure",
        "hiperrorillegaladdress",
        "hiperrorcontextisdestroyed",
        "hiperrorassert",
        "cuda error: unspecified launch failure",
        "cuda error: an illegal memory access",
        "cuda error: device-side assert triggered",
    ))


@lru_cache(maxsize=1)
def _hip_completion_runtime() -> Any:
    hip = RocmVulkanImageImporter._load_hip_runtime(None)
    pointer = ctypes.c_void_p
    for name, parameters in (
        ("hipEventCreateWithFlags", (ctypes.POINTER(pointer), ctypes.c_uint)),
        ("hipEventRecord", (pointer, pointer)),
        ("hipEventQuery", (pointer,)),
        ("hipEventDestroy", (pointer,)),
    ):
        function = getattr(hip, name)
        function.argtypes = parameters
        function.restype = ctypes.c_int
    return hip


class RocmCompletionEvent:
    """One-shot stream marker with cleanup that never switches HIP devices."""

    def __init__(self, hip: Any, stream: int):
        self._hip = hip
        self._event = ctypes.c_void_p()
        self._complete = False
        # hipEventDisableTiming keeps the same semantics as torch's ready event.
        code = hip.hipEventCreateWithFlags(ctypes.byref(self._event), 0x2)
        if code:
            raise RocmCompletionEventError("hipEventCreateWithFlags", code)
        code = hip.hipEventRecord(self._event, ctypes.c_void_p(stream))
        if code:
            self.close()
            raise RocmCompletionEventError("hipEventRecord", code)

    @classmethod
    def record_current_stream(cls, device: Any) -> RocmCompletionEvent:
        import torch

        try:
            hip = _hip_completion_runtime()
        except (AttributeError, OSError, RocmVulkanInteropError) as exc:
            raise RocmCompletionEventError(f"HIP event API unavailable: {exc}") from exc
        with torch.cuda.device(device):
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            return cls(hip, stream)

    def query(self) -> bool:
        if self._complete:
            return True
        code = self._hip.hipEventQuery(self._event)
        if code == 600:  # hipErrorNotReady
            return False
        if code:
            raise RocmCompletionEventError("hipEventQuery", code)
        code = self.close()
        if code:
            raise RocmCompletionEventError("hipEventDestroy", code)
        self._complete = True
        return True

    def close(self) -> int:
        event, self._event = self._event, None
        return self._hip.hipEventDestroy(event) if event else 0

    def __del__(self) -> None:
        # A dropped frame can be collected after the driver has reset. Avoid
        # PyTorch's throwing CUDAGuard in the event destructor on that path.
        with suppress(Exception):
            self.close()


class _Win32Handle(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("name", ctypes.c_void_p)]


class _ExternalHandleUnion(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("win32", _Win32Handle)]


class _ExternalMemoryHandleDesc(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _ExternalHandleUnion),
        ("size", ctypes.c_uint64),
        ("flags", ctypes.c_uint),
    ]


class _ExternalMemoryBufferDesc(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
        ("flags", ctypes.c_uint),
    ]


class _ChannelFormatDesc(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("z", ctypes.c_int),
        ("w", ctypes.c_int),
        ("f", ctypes.c_int),
    ]


class _Extent(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_size_t),
        ("height", ctypes.c_size_t),
        ("depth", ctypes.c_size_t),
    ]


class _ExternalMipmappedArrayDesc(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint64),
        ("format_desc", _ChannelFormatDesc),
        ("extent", _Extent),
        ("flags", ctypes.c_uint),
        ("num_levels", ctypes.c_uint),
    ]


class _ExternalSemaphoreHandleDesc(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _ExternalHandleUnion),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _SemaphoreSignalParams(ctypes.Structure):
    _fields_ = [
        ("fence_value", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 8),
    ]


class _ExternalSemaphoreSignalParams(ctypes.Structure):
    _fields_ = [
        ("params", _SemaphoreSignalParams),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _ExternalSemaphoreWaitParams(ctypes.Structure):
    _fields_ = [
        ("params", _SemaphoreSignalParams),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _HipSlot:
    def __init__(self, target, external_memory, array):
        self.target = target
        self.external_memory = external_memory
        self.array = array


class _HipSemaphore:
    def __init__(self, target, external):
        self.target = target
        self.external = external


class _HipBufferSlot:
    def __init__(self, target, external_memory, pointer):
        self.target = target
        self.external_memory = external_memory
        self.pointer = pointer


class RocmVulkanImageImporter:
    """Import Vulkan memory once and copy HIP RGBA tensors into it."""

    _HIP_MEM_HANDLE_OPAQUE_FD = 1
    _HIP_MEM_HANDLE_OPAQUE_WIN32 = 2
    _HIP_MEM_HANDLE_OPAQUE_WIN32_KMT = 3
    _HIP_ARRAY_COLOR_ATTACHMENT = 0x20
    _HIP_MEMCPY_DEVICE_TO_DEVICE = 3

    def __init__(self, *, hip_runtime_path: str | None = None) -> None:
        self._hip = self._load_hip_runtime(hip_runtime_path)
        self._slots: dict[int, _HipSlot] = {}
        self._buffer_slots: dict[int, _HipBufferSlot] = {}
        self._semaphores: dict[int, _HipSemaphore] = {}
        self._copy_stream: Any = None
        self._copy_done: Any = None

    @property
    def capabilities(self) -> VulkanInteropCapabilities:
        return VulkanInteropCapabilities(
            producer="amd-rocm-hip",
            mode=VulkanInteropMode.GPU_COPY,
            external_memory=True,
            external_semaphore=all(
                hasattr(self._hip, name)
                for name in (
                    "hipImportExternalSemaphore",
                    "hipSignalExternalSemaphoresAsync",
                    "hipWaitExternalSemaphoresAsync",
                    "hipDestroyExternalSemaphore",
                )
            ),
            zero_copy=bool(
                getattr(self._hip, "hipExternalMemoryGetMappedBuffer", None)
                and getattr(self._hip, "hipMemcpy2D", None)
            ),
        )

    def _memory_handle_type(self, target: Any) -> int:
        if os.name != "nt":
            return self._HIP_MEM_HANDLE_OPAQUE_FD
        try:
            if int(getattr(target, "handle_type", 0)) == int(
                target.vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT
            ):
                return self._HIP_MEM_HANDLE_OPAQUE_WIN32_KMT
        except Exception:
            pass
        return self._HIP_MEM_HANDLE_OPAQUE_WIN32

    @staticmethod
    def _load_hip_runtime(path: str | None):
        candidates = []
        if path:
            candidates.append(str(path))
        env_path = os.environ.get("D2S_HIP_RUNTIME_PATH")
        if env_path:
            candidates.append(env_path)
        site_packages = python_site_packages()
        candidates.extend(
            glob.glob(str(site_packages / "torch" / "lib" / "amdhip64*.dll"))
        )
        # ROCm SDK wheels ship the versioned HIP runtime (amdhip64_7.dll) under
        # their bin directories; mirror Triton's rocm_sdk discovery so the
        # external-memory API is found without D2S_HIP_RUNTIME_PATH.
        try:
            import rocm_sdk

            candidates.extend(
                str(path) for path in rocm_sdk.find_libraries("amdhip64")
            )
        except Exception:  # pragma: no cover - optional discovery path
            pass
        for sdk_dir in ("_rocm_sdk_core", "_rocm_sdk_devel"):
            candidates.extend(
                glob.glob(
                    str(site_packages / sdk_dir / "bin" / "amdhip64*.dll")
                )
            )
        candidates.extend(("amdhip64.dll", "libamdhip64.so", "libamdhip64.so.6"))
        for candidate in candidates:
            try:
                lib = ctypes.WinDLL(candidate) if os.name == "nt" else ctypes.CDLL(candidate)
                return RocmVulkanImageImporter._configure_functions(lib)
            except (OSError, AttributeError):
                continue
        raise RocmVulkanInteropError(
            "ROCm HIP runtime with external-memory API was not found"
        )

    @staticmethod
    def _configure_functions(lib):
        required = (
            "hipImportExternalMemory",
            "hipExternalMemoryGetMappedMipmappedArray",
            "hipGetMipmappedArrayLevel",
            "hipMemcpy2DToArrayAsync",
            "hipDestroyExternalMemory",
            "hipStreamSynchronize",
        )
        for name in required:
            if not hasattr(lib, name):
                raise AttributeError(name)
        lib.hipImportExternalMemory.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_ExternalMemoryHandleDesc),
        ]
        lib.hipImportExternalMemory.restype = ctypes.c_int
        lib.hipExternalMemoryGetMappedMipmappedArray.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.POINTER(_ExternalMipmappedArrayDesc),
        ]
        lib.hipExternalMemoryGetMappedMipmappedArray.restype = ctypes.c_int
        lib.hipGetMipmappedArrayLevel.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint
        ]
        lib.hipGetMipmappedArrayLevel.restype = ctypes.c_int
        lib.hipMemcpy2DToArrayAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.hipMemcpy2DToArrayAsync.restype = ctypes.c_int
        copy_from_array = getattr(lib, "hipMemcpy2DFromArrayAsync", None)
        if copy_from_array is not None:
            copy_from_array.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            copy_from_array.restype = ctypes.c_int
        sync_copy = getattr(lib, "hipMemcpy2DToArray", None)
        if sync_copy is not None:
            sync_copy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            sync_copy.restype = ctypes.c_int
        lib.hipDestroyExternalMemory.argtypes = [ctypes.c_void_p]
        lib.hipDestroyExternalMemory.restype = ctypes.c_int
        lib.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.hipStreamSynchronize.restype = ctypes.c_int
        for name in (
            "hipImportExternalSemaphore",
            "hipSignalExternalSemaphoresAsync",
            "hipDestroyExternalSemaphore",
        ):
            function = getattr(lib, name, None)
            if function is not None:
                if name == "hipImportExternalSemaphore":
                    function.argtypes = [
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(_ExternalSemaphoreHandleDesc),
                    ]
                elif name == "hipSignalExternalSemaphoresAsync":
                    function.argtypes = [
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(_ExternalSemaphoreSignalParams),
                        ctypes.c_uint,
                        ctypes.c_void_p,
                    ]
                else:
                    function.argtypes = [ctypes.c_void_p]
                function.restype = ctypes.c_int
        for name, argtypes, restype in (
            (
                "hipExternalMemoryGetMappedBuffer",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(_ExternalMemoryBufferDesc)],
                ctypes.c_int,
            ),
            (
                "hipMemcpyAsync",
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p],
                ctypes.c_int,
            ),
            (
                "hipMemcpy",
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int],
                ctypes.c_int,
            ),
            (
                "hipMemcpy2D",
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                 ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int],
                ctypes.c_int,
            ),
        ):
            function = getattr(lib, name, None)
            if function is not None:
                function.argtypes = argtypes
                function.restype = restype
        return lib

    @staticmethod
    def _check(result: int, operation: str) -> None:
        if int(result) != 0:
            raise RocmHipError(operation, int(result))

    def register_slot(self, target: VulkanExportableImage, *, wait: bool = True, defer: bool = False):
        key = id(target)
        if key in self._slots:
            return target.resource
        prepare = getattr(target.context, "prepare_external_image_for_producer", None)
        if not callable(prepare):
            raise RocmVulkanInteropError(
                "Vulkan context cannot establish an external HIP image layout"
            )
        # The OpenXR VulkanContext accepts wait/defer; the Local Viewer interop
        # context does not. Pass only the kwargs the method actually supports so
        # both backends keep working.
        try:
            import inspect

            parameters = inspect.signature(prepare).parameters
        except Exception:  # pragma: no cover - unknown signature
            parameters = {}
        prepare_kwargs = {}
        if "wait" in parameters:
            prepare_kwargs["wait"] = wait
        if "defer" in parameters:
            prepare_kwargs["defer"] = defer
        prepare(target.resource, **prepare_kwargs)
        handle = target.export_handle
        desc = _ExternalMemoryHandleDesc(
            type=self._memory_handle_type(target),
            size=int(target.allocation_size),
            flags=0,
        )
        if os.name == "nt":
            desc.handle.win32.handle = ctypes.c_void_p(int(handle))
        else:
            desc.handle.fd = int(handle)
        external_memory = ctypes.c_void_p()
        self._check(
            self._hip.hipImportExternalMemory(
                ctypes.byref(external_memory), ctypes.byref(desc)
            ),
            "hipImportExternalMemory",
        )
        mapped_desc = _ExternalMipmappedArrayDesc(
            offset=0,
            format_desc=_ChannelFormatDesc(8, 8, 8, 8, 1),
            extent=_Extent(target.width, target.height, 0),
            flags=0,
            num_levels=1,
        )
        mipmap = ctypes.c_void_p()
        try:
            self._check(
                self._hip.hipExternalMemoryGetMappedMipmappedArray(
                    ctypes.byref(mipmap), external_memory, ctypes.byref(mapped_desc)
                ),
                "hipExternalMemoryGetMappedMipmappedArray",
            )
            array = ctypes.c_void_p()
            self._check(
                self._hip.hipGetMipmappedArrayLevel(
                    ctypes.byref(array), mipmap, 0
                ),
                "hipGetMipmappedArrayLevel",
            )
        except Exception:
            self._hip.hipDestroyExternalMemory(external_memory)
            raise
        self._slots[key] = _HipSlot(target, external_memory, array)
        target.close_export_handle()
        return target.resource

    def copy_tensor_from_vulkan(
        self,
        target: VulkanExportableImage,
        tensor: Any,
        *,
        stream: int | None = None,
    ) -> None:
        """Copy an imported Vulkan image into a HIP tensor on the GPU."""
        self.register_slot(target)
        if getattr(tensor, "device", None) is None or str(tensor.device.type) != "cuda":
            raise RocmVulkanInteropError("ROCm Vulkan copy-out requires a HIP tensor")
        if getattr(tensor, "dtype", None) is None or str(tensor.dtype) != "torch.uint8":
            raise RocmVulkanInteropError(
                "ROCm Vulkan copy-out requires torch.uint8 RGBA tensor"
            )
        if getattr(tensor, "ndim", 0) != 3 or tuple(tensor.shape) != (
            target.height,
            target.width,
            4,
        ):
            raise RocmVulkanInteropError(
                "ROCm Vulkan copy-out requires HxWx4 tensor matching target"
            )
        if not bool(tensor.is_contiguous()):
            raise RocmVulkanInteropError(
                "ROCm Vulkan copy-out requires a contiguous tensor"
            )
        copy_from_array = getattr(self._hip, "hipMemcpy2DFromArrayAsync", None)
        if copy_from_array is None:
            raise RocmVulkanInteropError(
                "hipMemcpy2DFromArrayAsync is unavailable"
            )
        if stream is None:
            import torch

            stream = int(
                torch.cuda.current_stream(device=tensor.device).cuda_stream
            )
        slot = self._slots[id(target)]
        row_bytes = int(target.width) * 4
        self._check(
            copy_from_array(
                ctypes.c_void_p(int(tensor.data_ptr())),
                row_bytes,
                slot.array,
                0,
                0,
                row_bytes,
                int(target.height),
                self._HIP_MEMCPY_DEVICE_TO_DEVICE,
                ctypes.c_void_p(int(stream)),
            ),
            "hipMemcpy2DFromArrayAsync",
        )

    def copy_tensor(
        self,
        tensor: Any,
        target: VulkanExportableImage,
        *,
        stream=None,
        synchronous: bool = False,
    ):
        resource = self.register_slot(target)
        if getattr(tensor, "device", None) is None or str(tensor.device.type) != "cuda":
            raise RocmVulkanInteropError("ROCm Vulkan copy requires a HIP tensor")
        if getattr(tensor, "dtype", None) is None or str(tensor.dtype) != "torch.uint8":
            raise RocmVulkanInteropError("ROCm Vulkan copy requires torch.uint8 RGBA tensor")
        if getattr(tensor, "ndim", 0) != 3 or tuple(tensor.shape) != (
            target.height,
            target.width,
            4,
        ):
            raise RocmVulkanInteropError("ROCm Vulkan copy requires HxWx4 tensor matching target")
        if not bool(tensor.is_contiguous()):
            raise RocmVulkanInteropError("ROCm Vulkan copy requires a contiguous tensor")
        if stream is None:
            import torch

            stream = int(torch.cuda.current_stream(device=tensor.device).cuda_stream)
        slot = self._slots[id(target)]
        if synchronous:
            sync_copy = getattr(self._hip, "hipMemcpy2DToArray", None)
            if sync_copy is None:
                raise RocmVulkanInteropError("hipMemcpy2DToArray is unavailable")
            self._check(
                sync_copy(
                    slot.array,
                    0,
                    0,
                    ctypes.c_void_p(int(tensor.data_ptr())),
                    target.width * 4,
                    target.width * 4,
                    target.height,
                    self._HIP_MEMCPY_DEVICE_TO_DEVICE,
                ),
                "hipMemcpy2DToArray",
            )
            return resource
        self._check(
            self._hip.hipMemcpy2DToArrayAsync(
                slot.array,
                0,
                0,
                ctypes.c_void_p(int(tensor.data_ptr())),
                target.width * 4,
                target.width * 4,
                target.height,
                self._HIP_MEMCPY_DEVICE_TO_DEVICE,
                ctypes.c_void_p(int(stream)),
            ),
            "hipMemcpy2DToArrayAsync",
        )
        return resource

    def image_pointer(self, target: VulkanExportableImage) -> int | None:
        """Map a LINEAR exportable image's memory into HIP once (zero-copy).

        Returns the device pointer to the Vulkan image memory or None when the
        driver cannot map image memory as a buffer (callers then fall back to
        the mipmapped-array copy path).
        """
        slot = self._buffer_slots.get(id(target))
        if slot is None:
            try:
                self.register_buffer(target)
            except Exception:
                return None
            slot = self._buffer_slots.get(id(target))
        if slot is None:
            return None
        return int(getattr(slot.pointer, "value", 0) or 0) or None

    def copy_tensor_to_image(
        self,
        tensor: Any,
        target: VulkanExportableImage,
        *,
        stream=None,
    ) -> None:
        """Zero-copy D2D write of a contiguous HxWx4 uint8 tensor into the
        image's mapped (linear) memory using the Vulkan row pitch.

        The tensor is written device-to-device straight into the shared Vulkan
        image memory (no staging, no mipmapped-array API). The synchronous
        hipMemcpy2D completes before returning, so the caller only needs the
        Vulkan GENERAL -> SHADER_READ_ONLY barrier afterwards.
        """
        if not self._hip.hipMemcpy2D:
            raise RocmVulkanInteropError("hipMemcpy2D is unavailable")
        pointer = self.image_pointer(target)
        if pointer is None:
            raise RocmVulkanInteropError(
                "driver cannot map image memory as a HIP buffer"
            )
        if getattr(tensor, "device", None) is None or str(tensor.device.type) != "cuda":
            raise RocmVulkanInteropError("ROCm Vulkan image write requires a HIP tensor")
        if str(getattr(tensor, "dtype", "")) != "torch.uint8":
            raise RocmVulkanInteropError("ROCm Vulkan image write requires torch.uint8 RGBA")
        if getattr(tensor, "ndim", 0) != 3 or tuple(tensor.shape) != (
            target.height,
            target.width,
            4,
        ):
            raise RocmVulkanInteropError(
                "ROCm Vulkan image write requires HxWx4 tensor matching target"
            )
        if not bool(tensor.is_contiguous()):
            raise RocmVulkanInteropError("ROCm Vulkan image write requires a contiguous tensor")
        row_pitch = int(target.row_pitch())
        self._check(
            self._hip.hipMemcpy2D(
                ctypes.c_void_p(pointer),
                row_pitch,
                ctypes.c_void_p(int(tensor.data_ptr())),
                target.width * 4,
                target.width * 4,
                target.height,
                self._HIP_MEMCPY_DEVICE_TO_DEVICE,
            ),
            "hipMemcpy2D(image)",
        )

    def register_buffer(self, target: Any) -> None:
        """Import an exportable Vulkan storage buffer into HIP once."""
        key = id(target)
        if key in self._buffer_slots:
            return
        handle = getattr(target, "export_handle", None)
        allocation_size = int(getattr(target, "allocation_size", 0))
        if handle is None or allocation_size < 1:
            raise RocmVulkanInteropError(
                "exportable Vulkan buffer has no memory handle"
            )
        desc = _ExternalMemoryHandleDesc(
            type=self._memory_handle_type(target),
            size=allocation_size,
            flags=0,
        )
        if os.name == "nt":
            desc.handle.win32.handle = ctypes.c_void_p(int(handle))
        else:
            desc.handle.fd = int(handle)
        external_memory = ctypes.c_void_p()
        self._check(
            self._hip.hipImportExternalMemory(
                ctypes.byref(external_memory), ctypes.byref(desc)
            ),
            "hipImportExternalMemory(buffer)",
        )
        mapped_desc = _ExternalMemoryBufferDesc(
            offset=0,
            size=allocation_size,
            flags=0,
        )
        pointer = ctypes.c_void_p()
        try:
            self._check(
                self._hip.hipExternalMemoryGetMappedBuffer(
                    ctypes.byref(pointer), external_memory, ctypes.byref(mapped_desc)
                ),
                "hipExternalMemoryGetMappedBuffer",
            )
        except Exception:
            self._hip.hipDestroyExternalMemory(external_memory)
            raise
        target.close_export_handle()
        self._buffer_slots[key] = _HipBufferSlot(
            target, external_memory, pointer
        )

    def copy_tensors_to_buffers_and_wait(
        self,
        copies: Any,
        *,
        ready_event: Any = None,
        timeout_s: float = 0.25,
    ) -> None:
        """Copy ``(tensor, buffer)`` pairs and return only once HIP has finished.

        HIP device-to-device copies do not block the host, so a Vulkan read
        submitted right after one can see a partly written buffer. The copies
        run on their own non-blocking stream so they do not queue behind the
        next inference frame; completion is polled with a deadline.
        """
        import torch

        device = copies[0][0].device
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=device, priority=-1)
            self._copy_done = torch.cuda.Event()
        if ready_event is None or not ready_event.query():
            self._copy_stream.wait_stream(torch.cuda.current_stream(device))
        for tensor, target in copies:
            self.copy_tensor_to_buffer(
                tensor, target, stream=int(self._copy_stream.cuda_stream), asynchronous=True
            )
        self._copy_done.record(self._copy_stream)
        deadline = time.perf_counter() + timeout_s
        while not self._copy_done.query():
            if time.perf_counter() > deadline:
                raise RocmVulkanInteropError(
                    f"HIP buffer copy did not finish within {timeout_s * 1000:.0f} ms"
                )
            time.sleep(0)

    def copy_tensor_to_buffer(
        self, tensor: Any, target: Any, *, stream=None, asynchronous: bool = False
    ) -> None:
        """Copy a contiguous HIP tensor into an imported Vulkan buffer."""
        self.register_buffer(target)
        if (
            getattr(tensor, "device", None) is None
            or str(tensor.device.type) != "cuda"
        ):
            raise RocmVulkanInteropError(
                "HIP Vulkan buffer copy requires a HIP tensor"
            )
        if str(getattr(tensor, "dtype", "")) not in {
            "torch.float32",
            "torch.uint8",
            "torch.float16",
        }:
            raise RocmVulkanInteropError(
                "HIP Vulkan buffer copy requires a supported HIP tensor dtype"
            )
        if not bool(tensor.is_contiguous()):
            raise RocmVulkanInteropError(
                "HIP Vulkan buffer copy requires a contiguous tensor"
            )
        byte_count = int(tensor.numel()) * int(tensor.element_size())
        if byte_count > int(getattr(target, "size", 0)):
            raise RocmVulkanInteropError(
                "HIP tensor does not fit in the Vulkan buffer"
            )
        if stream is None:
            import torch

            stream = int(torch.cuda.current_stream(device=tensor.device).cuda_stream)
        slot = self._buffer_slots[id(target)]
        sync_memcpy = None if asynchronous else getattr(self._hip, "hipMemcpy", None)
        if sync_memcpy is not None:
            # hipMemcpy does not block the host for device-to-device copies;
            # callers that read the buffer from Vulkan must wait separately.
            # (hipMemcpyAsync + hipStreamSynchronize in the pipeline thread could
            # hang intermittently and stall the OpenXR compositor.)
            self._check(
                sync_memcpy(
                    slot.pointer,
                    ctypes.c_void_p(int(tensor.data_ptr())),
                    byte_count,
                    self._HIP_MEMCPY_DEVICE_TO_DEVICE,
                ),
                "hipMemcpy(buffer)",
            )
        else:
            self._check(
                self._hip.hipMemcpyAsync(
                    slot.pointer,
                    ctypes.c_void_p(int(tensor.data_ptr())),
                    byte_count,
                    self._HIP_MEMCPY_DEVICE_TO_DEVICE,
                    ctypes.c_void_p(int(stream)),
                ),
                "hipMemcpyAsync(buffer)",
            )

    def copy_buffer_to_tensor(
        self, target: Any, tensor: Any, *, stream: int | None = None
    ) -> None:
        """Copy an imported Vulkan buffer into a contiguous HIP tensor."""
        self.register_buffer(target)
        if (
            getattr(tensor, "device", None) is None
            or str(tensor.device.type) != "cuda"
        ):
            raise RocmVulkanInteropError(
                "HIP Vulkan buffer copy-out requires a HIP tensor"
            )
        if str(getattr(tensor, "dtype", "")) != "torch.uint8":
            raise RocmVulkanInteropError(
                "HIP Vulkan buffer copy-out requires torch.uint8"
            )
        if not bool(tensor.is_contiguous()):
            raise RocmVulkanInteropError(
                "HIP Vulkan buffer copy-out requires a contiguous tensor"
            )
        byte_count = int(tensor.numel()) * int(tensor.element_size())
        if byte_count > int(getattr(target, "size", 0)):
            raise RocmVulkanInteropError(
                "HIP tensor does not fit in the Vulkan buffer"
            )
        if stream is None:
            import torch

            stream = int(torch.cuda.current_stream(device=tensor.device).cuda_stream)
        slot = self._buffer_slots[id(target)]
        async_memcpy = getattr(self._hip, "hipMemcpyAsync", None)
        if async_memcpy is not None:
            self._check(
                async_memcpy(
                    ctypes.c_void_p(int(tensor.data_ptr())),
                    slot.pointer,
                    byte_count,
                    self._HIP_MEMCPY_DEVICE_TO_DEVICE,
                    ctypes.c_void_p(int(stream)),
                ),
                "hipMemcpyAsync(buffer copy-out)",
            )
            return
        sync_memcpy = getattr(self._hip, "hipMemcpy", None)
        if sync_memcpy is None:
            raise RocmVulkanInteropError("HIP device copy API is unavailable")
        self._check(
            sync_memcpy(
                ctypes.c_void_p(int(tensor.data_ptr())),
                slot.pointer,
                byte_count,
                self._HIP_MEMCPY_DEVICE_TO_DEVICE,
            ),
            "hipMemcpy(buffer copy-out)",
        )

    def synchronize(self, *, stream=None) -> None:
        if stream is None:
            import torch

            stream = int(torch.cuda.current_stream().cuda_stream)
        self._check(
            self._hip.hipStreamSynchronize(ctypes.c_void_p(int(stream))),
            "hipStreamSynchronize",
        )

    def register_semaphore(self, target: VulkanExportableSemaphore) -> None:
        if not self.capabilities.external_semaphore:
            raise RocmVulkanInteropError("HIP external semaphore API is unavailable")
        if bool(getattr(target, "timeline", False)):
            raise RocmVulkanInteropError(
                "HIP timeline external semaphore is not implemented"
            )
        key = id(target)
        if key in self._semaphores:
            return
        handle = target.export_handle
        desc = _ExternalSemaphoreHandleDesc(
            type=(
                self._HIP_MEM_HANDLE_OPAQUE_WIN32
                if os.name == "nt"
                else self._HIP_MEM_HANDLE_OPAQUE_FD
            ),
            flags=0,
        )
        if os.name == "nt":
            desc.handle.win32.handle = ctypes.c_void_p(int(handle))
        else:
            desc.handle.fd = int(handle)
        external = ctypes.c_void_p()
        self._check(
            self._hip.hipImportExternalSemaphore(
                ctypes.byref(external), ctypes.byref(desc)
            ),
            "hipImportExternalSemaphore",
        )
        target.close_export_handle()
        self._semaphores[key] = _HipSemaphore(target, external)

    def signal_semaphore(self, target: VulkanExportableSemaphore, *, stream=None, value=None) -> None:
        # The shared output adapter supplies counters for CUDA timelines. HIP
        # imports binary semaphores only, so these counters have no meaning here.
        if stream is None:
            import torch

            stream = int(torch.cuda.current_stream().cuda_stream)
        semaphore = self._semaphores.get(id(target))
        if semaphore is None:
            raise RocmVulkanInteropError("HIP external semaphore is not registered")
        params = _ExternalSemaphoreSignalParams(
            params=_SemaphoreSignalParams(fence_value=0), flags=0
        )
        handles = (ctypes.c_void_p * 1)(semaphore.external)
        self._check(
            self._hip.hipSignalExternalSemaphoresAsync(
                handles, ctypes.byref(params), 1, ctypes.c_void_p(int(stream))
            ),
            "hipSignalExternalSemaphoresAsync",
        )

    def wait_semaphore(self, target: VulkanExportableSemaphore, *, stream=None, value=None) -> None:
        if stream is None:
            import torch

            stream = int(torch.cuda.current_stream().cuda_stream)
        wait_external = getattr(self._hip, "hipWaitExternalSemaphoresAsync", None)
        if wait_external is None:
            raise RocmVulkanInteropError(
                "HIP external semaphore wait API is unavailable"
            )
        semaphore = self._semaphores.get(id(target))
        if semaphore is None:
            raise RocmVulkanInteropError("HIP external semaphore is not registered")
        params = _ExternalSemaphoreWaitParams(
            params=_SemaphoreSignalParams(fence_value=0), flags=0
        )
        handles = (ctypes.c_void_p * 1)(semaphore.external)
        self._check(
            wait_external(
                handles,
                ctypes.byref(params),
                1,
                ctypes.c_void_p(int(stream)),
            ),
            "hipWaitExternalSemaphoresAsync",
        )

    def close(self) -> None:
        destroy_semaphore = getattr(self._hip, "hipDestroyExternalSemaphore", None)
        if destroy_semaphore is not None:
            for semaphore in tuple(self._semaphores.values()):
                self._check(
                    destroy_semaphore(semaphore.external),
                    "hipDestroyExternalSemaphore",
                )
        self._semaphores.clear()
        for slot in tuple(self._slots.values()):
            self._check(
                self._hip.hipDestroyExternalMemory(slot.external_memory),
                "hipDestroyExternalMemory",
            )
        self._slots.clear()
        for slot in tuple(self._buffer_slots.values()):
            self._check(
                self._hip.hipDestroyExternalMemory(slot.external_memory),
                "hipDestroyExternalMemory",
            )
        self._buffer_slots.clear()
