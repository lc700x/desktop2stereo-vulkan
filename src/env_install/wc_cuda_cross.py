"""CUDA or HIP side of cross-adapter capture: import the D3D12 buffers and wait on their fence."""

import ctypes

import torch

_D3D12_HEAP = 4  # cudaExternalMemoryHandleTypeD3D12Heap
_D3D12_FENCE = 4  # cudaExternalSemaphoreHandleTypeD3D12Fence
_DEVICE_TO_DEVICE = 3


class _Win32Handle(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_void_p), ("name", ctypes.c_void_p)]


class _HandleUnion(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("win32", _Win32Handle), ("object", ctypes.c_void_p)]


class _MemoryHandleDesc(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("handle", _HandleUnion), ("size", ctypes.c_ulonglong),
                ("flags", ctypes.c_uint), ("reserved", ctypes.c_uint * 16)]


class _BufferDesc(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_ulonglong), ("size", ctypes.c_ulonglong), ("flags", ctypes.c_uint),
                ("reserved", ctypes.c_uint * 16)]


class _SemaphoreHandleDesc(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("handle", _HandleUnion), ("flags", ctypes.c_uint),
                ("reserved", ctypes.c_uint * 16)]


class _Fence(ctypes.Structure):
    _fields_ = [("value", ctypes.c_ulonglong)]


class _NvSciSync(ctypes.Union):
    _fields_ = [("fence", ctypes.c_void_p), ("reserved", ctypes.c_ulonglong)]


class _KeyedMutex(ctypes.Structure):
    _fields_ = [("key", ctypes.c_ulonglong), ("timeoutMs", ctypes.c_uint)]


class _WaitValues(ctypes.Structure):
    _fields_ = [("fence", _Fence), ("nvSciSync", _NvSciSync), ("keyedMutex", _KeyedMutex),
                ("reserved", ctypes.c_uint * 10)]


class _WaitParams(ctypes.Structure):
    _fields_ = [("params", _WaitValues), ("flags", ctypes.c_uint), ("reserved", ctypes.c_uint * 16)]


def _check(result, operation):
    if result != 0:
        raise RuntimeError(f"{operation} failed: {result}")


class HipRuntime:
    """amdhip64 under the CUDA runtime names CrossBridge calls; structs and values match."""

    def __init__(self, hip_path):
        # A private handle: CrossBridge sets argtypes that differ from the wrapper's own.
        self._hip = ctypes.WinDLL(hip_path)

    def __getattr__(self, name):
        return getattr(self._hip, "hip" + name.removeprefix("cuda"))


class CrossBridge:
    """Copies the selected cross-adapter slot into a CUDA tensor, like the D3D11 bridge."""

    def __init__(
        self, native, cudart, device_id=0, reuse_output_buffer=False, output_buffer_count=3, defer_sync=False
    ):
        """``defer_sync`` returns the tensor before its copy ends, for consumers ordered on the same
        stream. The caller then calls ``wait()`` before taking the next frame."""
        self._defer_sync = bool(defer_sync)
        self._pending = None
        self._native = native
        self._cudart = cudart
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.reuse_output_buffer = bool(reuse_output_buffer)
        self.output_buffer_count = max(2, int(output_buffer_count))
        self.width = self.height = 0
        self._generation = 0
        self._memories = []
        self._pointers = []
        self._semaphore = ctypes.c_void_p()
        self._pitch = 0
        self._slot = self._value = 0
        self._pool = []
        self._pool_index = 0
        cudart.cudaMemcpy2DAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
        ]
        cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        cudart.cudaFree.argtypes = [ctypes.c_void_p]
        cudart.cudaDestroyExternalMemory.argtypes = [ctypes.c_void_p]
        cudart.cudaDestroyExternalSemaphore.argtypes = [ctypes.c_void_p]
        cudart.cudaWaitExternalSemaphoresAsync.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_WaitParams), ctypes.c_uint, ctypes.c_void_p,
        ]

    def select(self, frame):
        """Point at a frame's slot. Returns None for a frame from replaced buffers."""
        if frame.cross_generation != self._generation:
            self._import()
        if frame.cross_generation != self._generation:
            return None
        self._slot, self._value = frame.cross_slot, frame.cross_value
        return self

    def _import(self):
        info = self._native.cross_handles()
        if info is None:
            return
        generation, fence, heaps, size, pitch, width, height = info
        try:
            self.close()
            self._cudart.cudaSetDevice(self.device_id)
            for heap in heaps:
                desc = _MemoryHandleDesc(type=_D3D12_HEAP, size=size)
                desc.handle.win32.handle = heap
                memory, pointer = ctypes.c_void_p(), ctypes.c_void_p()
                _check(self._cudart.cudaImportExternalMemory(ctypes.byref(memory), ctypes.byref(desc)),
                       "cudaImportExternalMemory")
                self._memories.append(memory)
                mapped = _BufferDesc(size=size)
                _check(self._cudart.cudaExternalMemoryGetMappedBuffer(
                    ctypes.byref(pointer), memory, ctypes.byref(mapped)), "cudaExternalMemoryGetMappedBuffer")
                self._pointers.append(pointer)
            desc = _SemaphoreHandleDesc(type=_D3D12_FENCE)
            desc.handle.win32.handle = fence
            _check(self._cudart.cudaImportExternalSemaphore(ctypes.byref(self._semaphore), ctypes.byref(desc)),
                   "cudaImportExternalSemaphore")
            self._generation, self._pitch, self.width, self.height = generation, pitch, width, height
            print(f"[capture] Monitor is on another GPU: capturing there, copying {width}x{height} "
                  "to the compute GPU over PCIe", flush=True)
        finally:
            # CUDA keeps its own reference to imported D3D12 objects.
            close_handle = ctypes.windll.kernel32.CloseHandle
            for handle in (fence, *heaps):
                close_handle(ctypes.c_void_p(handle))

    def _target(self):
        shape = (self.height, self.width, 4)
        if not self.reuse_output_buffer:
            return torch.empty(shape, dtype=torch.uint8, device=self.device)
        if not self._pool:
            self._pool = [torch.empty(shape, dtype=torch.uint8, device=self.device)
                          for _ in range(self.output_buffer_count)]
        tensor = self._pool[self._pool_index]
        self._pool_index = (self._pool_index + 1) % self.output_buffer_count
        return tensor

    def update(self, stream):
        tensor = self._target()
        handle = ctypes.c_void_p(stream.cuda_stream)
        params = _WaitParams()
        params.params.fence.value = self._value
        _check(self._cudart.cudaWaitExternalSemaphoresAsync(
            ctypes.byref(self._semaphore), ctypes.byref(params), 1, handle), "cudaWaitExternalSemaphoresAsync")
        row = self.width * 4
        _check(self._cudart.cudaMemcpy2DAsync(
            tensor.data_ptr(), row, self._pointers[self._slot], self._pitch,
            row, self.height, _DEVICE_TO_DEVICE, handle), "cudaMemcpy2DAsync")
        # The slot is rewritten once the next frame is taken, so its copy must end before then.
        if self._defer_sync:
            self._pending = torch.cuda.Event()
            self._pending.record(stream)
        else:
            _check(self._cudart.cudaStreamSynchronize(handle), "cudaStreamSynchronize")
        return tensor

    def wait(self):
        """Finish a deferred copy."""
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.synchronize()

    def close(self):
        self.wait()
        for pointer in self._pointers:
            self._cudart.cudaFree(pointer)
        for memory in self._memories:
            self._cudart.cudaDestroyExternalMemory(memory)
        if self._semaphore:
            self._cudart.cudaDestroyExternalSemaphore(self._semaphore)
        self._pointers, self._memories, self._pool = [], [], []
        self._semaphore = ctypes.c_void_p()
        self._generation = 0
