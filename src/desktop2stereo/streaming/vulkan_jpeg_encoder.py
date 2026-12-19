"""GPU baseline JPEG encoding; only the final compressed stream is mapped by the CPU."""

from __future__ import annotations

import os
import struct
import time
from pathlib import Path
from typing import Any

from viewer.vulkan_compute_pipeline import VulkanComputePipeline
from viewer.vulkan_context import VulkanContext, VulkanContextConfig
from viewer.vulkan_descriptors import DescriptorBinding, DescriptorBudget, VulkanDescriptorArena, VulkanStorageBuffer
from viewer.vulkan_resources import VulkanExportableBuffer, VulkanExportableSemaphore


class VulkanJpegEncoder:
    """One bounded, synchronous slot, called by the MJPEG latest-frame worker.

    Pixels and intermediate coefficients stay in device-local memory. Waiting
    for a slot prevents reuse before Vulkan has finished reading imported data.
    CPU synchronization is explicit; this is not a claim of strict zero-copy.
    """

    def __init__(self, *, device: Any, quality: int = 90) -> None:
        import torch

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("GPU JPEG requires a CUDA/HIP device")
        self.quality = max(1, min(100, int(quality)))
        self.context = None
        self.importer = None
        self.ready = None
        self.arena = None
        self.pipelines: list[Any] = []
        self.buffers: list[Any] = []
        self.shape = None
        self.last_timing_ms: dict[str, float] = {}
        self._last_timeline = 0
        self._closed = False
        try:
            torch.cuda.set_device(self.device)
            extensions = (
                "VK_KHR_external_memory",
                "VK_KHR_external_memory_win32" if os.name == "nt" else "VK_KHR_external_memory_fd",
                *VulkanExportableSemaphore.required_device_extensions(),
            )
            self.context = VulkanContext.create(
                VulkanContextConfig(
                    application_name="Desktop2Stereo GPU JPEG",
                    preferred_device_name=torch.cuda.get_device_name(self.device),
                    required_device_extensions=extensions,
                    frame_context_count=1,
                )
            )
            self._create_importer()
        except Exception:
            self.close()
            raise

    def _create_importer(self) -> None:
        import torch

        if self.ready is None:
            self.ready = VulkanExportableSemaphore(self.context, label="jpeg-input-ready")
        if torch.version.hip:
            from viewer.rocm_vulkan_interop import RocmVulkanImageImporter

            self.importer = RocmVulkanImageImporter()
        else:
            from viewer.cuda_vulkan_interop import CudaVulkanImageImporter

            self.importer = CudaVulkanImageImporter()
        self.importer.register_semaphore(self.ready)

    def _ensure_shape(self, width: int, height: int) -> None:
        if self.shape == (width, height):
            return
        self._release_frame_resources()
        if not (1 <= width <= 65535 and 1 <= height <= 65535):
            raise ValueError("baseline JPEG dimensions must be in 1..65535")
        from streaming.jpeg_tables import build_jpeg_tables

        context = self.context
        vk = context.vk
        tables = build_jpeg_tables(width, height, self.quality)
        header = tables.header
        self.header_bytes = len(header)
        self.mcu_count = ((width + 7) // 8) * ((height + 7) // 8)
        self.output_capacity = (self.header_bytes + self.mcu_count * 2048 + 5) & ~3
        sizes = [
            width * height * 3 * 4,
            self.mcu_count * 192 * 4,
            self.mcu_count * 2048,
            self.mcu_count * 4,
            (self.mcu_count + 1) * 4,
            self.output_capacity,
        ]
        limit = int(vk.vkGetPhysicalDeviceProperties(context.physical_device).limits.maxStorageBufferRange)
        if max(sizes) > limit:
            raise ValueError(f"GPU JPEG output {width}x{height} exceeds storage buffer limit {limit}")
        try:
            if self.importer is None:
                self._create_importer()
            # Device-local scratch is never mapped. Only metadata and JPEG bytes are host visible.
            self.pixels, self.coeff, self.scratch, self.lengths, self.offsets = [
                self._device_buffer(size, label)
                for size, label in zip(sizes[:5], ("pixels", "coefficients", "entropy", "lengths", "offsets"))
            ]
            self.quant = self._host_buffer(128 * 4)
            self.huff = self._host_buffer(1024 * 4)
            self.header = self._host_buffer(len(header) * 4)
            self.result = self._host_buffer(8)
            self.output = self._host_buffer(self.output_capacity)
            self.quant.write_bytes(struct.pack("<128I", *tables.quant_words))
            self.huff.write_bytes(struct.pack("<1024I", *tables.huffman_words))
            self.header.write_bytes(struct.pack(f"<{len(header)}I", *header))
            shader_root = Path(__file__).resolve().parents[1] / "shaders"
            specs = [
                ("coeff", [self.pixels, self.quant, self.coeff], 16),
                ("entropy", [self.coeff, self.huff, self.scratch, self.lengths], 4),
                ("offsets", [self.lengths, self.offsets, self.result], 12),
                ("assemble", [self.header, self.scratch, self.offsets, self.result, self.output], 12),
            ]
            self.arena = VulkanDescriptorArena(
                context, DescriptorBudget(max_sets=4, storage_buffers_per_set=5, storage_images_per_set=0)
            )
            self.descriptors = []
            for name, buffers, push_size in specs:
                pipeline = VulkanComputePipeline(
                    context,
                    shader_root / f"d2s_jpeg_{name}.spv",
                    descriptor_bindings=[
                        DescriptorBinding(i, vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) for i in range(len(buffers))
                    ],
                    push_constants_size=push_size,
                )
                self.pipelines.append(pipeline)
                descriptor = self.arena.allocate(pipeline.descriptor_set_layout)
                self.descriptors.append(descriptor)
                for i, buffer in enumerate(buffers):
                    self.arena.update_storage_buffer(descriptor, i, buffer)
            self.importer.register_buffer(self.pixels)
            self.shape = (width, height)
        except Exception:
            self._release_frame_resources()
            raise

    def _device_buffer(self, size: int, label: str) -> Any:
        buffer = VulkanExportableBuffer(self.context, size, label=f"jpeg-{label}")
        self.buffers.append(buffer)
        return buffer

    def _host_buffer(self, size: int) -> Any:
        buffer = VulkanStorageBuffer(self.context, size)
        self.buffers.append(buffer)
        return buffer

    def _barrier(self, cmd: Any, *, host: bool = False) -> None:
        vk = self.context.vk
        vk.vkCmdPipelineBarrier(
            cmd,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_PIPELINE_STAGE_HOST_BIT if host else vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            [
                vk.VkMemoryBarrier(
                    sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                    dstAccessMask=vk.VK_ACCESS_HOST_READ_BIT if host else vk.VK_ACCESS_SHADER_READ_BIT,
                )
            ],
            0,
            None,
            0,
            None,
        )

    def encode(self, frame: Any) -> bytes:
        import torch

        if self._closed:
            raise RuntimeError("GPU JPEG encoder is closed")
        if not isinstance(frame, torch.Tensor) or frame.device != self.device or not frame.is_cuda:
            raise ValueError("GPU JPEG input must be on the configured CUDA/HIP device")
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != torch.uint8:
            raise ValueError("GPU JPEG expects HWC RGB uint8 input")
        started = time.perf_counter()
        height, width, _ = frame.shape
        self._ensure_shape(int(width), int(height))
        pixels = frame.to(dtype=torch.float32).contiguous()
        stream = int(torch.cuda.current_stream(frame.device).cuda_stream)
        self.importer.copy_tensor_to_buffer(pixels, self.pixels, stream=stream)
        self.importer.signal_semaphore(self.ready, stream=stream)
        params = struct.pack("<3I", self.mcu_count, self.header_bytes, self.output_capacity)

        def encode_passes(cmd: Any) -> None:
            self.pipelines[0].record_dispatch(
                cmd,
                group_count_x=(width + 7) // 8,
                group_count_y=(height + 7) // 8,
                group_count_z=3,
                descriptor_set=self.descriptors[0],
                push_constants=struct.pack("<4I", width, height, width * 3, 1),
            )
            self._barrier(cmd)
            self.pipelines[1].record_dispatch(
                cmd,
                group_count_x=(self.mcu_count + 63) // 64,
                descriptor_set=self.descriptors[1],
                push_constants=struct.pack("<I", self.mcu_count),
            )
            self._barrier(cmd)
            self.pipelines[2].record_dispatch(cmd, descriptor_set=self.descriptors[2], push_constants=params)
            self._barrier(cmd, host=True)

        self._last_timeline = self.context.submit_on("compute", encode_passes, wait_semaphore=self.ready.semaphore)
        self.context.wait_for_timeline(self._last_timeline)
        length, status = struct.unpack("<2I", self.result.read_bytes(8))
        if status or not (2 <= length <= self.output_capacity):
            raise RuntimeError(f"GPU JPEG bitstream rejected: status={status}, bytes={length}")
        groups = (length + 255) // 256
        gx = min(groups, 65535)

        def assemble(cmd: Any) -> None:
            self._barrier(cmd)
            self.pipelines[3].record_dispatch(
                cmd,
                group_count_x=gx,
                group_count_y=(groups + gx - 1) // gx,
                descriptor_set=self.descriptors[3],
                push_constants=params,
            )
            self._barrier(cmd, host=True)

        self._last_timeline = self.context.submit_on("compute", assemble)
        self.context.wait_for_timeline(self._last_timeline)
        payload = self.output.read_bytes(length)
        self.last_timing_ms = {"encode_and_transfer": (time.perf_counter() - started) * 1000.0}
        return payload

    def _release_frame_resources(self) -> None:
        if self.context is not None and self._last_timeline:
            self.context.wait_for_timeline(self._last_timeline)
        # Imported allocations must be released before destroying Vulkan memory.
        if self.importer is not None and self.buffers:
            self.importer.close()
            self.importer = None
            self.ready.close()
            self.ready = None
        for pipeline in self.pipelines:
            pipeline.close()
        self.pipelines.clear()
        if self.arena is not None:
            self.arena.close()
            self.arena = None
        for buffer in reversed(self.buffers):
            buffer.close()
        self.buffers.clear()
        self.shape = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._release_frame_resources()
        if self.importer is not None:
            self.importer.close()
            self.importer = None
        if self.ready is not None:
            self.ready.close()
            self.ready = None
        if self.context is not None:
            self.context.close()
            self.context = None
