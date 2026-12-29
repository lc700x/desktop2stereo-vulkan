//! Cross-adapter frame transfer.
//!
//! WGC on a card that does not own the captured monitor costs about one display
//! frame, and reads a Magnifier window as black. In that case capture runs on the
//! owning card, and its copy queue moves each frame into a D3D12 cross-adapter
//! heap that the compute card imports through CUDA or HIP (`wc_rocm` includes
//! this file). No pixel is touched by the CPU. Python waits on the shared D3D12
//! fence.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use parking_lot::Mutex;
use windows::Win32::Foundation::{CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, LUID};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter, IDXGIDevice, IDXGIFactory4, IDXGIResource1,
};
use windows::Win32::System::Threading::GetCurrentProcess;
use windows::core::{Interface, PCWSTR, Result};

const RING: usize = 3;
const GENERIC_ALL: u32 = 0x1000_0000;

/// NT handle closed on drop.
struct Handle(HANDLE);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

impl Handle {
    fn duplicate(&self) -> Result<usize> {
        let mut copy = HANDLE::default();
        unsafe {
            let process = GetCurrentProcess();
            DuplicateHandle(process, self.0, process, &mut copy, 0, false, DUPLICATE_SAME_ACCESS)?;
        }
        Ok(copy.0 as usize)
    }
}

/// What the CUDA side needs to import one ring of buffers.
pub struct Published {
    generation: u64,
    fence: Handle,
    heaps: Vec<Handle>,
    size: u64,
    pitch: u32,
    width: u32,
    height: u32,
}

unsafe impl Send for Published {}

impl Published {
    /// (generation, fence handle, heap handles, heap size, row pitch, width, height).
    /// The handles are duplicates that the caller must close.
    pub fn duplicate(&self) -> Result<(u64, usize, Vec<usize>, u64, u32, u32, u32)> {
        let heaps = self.heaps.iter().map(Handle::duplicate).collect::<Result<Vec<_>>>()?;
        Ok((
            self.generation,
            self.fence.duplicate()?,
            heaps,
            self.size,
            self.pitch,
            self.width,
            self.height,
        ))
    }
}

/// State shared between the capture thread and Python.
pub struct Shared {
    pub published: Mutex<Option<Published>>,
    /// Slot Python is reading; the capture thread does not write it.
    pub held_slot: AtomicI32,
}

impl Shared {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            published: Mutex::new(None),
            held_slot: AtomicI32::new(-1),
        })
    }

    pub fn reset(&self) {
        *self.published.lock() = None;
        self.held_slot.store(-1, Ordering::Release);
    }
}

struct Slot {
    shared11: ID3D11Texture2D,
    _shared12: ID3D12Resource,
    _heap: ID3D12Heap,
    _buffer: ID3D12Resource,
    _allocator: ID3D12CommandAllocator,
    list: ID3D12CommandList,
    last_value: u64,
}

pub struct CrossTransfer {
    capture: ID3D12Device,
    target: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence11: ID3D11Fence,
    fence11_on_12: ID3D12Fence,
    _target_fence: ID3D12Fence,
    capture_fence: ID3D12Fence,
    slots: Vec<Slot>,
    shared: Arc<Shared>,
    width: u32,
    height: u32,
    value: u64,
    generation: u64,
    previous: usize,
}

unsafe impl Send for CrossTransfer {}

/// Adapter that owns a monitor, with the monitor's desktop size.
pub fn monitor_adapter(monitor: *mut std::ffi::c_void) -> Option<(LUID, u32, u32)> {
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let mut adapter_index = 0;
        while let Ok(adapter) = factory.EnumAdapters1(adapter_index) {
            let mut output_index = 0;
            while let Ok(output) = adapter.EnumOutputs(output_index) {
                if let Ok(desc) = output.GetDesc() {
                    if desc.Monitor.0 == monitor {
                        let rect = desc.DesktopCoordinates;
                        return Some((
                            adapter.GetDesc1().ok()?.AdapterLuid,
                            (rect.right - rect.left) as u32,
                            (rect.bottom - rect.top) as u32,
                        ));
                    }
                }
                output_index += 1;
            }
            adapter_index += 1;
        }
        None
    }
}

impl CrossTransfer {
    /// `device` is the D3D11 capture device; `target_luid` is the compute card.
    pub fn open(
        device: &ID3D11Device,
        target_luid: LUID,
        width: u32,
        height: u32,
        shared: Arc<Shared>,
    ) -> Result<Self> {
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
            let capture_adapter: IDXGIAdapter = device.cast::<IDXGIDevice>()?.GetAdapter()?;
            let target_adapter: IDXGIAdapter = factory.EnumAdapterByLuid(target_luid)?;
            let mut capture: Option<ID3D12Device> = None;
            D3D12CreateDevice(&capture_adapter, D3D_FEATURE_LEVEL_11_0, &mut capture)?;
            let capture = capture.unwrap();
            let mut target: Option<ID3D12Device> = None;
            D3D12CreateDevice(&target_adapter, D3D_FEATURE_LEVEL_11_0, &mut target)?;
            let target = target.unwrap();

            let queue: ID3D12CommandQueue = capture.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;

            // D3D11 -> D3D12 ordering on the capture card.
            let mut fence11: Option<ID3D11Fence> = None;
            device
                .cast::<ID3D11Device5>()?
                .CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence11)?;
            let fence11 = fence11.unwrap();
            let handle = Handle(fence11.CreateSharedHandle(None, GENERIC_ALL, PCWSTR::null())?);
            let mut fence11_on_12: Option<ID3D12Fence> = None;
            capture.OpenSharedHandle(handle.0, &mut fence11_on_12)?;

            // Capture card -> CUDA card ordering.
            let flags = D3D12_FENCE_FLAGS(D3D12_FENCE_FLAG_SHARED.0 | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER.0);
            let target_fence: ID3D12Fence = target.CreateFence(0, flags)?;
            let fence_handle = Handle(target.CreateSharedHandle(&target_fence, None, GENERIC_ALL, PCWSTR::null())?);
            let mut capture_fence: Option<ID3D12Fence> = None;
            capture.OpenSharedHandle(fence_handle.0, &mut capture_fence)?;

            let mut transfer = Self {
                capture,
                target,
                queue,
                fence11,
                fence11_on_12: fence11_on_12.unwrap(),
                _target_fence: target_fence,
                capture_fence: capture_fence.unwrap(),
                slots: Vec::new(),
                shared,
                width: 0,
                height: 0,
                value: 0,
                generation: 0,
                previous: 0,
            };
            transfer.allocate(device, width, height, fence_handle)?;
            Ok(transfer)
        }
    }

    unsafe fn allocate(&mut self, device: &ID3D11Device, width: u32, height: u32, fence: Handle) -> Result<()> {
        unsafe {
            let format = DXGI_FORMAT_B8G8R8A8_UNORM;
            let pitch = (width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let size = (u64::from(pitch) * u64::from(height)).next_multiple_of(65536);
            let heap_desc = D3D12_HEAP_DESC {
                SizeInBytes: size,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    CreationNodeMask: 1,
                    VisibleNodeMask: 1,
                    ..Default::default()
                },
                Alignment: 65536,
                Flags: D3D12_HEAP_FLAGS(D3D12_HEAP_FLAG_SHARED.0 | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0),
            };
            let buffer_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
                ..Default::default()
            };
            let texture_desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
                CPUAccessFlags: 0,
                MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
            };

            let mut slots = Vec::with_capacity(RING);
            let mut heaps = Vec::with_capacity(RING);
            for _ in 0..RING {
                let mut shared11 = None;
                device.CreateTexture2D(&texture_desc, None, Some(&mut shared11))?;
                let shared11: ID3D11Texture2D = shared11.unwrap();
                let handle = Handle(shared11.cast::<IDXGIResource1>()?.CreateSharedHandle(
                    None,
                    GENERIC_ALL,
                    PCWSTR::null(),
                )?);
                let mut shared12: Option<ID3D12Resource> = None;
                self.capture.OpenSharedHandle(handle.0, &mut shared12)?;
                let shared12 = shared12.unwrap();

                let mut heap: Option<ID3D12Heap> = None;
                self.target.CreateHeap(&heap_desc, &mut heap)?;
                let heap = heap.unwrap();
                let heap_handle = Handle(self.target.CreateSharedHandle(&heap, None, GENERIC_ALL, PCWSTR::null())?);
                let mut capture_heap: Option<ID3D12Heap> = None;
                self.capture.OpenSharedHandle(heap_handle.0, &mut capture_heap)?;
                let mut buffer: Option<ID3D12Resource> = None;
                self.capture.CreatePlacedResource(
                    &capture_heap.unwrap(),
                    0,
                    &buffer_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )?;
                let buffer = buffer.unwrap();

                let allocator: ID3D12CommandAllocator =
                    self.capture.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.capture
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                // The copy locations borrow the resources without adding a reference.
                let destination = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&buffer),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: width,
                                Height: height,
                                Depth: 1,
                                RowPitch: pitch,
                            },
                        },
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&shared12),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
                list.Close()?;

                heaps.push(heap_handle);
                slots.push(Slot {
                    shared11,
                    _shared12: shared12,
                    _heap: heap,
                    _buffer: buffer,
                    _allocator: allocator,
                    list: list.cast()?,
                    last_value: 0,
                });
            }

            self.slots = slots;
            self.width = width;
            self.height = height;
            self.generation += 1;
            self.shared.held_slot.store(-1, Ordering::Release);
            *self.shared.published.lock() = Some(Published {
                generation: self.generation,
                fence,
                heaps,
                size,
                pitch,
                width,
                height,
            });
            Ok(())
        }
    }

    /// Queue one captured frame. Returns (slot, fence value, generation), or
    /// `None` when the capture card has not finished the slot's previous copy.
    pub fn submit(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        texture: &ID3D11Texture2D,
        width: u32,
        height: u32,
    ) -> Result<Option<(usize, u64, u64)>> {
        unsafe {
            if width != self.width || height != self.height {
                self.wait_idle()?;
                let fence = match self.shared.published.lock().take() {
                    Some(published) => published.fence,
                    None => return Ok(None),
                };
                self.allocate(device, width, height, fence)?;
            }
            let held = self.shared.held_slot.load(Ordering::Acquire);
            let mut index = (self.previous + 1) % RING;
            if index as i32 == held {
                index = (index + 1) % RING;
            }
            if self.capture_fence.GetCompletedValue() < self.slots[index].last_value {
                return Ok(None);
            }
            self.value += 1;
            let value = self.value;
            let slot = &mut self.slots[index];
            let region = D3D11_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: width,
                bottom: height,
                back: 1,
            };
            context.CopySubresourceRegion(&slot.shared11, 0, 0, 0, 0, texture, 0, Some(&region));
            context.cast::<ID3D11DeviceContext4>()?.Signal(&self.fence11, value)?;
            context.Flush();
            self.queue.Wait(&self.fence11_on_12, value)?;
            self.queue.ExecuteCommandLists(&[Some(slot.list.clone())]);
            self.queue.Signal(&self.capture_fence, value)?;
            slot.last_value = value;
            self.previous = index;
            Ok(Some((index, value, self.generation)))
        }
    }

    /// Block until queued copies finish, before their resources are released.
    fn wait_idle(&self) -> Result<()> {
        unsafe {
            // A null event makes this call wait until the value is reached.
            self.capture_fence
                .SetEventOnCompletion(self.value, HANDLE::default())
        }
    }
}

impl Drop for CrossTransfer {
    fn drop(&mut self) {
        let _ = self.wait_idle();
    }
}
