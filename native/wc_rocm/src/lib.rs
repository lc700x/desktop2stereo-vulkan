use parking_lot::{Condvar, Mutex};
use pyo3::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HMODULE;
use windows::Win32::Foundation::{LPARAM, LUID, WPARAM};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_1};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_FENCE_FLAG_SHARED,
    D3D11_QUERY_DESC, D3D11_QUERY_EVENT, D3D11_RESOURCE_MISC_SHARED, D3D11_SDK_VERSION,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11CreateDevice, ID3D11Asynchronous, ID3D11Device,
    ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4, ID3D11Fence, ID3D11Query,
    ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::System::WinRT::{
    CreateDispatcherQueueController, DQTAT_COM_NONE, DQTYPE_THREAD_CURRENT, DispatcherQueueOptions,
};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, GetMessageW, MSG, PostThreadMessageW, TranslateMessage, WM_QUIT,
};
use windows::core::Interface;
use windows::core::PCWSTR;

use windows_capture::capture::{Context, GraphicsCaptureApiHandler};
use windows_capture::frame::Frame;
use windows_capture::graphics_capture_api::{GraphicsCaptureApi, InternalCaptureControl};
use windows_capture::monitor::Monitor;
use windows_capture::settings::{
    ColorFormat, CursorCaptureSettings, DirtyRegionSettings, DrawBorderSettings,
    GraphicsCaptureItemType, MinimumUpdateIntervalSettings, SecondaryWindowSettings,
};
use windows_capture::window::Window;

#[path = "../../wgc_exclusion_control.rs"]
mod wgc_exclusion_control;
#[path = "../../wc_cuda/src/cross.rs"]
mod cross;

#[derive(thiserror::Error, Debug)]
pub enum WcCudaError {
    #[error("Windows API error: {0}")]
    Windows(#[from] windows::core::Error),
    #[error("AdapterNotFound")]
    AdapterNotFound,
    #[error("Python error: {0}")]
    Python(#[from] PyErr),
    #[error("Capture error: {0}")]
    Capture(String),
    #[error("Item conversion failed")]
    ItemConvertFailed,
}

impl From<WcCudaError> for PyErr {
    fn from(err: WcCudaError) -> PyErr {
        pyo3::exceptions::PyRuntimeError::new_err(err.to_string())
    }
}

pub fn create_d3d_device_with_luid(
    luid: Option<LUID>,
) -> Result<(ID3D11Device, ID3D11DeviceContext), WcCudaError> {
    let adapter = if let Some(luid) = luid {
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1()? };
        let mut adapter = None;
        let mut i = 0;
        loop {
            let current_adapter = match unsafe { factory.EnumAdapters1(i) } {
                Ok(a) => a,
                Err(_) => break,
            };
            let desc = unsafe { current_adapter.GetDesc1()? };
            if desc.AdapterLuid.LowPart == luid.LowPart
                && desc.AdapterLuid.HighPart == luid.HighPart
            {
                adapter = Some(current_adapter);
                break;
            }
            i += 1;
        }
        adapter.ok_or(WcCudaError::AdapterNotFound)?
    } else {
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1()? };
        unsafe { factory.EnumAdapters1(0)? }
    };

    let mut d3d_device = None;
    let mut d3d_device_context = None;
    let feature_levels = [D3D_FEATURE_LEVEL_11_1];

    unsafe {
        D3D11CreateDevice(
            &adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&feature_levels),
            D3D11_SDK_VERSION,
            Some(&mut d3d_device),
            None,
            Some(&mut d3d_device_context),
        )?;
    }

    Ok((d3d_device.unwrap(), d3d_device_context.unwrap()))
}

fn open_cross_capture(
    target: LUID,
    monitor_index: usize,
    shared: &Arc<cross::Shared>,
) -> Option<(ID3D11Device, ID3D11DeviceContext, cross::CrossTransfer)> {
    let monitor = Monitor::from_index(monitor_index).ok()?;
    let (owner, width, height) = cross::monitor_adapter(monitor.as_raw_hmonitor())?;
    if owner == target {
        return None;
    }
    let opened = create_d3d_device_with_luid(Some(owner)).and_then(|(device, context)| {
        let transfer = cross::CrossTransfer::open(&device, target, width, height, shared.clone())?;
        Ok((device, context, transfer))
    });
    match opened {
        Ok(opened) => Some(opened),
        Err(error) => {
            eprintln!("[wc_rocm] cross-adapter capture unavailable, capturing on the ROCm card: {error}");
            shared.reset();
            None
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct WcGpuFrame {
    /// Absent when the frame arrives through the cross-adapter buffers.
    pub texture: Option<ID3D11Texture2D>,
    #[pyo3(get)]
    pub cross_slot: i32,
    #[pyo3(get)]
    pub cross_value: u64,
    #[pyo3(get)]
    pub cross_generation: u64,
    #[pyo3(get)]
    pub width: u32,
    #[pyo3(get)]
    pub height: u32,
    #[pyo3(get)]
    pub original_width: u32,
    #[pyo3(get)]
    pub original_height: u32,
    #[pyo3(get)]
    pub buf_idx: usize,
    /// Monotonic D3D11 fence value signaled after the GPU copy completes.
    /// 0 when GPU-fence mode is disabled (legacy CPU-wait path).
    #[pyo3(get)]
    pub fence_value: u64,
    /// Shared NT handle for the D3D11 fence (constant for the session).
    /// 0 when GPU-fence mode is disabled.
    #[pyo3(get)]
    pub fence_handle: usize,
    #[pyo3(get)]
    pub configuration_iteration: u64,
}

#[pymethods]
impl WcGpuFrame {
    #[getter]
    fn texture_ptr(&self) -> usize {
        self.texture.as_ref().map_or(0, |texture| texture.as_raw() as usize)
    }

    /// Win32 shared handle (HANDLE) obtained via IDXGIResource::GetSharedHandle.
    /// Returns 0 if the texture does not have the SHARED misc flag.
    #[getter]
    fn shared_handle(&self) -> usize {
        use windows::Win32::Graphics::Dxgi::IDXGIResource;
        use windows::core::Interface;
        let Some(texture) = self.texture.as_ref() else {
            return 0;
        };
        unsafe {
            let dxgi_res: IDXGIResource = match texture.cast() {
                Ok(r) => r,
                Err(_) => return 0,
            };
            match dxgi_res.GetSharedHandle() {
                Ok(h) => h.0 as usize,
                Err(_) => 0,
            }
        }
    }
}

struct FrameSlot {
    data: Mutex<(Option<WcGpuFrame>, u64)>,
    condvar: Condvar,
}

struct InnerHandler {
    shared_slot: Arc<FrameSlot>,
    event_query: ID3D11Query,
    shared_textures: [Option<ID3D11Texture2D>; 2],
    write_idx: usize,
    current_aligned_width: u32,
    current_aligned_height: u32,
    thread_id: u32,
    // GPU-to-GPU sync: signal a shared D3D11 fence after the copy so the HIP
    // stream can wait on it without any CPU busy-wait.
    use_gpu_fence: bool,
    fence: Option<ID3D11Fence>,
    fence_shared_handle: usize,
    fence_value: u64,
    track_configuration_iteration: bool,
    cross: Option<cross::CrossTransfer>,
}

impl GraphicsCaptureApiHandler for InnerHandler {
    type Flags = (Arc<FrameSlot>, u32, bool, bool, Option<cross::CrossTransfer>);
    type Error = WcCudaError;

    fn new(ctx: Context<Self::Flags>) -> Result<Self, Self::Error> {
        let query_desc = D3D11_QUERY_DESC {
            Query: D3D11_QUERY_EVENT,
            MiscFlags: 0,
        };
        let mut query: Option<ID3D11Query> = None;
        unsafe { ctx.device.CreateQuery(&query_desc, Some(&mut query))? };

        let use_gpu_fence = ctx.flags.2;
        let (fence, fence_shared_handle) = if use_gpu_fence {
            // ID3D11Device5 + ID3D11Fence require Windows 10. Create a shared
            // fence and export an NT handle Python can import into HIP.
            let device5: ID3D11Device5 = ctx.device.cast()?;
            let mut fence_opt: Option<ID3D11Fence> = None;
            unsafe { device5.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence_opt)? };
            let fence = fence_opt.unwrap();
            // GENERIC_ALL (0x10000000) access for the shared handle.
            let handle = unsafe { fence.CreateSharedHandle(None, 0x10000000, PCWSTR::null())? };
            (Some(fence), handle.0 as usize)
        } else {
            (None, 0usize)
        };

        Ok(Self {
            shared_slot: ctx.flags.0,
            thread_id: ctx.flags.1,
            event_query: query.unwrap(),
            shared_textures: [None, None],
            write_idx: 0,
            current_aligned_width: 0,
            current_aligned_height: 0,
            use_gpu_fence,
            fence,
            fence_shared_handle,
            fence_value: 0,
            track_configuration_iteration: ctx.flags.3,
            cross: ctx.flags.4,
        })
    }

    fn on_frame_arrived(
        &mut self,
        frame: &mut Frame,
        _capture_control: InternalCaptureControl,
    ) -> Result<(), Self::Error> {
        let device = frame.device();
        let context = frame.device_context();
        let width = frame.width();
        let height = frame.height();
        let format = frame.desc().Format;
        let configuration_iteration = if self.track_configuration_iteration {
            frame
                .configuration_iteration()
                .map_err(|error| WcCudaError::Capture(error.to_string()))?
        } else {
            0
        };

        if let Some(cross) = self.cross.as_mut() {
            let submitted = cross
                .submit(&device, &context, frame.as_raw_texture(), width, height)
                .map_err(WcCudaError::Windows)?;
            if let Some((slot, value, generation)) = submitted {
                let gpu_frame = WcGpuFrame {
                    texture: None,
                    cross_slot: slot as i32,
                    cross_value: value,
                    cross_generation: generation,
                    width,
                    height,
                    original_width: width,
                    original_height: height,
                    buf_idx: 0,
                    fence_value: 0,
                    fence_handle: 0,
                    configuration_iteration,
                };
                let mut data = self.shared_slot.data.lock();
                data.0 = Some(gpu_frame);
                data.1 += 1;
                self.shared_slot.condvar.notify_one();
            }
            return Ok(());
        }

        let aligned_width = (width + 63) & !63;
        let aligned_height = (height + 31) & !31;

        let recreate = self.shared_textures[0].is_none()
            || self.current_aligned_width != aligned_width
            || self.current_aligned_height != aligned_height;

        if recreate {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: aligned_width,
                Height: aligned_height,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: D3D11_RESOURCE_MISC_SHARED.0 as u32,
            };
            for slot in &mut self.shared_textures {
                let mut tex = None;
                unsafe { device.CreateTexture2D(&desc, None, Some(&mut tex))? };
                *slot = Some(tex.unwrap());
            }
            self.current_aligned_width = aligned_width;
            self.current_aligned_height = aligned_height;
            self.write_idx = 0;
        }

        if let Some(ref tex) = self.shared_textures[self.write_idx] {
            let tex = tex.clone();
            unsafe {
                context.CopySubresourceRegion(&tex, 0, 0, 0, 0, frame.as_raw_texture(), 0, None);
            }

            let (fence_value, fence_handle) = if self.use_gpu_fence {
                // GPU-to-GPU path: enqueue a fence signal after the copy and
                // submit. No CPU wait — Python's HIP stream waits on this fence
                // value before its DMA, so ordering is enforced entirely on the
                // GPU. This frees a CPU core and returns to WGC immediately.
                self.fence_value += 1;
                let value = self.fence_value;
                let ctx4: ID3D11DeviceContext4 = context.cast()?;
                let fence = self.fence.as_ref().unwrap();
                unsafe {
                    ctx4.Signal(fence, value)?;
                    context.Flush();
                }
                (value, self.fence_shared_handle)
            } else {
                // Legacy path: flush then CPU busy-wait on an event query until
                // the copy is done before signaling Python.
                unsafe {
                    context.Flush();
                }

                // Race 1 fix: wait for GPU to finish the copy before signaling Python.
                // Flush() only submits — without this fence Python's HIP DMA can read
                // a partially-written texture.
                let async_query: ID3D11Asynchronous = self.event_query.cast()?;
                unsafe {
                    context.End(&async_query);
                }
                // GetData's safe wrapper returns Result<()> and folds S_FALSE into Ok(()),
                // so we detect completion via the output value: for D3D11_QUERY_EVENT,
                // the GPU writes 0 (not done) or 1 (done) into the BOOL output.
                let mut done: u32 = 0;
                let mut spins: u32 = 0;
                loop {
                    let _ = unsafe {
                        context.GetData(
                            &async_query,
                            Some((&mut done as *mut u32).cast()),
                            4,
                            1, // D3D11_ASYNC_GETDATA_DONOTFLUSH — already flushed above
                        )
                    };
                    if done != 0 {
                        break;
                    }
                    spins += 1;
                    if spins < 64 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                (0u64, 0usize)
            };

            let buf_idx = self.write_idx;
            let gpu_frame = WcGpuFrame {
                texture: Some(tex),
                cross_slot: -1,
                cross_value: 0,
                cross_generation: 0,
                width: aligned_width,
                height: aligned_height,
                original_width: width,
                original_height: height,
                buf_idx,
                fence_value,
                fence_handle,
                configuration_iteration,
            };

            let mut data = self.shared_slot.data.lock();
            data.0 = Some(gpu_frame);
            data.1 += 1;
            self.shared_slot.condvar.notify_one();

            // Race 2 fix: advance write_idx AFTER signaling so the next frame
            // writes into the other texture while Python reads this one.
            self.write_idx = 1 - self.write_idx;
        }
        Ok(())
    }

    fn on_closed(&mut self) -> Result<(), Self::Error> {
        unsafe {
            let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
        }
        Ok(())
    }
}

#[pyclass]
pub struct WcCapture {
    luid: Option<(u32, i32)>,
    monitor_index: Option<usize>,
    window_hwnd: Option<isize>,
    window_title: Option<String>,
    use_gpu_fence: bool,
    cursor_capture: bool,
    minimum_update_interval_ms: Option<u64>,
    initial_excluded_window_handles: Option<Vec<u64>>,
    shared_slot: Arc<FrameSlot>,
    thread_handle: Mutex<Option<thread::JoinHandle<()>>>,
    thread_id: Arc<Mutex<Option<u32>>>,
    should_stop: Arc<AtomicBool>,
    last_error: Arc<Mutex<Option<String>>>,
    window_exclusion_control: wgc_exclusion_control::Control,
    required_configuration_iteration: Arc<AtomicU64>,
    cross_shared: Arc<cross::Shared>,
}

#[pymethods]
impl WcCapture {
    #[new]
    #[pyo3(signature = (luid=None, monitor_index=None, window_hwnd=None, window_title=None, use_gpu_fence=true, cursor_capture=true, excluded_window_handles=None, minimum_update_interval_ms=None))]
    fn new(
        luid: Option<(u32, i32)>,
        monitor_index: Option<usize>,
        window_hwnd: Option<isize>,
        window_title: Option<String>,
        use_gpu_fence: bool,
        cursor_capture: bool,
        excluded_window_handles: Option<Vec<u64>>,
        minimum_update_interval_ms: Option<u64>,
    ) -> Self {
        Self {
            luid,
            monitor_index,
            window_hwnd,
            window_title,
            use_gpu_fence,
            cursor_capture,
            minimum_update_interval_ms,
            initial_excluded_window_handles: excluded_window_handles,
            shared_slot: Arc::new(FrameSlot {
                data: Mutex::new((None, 0)),
                condvar: Condvar::new(),
            }),
            thread_handle: Mutex::new(None),
            thread_id: Arc::new(Mutex::new(Option::None)),
            should_stop: Arc::new(AtomicBool::new(false)),
            last_error: Arc::new(Mutex::new(None)),
            window_exclusion_control: wgc_exclusion_control::new_control(),
            required_configuration_iteration: Arc::new(AtomicU64::new(0)),
            cross_shared: cross::Shared::new(),
        }
    }

    fn start(&self) -> PyResult<()> {
        let mut handle_lock = self.thread_handle.lock();
        if handle_lock.is_some() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Capture already running",
            ));
        }

        let luid = self.luid.map(|(low, high)| LUID {
            LowPart: low,
            HighPart: high,
        });
        let monitor_index = self.monitor_index;
        let window_hwnd = self.window_hwnd;
        let window_title = self.window_title.clone();
        let use_gpu_fence = self.use_gpu_fence;
        let excluded_window_handles = self.initial_excluded_window_handles.clone();
                let cursor_capture = self.cursor_capture;
        let minimum_update_interval_ms = self.minimum_update_interval_ms;
        let window_exclusion_control = self.window_exclusion_control.clone();
        let thread_id_ptr = self.thread_id.clone();
        let should_stop = self.should_stop.clone();
        let last_error = self.last_error.clone();
        let shared_slot = self.shared_slot.clone();
        let required_configuration_iteration = self.required_configuration_iteration.clone();

        let cross_shared = self.cross_shared.clone();
        cross_shared.reset();

        should_stop.store(false, Ordering::SeqCst);
        required_configuration_iteration.store(0, Ordering::Release);
        *last_error.lock() = None;

        let handle = thread::spawn(move || {
            let res: Result<(), WcCudaError> = (|| {
                if should_stop.load(Ordering::SeqCst) {
                    return Ok(());
                }

                // A window given with a monitor index is that monitor's Magnifier
                // host. Only the card that drives the monitor can read it, so
                // capture there and copy across when that is not the ROCm card.
                let cross_capture = match (luid, window_hwnd, monitor_index) {
                    (Some(target), Some(_), Some(index)) if window_title.is_none() => {
                        open_cross_capture(target, index, &cross_shared)
                    }
                    _ => None,
                };
                let (d3d_device, d3d_device_context, cross) = match cross_capture {
                    Some((device, context, cross)) => (device, context, Some(cross)),
                    None => {
                        let (device, context) = create_d3d_device_with_luid(luid)?;
                        (device, context, None)
                    }
                };

                let item_type: GraphicsCaptureItemType = if let Some(title) = window_title {
                    Window::from_contains_name(&title)
                        .map_err(|_| WcCudaError::Capture(format!("Window not found: {}", title)))?
                        .try_into()
                        .map_err(|_| WcCudaError::ItemConvertFailed)?
                } else if let Some(hwnd) = window_hwnd {
                    Window::from_raw_hwnd(hwnd as *mut std::ffi::c_void)
                        .try_into()
                        .map_err(|_| WcCudaError::ItemConvertFailed)?
                } else {
                    let idx = monitor_index.unwrap_or(1);
                    Monitor::from_index(idx)
                        .map_err(|_| WcCudaError::ItemConvertFailed)?
                        .try_into()
                        .map_err(|_| WcCudaError::ItemConvertFailed)?
                };

                let options = DispatcherQueueOptions {
                    dwSize: std::mem::size_of::<DispatcherQueueOptions>() as u32,
                    threadType: DQTYPE_THREAD_CURRENT,
                    apartmentType: DQTAT_COM_NONE,
                };
                let _controller = unsafe { CreateDispatcherQueueController(options)? };
                let tid = unsafe { GetCurrentThreadId() };
                *thread_id_ptr.lock() = Some(tid);

                if should_stop.load(Ordering::SeqCst) {
                    return Ok(());
                }

                let ctx = Context {
                    flags: (
                        shared_slot,
                        tid,
                        use_gpu_fence && cross.is_none(),
                        excluded_window_handles.is_some(),
                        cross,
                    ),
                    device: d3d_device.clone(),
                    device_context: d3d_device_context.clone(),
                };
                let handler = InnerHandler::new(ctx)?;

                let minimum_update_interval_settings =
                    match minimum_update_interval_ms.filter(|ms| *ms > 0) {
                        Some(ms)
                            if GraphicsCaptureApi::is_minimum_update_interval_supported().unwrap_or(false) =>
                        {
                            MinimumUpdateIntervalSettings::Custom(Duration::from_millis(ms))
                        }
                        _ => MinimumUpdateIntervalSettings::Default,
                    };
                // D2S sets this for same-monitor Local Viewer, where Windows' yellow
                // capture outline would surround the stereo output itself.
                let border_settings = if std::env::var_os("D2S_WGC_HIDE_BORDER")
                    .is_some_and(|value| value == "1")
                    && GraphicsCaptureApi::is_border_settings_supported().unwrap_or(false)
                {
                    DrawBorderSettings::WithoutBorder
                } else {
                    DrawBorderSettings::Default
                };
                let callback_arc = Arc::new(Mutex::new(handler));

                let result = Arc::new(Mutex::new(None));
                let mut capture = GraphicsCaptureApi::new(
                    d3d_device,
                    d3d_device_context,
                    item_type,
                    callback_arc,
                    if cursor_capture {
                        CursorCaptureSettings::WithCursor
                    } else {
                        CursorCaptureSettings::WithoutCursor
                    },
                    border_settings,
                    SecondaryWindowSettings::Default,
                    minimum_update_interval_settings,
                    DirtyRegionSettings::Default,
                    ColorFormat::Bgra8,
                    tid,
                    result,
                )
                .map_err(|e| WcCudaError::Capture(e.to_string()))?;

                if let Some(hwnds) = excluded_window_handles.as_deref() {
                    let configuration_iteration =
                        capture.set_window_exclusion_list(hwnds).map_err(|error| {
                            WcCudaError::Capture(format!(
                                "WGC window exclusion is unavailable: {error}"
                            ))
                        })?;
                    if configuration_iteration == 0 {
                        return Err(WcCudaError::Capture(
                            "WGC window exclusion returned configuration iteration 0".to_owned(),
                        ));
                    }
                    required_configuration_iteration
                        .store(configuration_iteration, Ordering::Release);
                }

                capture
                    .start_capture()
                    .map_err(|e| WcCudaError::Capture(e.to_string()))?;

                let mut message = MSG::default();
                unsafe {
                    while GetMessageW(&mut message, None, 0, 0).as_bool() {
                        if message.message == wgc_exclusion_control::SET_WINDOW_EXCLUSIONS_MESSAGE {
                            wgc_exclusion_control::process_pending(
                                &capture,
                                &window_exclusion_control,
                            );
                            continue;
                        }
                        let _ = TranslateMessage(&message);
                        DispatchMessageW(&message);
                    }
                }
                wgc_exclusion_control::fail_pending(
                    &window_exclusion_control,
                    "WGC capture session stopped",
                );
                Ok(())
            })();

            if let Err(e) = res {
                *last_error.lock() = Some(e.to_string());
            }
            wgc_exclusion_control::fail_pending(
                &window_exclusion_control,
                "WGC capture session stopped",
            );
            *thread_id_ptr.lock() = None;
        });
        *handle_lock = Some(handle);
        Ok(())
    }

    fn stop(&self) {
        self.should_stop.store(true, Ordering::SeqCst);
        if let Some(tid) = *self.thread_id.lock() {
            unsafe {
                let _ = PostThreadMessageW(tid, WM_QUIT, WPARAM(0), LPARAM(0));
            }
        }

        let handle = self.thread_handle.lock().take();
        if let Some(h) = handle {
            if h.thread().id() != thread::current().id() {
                let _ = h.join();
            }
        }
        let mut data = self.shared_slot.data.lock();
        data.0 = None;
        self.cross_shared.reset();
    }

    /// Handles of the cross-adapter buffers, or `None` for same-adapter capture.
    /// (generation, fence, heaps, heap size, row pitch, width, height); the
    /// caller owns and closes the handles.
    fn cross_handles(&self) -> PyResult<Option<(u64, usize, Vec<usize>, u64, u32, u32, u32)>> {
        self.cross_shared
            .published
            .lock()
            .as_ref()
            .map(|published| published.duplicate())
            .transpose()
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    fn is_alive(&self) -> bool {
        let tid = self.thread_id.lock();
        let handle = self.thread_handle.lock();
        handle.is_some() && tid.is_some()
    }

    fn get_last_error(&self) -> Option<String> {
        self.last_error.lock().clone()
    }

    #[getter]
    fn required_configuration_iteration(&self) -> u64 {
        self.required_configuration_iteration.load(Ordering::Acquire)
    }

    fn set_excluded_windows(&self, py: Python<'_>, hwnds: Vec<u64>) -> PyResult<u64> {
        let thread_id = (*self.thread_id.lock()).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Capture session is not running")
        })?;
        let iteration = wgc_exclusion_control::set_window_exclusions(
            &self.window_exclusion_control,
            thread_id,
            py,
            hwnds,
        )?;
        self.required_configuration_iteration
            .store(iteration, Ordering::Release);
        Ok(iteration)
    }

    #[pyo3(signature = (last_id, timeout=None))]
    fn get_frame(
        &self,
        py: Python,
        last_id: u64,
        timeout: Option<f32>,
    ) -> Option<(WcGpuFrame, u64)> {
        let slot = self.shared_slot.clone();
        let required_configuration_iteration = self.required_configuration_iteration.clone();
        let cross_shared = self.cross_shared.clone();
        py.allow_threads(move || {
            let mut data = slot.data.lock();
            let deadline = timeout.map(|seconds| Instant::now() + Duration::from_secs_f32(seconds));
            loop {
                let required_iteration =
                    required_configuration_iteration.load(Ordering::Acquire);
                if data.1 > last_id {
                    if let Some(frame) = data.0.as_ref() {
                        if frame.configuration_iteration >= required_iteration {
                            cross_shared
                                .held_slot
                                .store(frame.cross_slot, Ordering::Release);
                            return Some((frame.clone(), data.1));
                        }
                    }
                }

                let Some(deadline) = deadline else {
                    return None;
                };
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return None;
                }
                let _ = slot.condvar.wait_for(&mut data, remaining);
            }
        })
    }
}

#[pymodule]
fn _wc_rocm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<WcCapture>()?;
    m.add_class::<WcGpuFrame>()?;
    Ok(())
}
