//! Scoped Vulkan conversion of linear NV15 pictures into scanout-ready HDR10.
//!
//! Native objects never escape this module. GPU operations and destruction are
//! serialized, imported descriptors are borrowed only while their owners live,
//! and output leases prevent reuse while an external display owns a picture.

#[path = "gpu_timing.rs"]
mod gpu_timing;
pub use gpu_timing::{GpuPassKind, GpuPassTiming, GpuTimingSnapshot, GpuTimingWindow};

use anyhow::{Context, Result, bail, ensure};
use libplacebo_sys as ffi;
use std::{
    collections::VecDeque,
    ffi::{CStr, CString, c_void},
    fmt,
    fs::File,
    num::NonZeroUsize,
    os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd},
    path::Path,
    ptr,
    sync::{Arc, Mutex, MutexGuard},
};

/// Opaque 10-bit BGR scanout format supported by RK3588 cluster planes.
pub const OUTPUT_FOURCC: u32 = gbm::Format::Xbgr2101010 as u32;
/// AFBC 16x16 with YTR and sparse bodies, without tiled headers.
pub const OUTPUT_MODIFIER: u64 = (0x08_u64 << 56) | 1 | (1 << 4) | (1 << 6);

/// Byte layout of one explicitly linear NV15 allocation.
#[derive(Clone, Copy, Debug)]
pub struct Nv15Layout {
    pub width: u32,
    pub height: u32,
    pub offsets: [u32; 2],
    pub pitches: [u32; 2],
}

impl Nv15Layout {
    fn validate(self, allocation: usize) -> Result<()> {
        ensure!(
            self.width > 0
                && self.width <= 4096
                && self.width.is_multiple_of(4)
                && self.height > 0
                && self.height <= 2304
                && self.height.is_multiple_of(2),
            "NV15 dimensions must be 4x2 aligned and at most 4096x2304"
        );
        ensure!(
            allocation > 0 && allocation <= u32::MAX as usize && allocation.is_multiple_of(4),
            "NV15 allocation does not fit the shader address space"
        );
        let row = u64::from(self.width) * 5 / 4;
        let mut ends = [0; 2];
        for (plane, end) in ends.iter_mut().enumerate() {
            ensure!(
                u64::from(self.pitches[plane]) >= row,
                "NV15 pitch is too short"
            );
            let rows = self.height >> plane;
            *end = u64::from(self.offsets[plane])
                + u64::from(rows - 1) * u64::from(self.pitches[plane])
                + row;
            ensure!(*end <= allocation as u64, "NV15 plane exceeds allocation");
        }
        ensure!(
            ends[0] <= u64::from(self.offsets[1]) || ends[1] <= u64::from(self.offsets[0]),
            "NV15 planes overlap"
        );
        Ok(())
    }
}

/// One Dolby Vision reshaping segment.
#[derive(Clone, Debug)]
pub enum Segment {
    Polynomial([f32; 3]),
    Mmr {
        order: u8,
        constant: f32,
        coefficients: [[f32; 7]; 3],
    },
}

/// One component's normalized pivots and reshaping segments.
#[derive(Clone, Debug)]
pub struct Curve {
    pub pivots: Vec<f32>,
    pub segments: Vec<Segment>,
}

/// Resolved, per-picture Profile 5 metadata. References must be resolved in
/// decode order by the caller before pictures are reordered for presentation.
#[derive(Clone, Debug)]
pub struct DolbyVisionMetadata {
    pub nonlinear_offset: [f32; 3],
    pub nonlinear: [[f32; 3]; 3],
    pub linear: [[f32; 3]; 3],
    pub curves: [Curve; 3],
    pub source_min_pq: u16,
    pub source_max_pq: u16,
    pub scene_max_pq: Option<u16>,
    pub scene_avg_pq: Option<u16>,
}

impl DolbyVisionMetadata {
    fn native(&self) -> Result<Box<ffi::pl_dovi_metadata>> {
        ensure!(
            self.source_min_pq < self.source_max_pq && self.source_max_pq <= 4095,
            "invalid Dolby Vision source PQ range"
        );
        ensure!(
            self.scene_max_pq
                .into_iter()
                .chain(self.scene_avg_pq)
                .all(|v| v <= 4095),
            "invalid Dolby Vision scene PQ values"
        );
        ensure!(
            self.nonlinear_offset
                .iter()
                .chain(self.nonlinear.iter().flatten())
                .chain(self.linear.iter().flatten())
                .all(|v| v.is_finite()),
            "non-finite Dolby Vision matrix"
        );
        let mut out = Box::<ffi::pl_dovi_metadata>::default();
        out.nonlinear_offset = self.nonlinear_offset;
        out.nonlinear.m = self.nonlinear;
        out.linear.m = self.linear;
        for (dst, curve) in out.comp.iter_mut().zip(&self.curves) {
            ensure!(
                (2..=9).contains(&curve.pivots.len())
                    && curve.segments.len() + 1 == curve.pivots.len(),
                "invalid RPU pivot count"
            );
            ensure!(
                curve
                    .pivots
                    .iter()
                    .all(|p| p.is_finite() && (0.0..=1.0).contains(p))
                    && curve.pivots.windows(2).all(|p| p[0] < p[1]),
                "invalid RPU pivots"
            );
            dst.num_pivots = curve.pivots.len() as u8;
            dst.pivots[..curve.pivots.len()].copy_from_slice(&curve.pivots);
            for (i, segment) in curve.segments.iter().enumerate() {
                match segment {
                    Segment::Polynomial(coeffs) => {
                        ensure!(coeffs.iter().all(|v| v.is_finite()), "invalid polynomial");
                        dst.poly_coeffs[i] = *coeffs;
                    }
                    Segment::Mmr {
                        order,
                        constant,
                        coefficients,
                    } => {
                        ensure!(
                            (1..=3).contains(order)
                                && constant.is_finite()
                                && coefficients.iter().flatten().all(|v| v.is_finite()),
                            "invalid MMR"
                        );
                        dst.method[i] = 1;
                        dst.mmr_order[i] = *order;
                        dst.mmr_constant[i] = *constant;
                        dst.mmr_coeffs[i] = *coefficients;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Exact output layout for explicit AFBC XBGR2101010 KMS import.
#[derive(Clone, Copy, Debug)]
pub struct OutputLayout {
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub fourcc: u32,
    pub modifier: u64,
    pub allocation_bytes: u64,
}

const NATIVE_LOG_MESSAGES: usize = 16;
const NATIVE_LOG_CHARS: usize = 512;

#[derive(Default)]
struct NativeDiagnostics(Mutex<VecDeque<String>>);

impl NativeDiagnostics {
    fn record(&self, level: ffi::pl_log_level, message: &str) {
        let mut messages = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if messages.len() == NATIVE_LOG_MESSAGES {
            messages.pop_front();
        }
        let bounded: String = message.chars().take(NATIVE_LOG_CHARS).collect();
        messages.push_back(format!("[{level}] {bounded}"));
    }

    fn clear(&self) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    fn summary(&self) -> String {
        let messages = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if messages.is_empty() {
            return "libplacebo supplied no native diagnostic".to_owned();
        }
        messages
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("; ")
    }
}

unsafe extern "C" fn capture_native_log(
    private: *mut c_void,
    level: ffi::pl_log_level,
    message: *const std::ffi::c_char,
) {
    // Never unwind across the C ABI, including if a future record operation
    // panics. This lock is independent of the Device lock held by the caller.
    let _ = std::panic::catch_unwind(|| {
        if private.is_null() || message.is_null() {
            return;
        }
        // SAFETY: Device retains the boxed callback state until after log
        // destruction. libplacebo supplies a valid NUL-terminated message.
        let diagnostics = unsafe { &*private.cast::<NativeDiagnostics>() };
        let message = unsafe { CStr::from_ptr(message) };
        diagnostics.record(level, &message.to_string_lossy());
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InputIdentity {
    device: u64,
    inode: u64,
}

impl InputIdentity {
    fn of(fd: BorrowedFd<'_>) -> Result<Self> {
        let stat = nix::sys::stat::fstat(fd).context("identify NV15 DMA-BUF")?;
        Ok(Self {
            device: stat.st_dev,
            inode: stat.st_ino,
        })
    }
}

// The retained descriptor keeps the identity alive even if the decoder closes
// its original fd. It does not retain a decoded-picture lease or prevent reuse.
struct ImportedInput {
    buffer: ffi::pl_buf,
    allocation: usize,
    _fd: OwnedFd,
}

struct ImportCache<T> {
    capacity: NonZeroUsize,
    entries: VecDeque<(InputIdentity, T)>,
}

impl<T> ImportCache<T> {
    fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            entries: VecDeque::new(),
        }
    }

    fn get(&mut self, identity: InputIdentity) -> Option<&T> {
        let index = self.entries.iter().position(|(key, _)| *key == identity)?;
        let entry = self.entries.remove(index)?;
        self.entries.push_back(entry);
        self.entries.back().map(|(_, entry)| entry)
    }

    fn insert(&mut self, identity: InputIdentity, entry: T) -> Option<T> {
        let retired = if self.entries.len() == self.capacity.get() {
            self.entries.pop_front().map(|(_, entry)| entry)
        } else {
            None
        };
        self.entries.push_back((identity, entry));
        retired
    }
}

struct Device {
    log: ffi::pl_log,
    diagnostics: Box<NativeDiagnostics>,
    // Box addresses stay stable through moves and all native destruction.
    gpu_timings: Box<gpu_timing::TimingCapture>,
    vulkan: ffi::pl_vulkan,
    gpu: ffi::pl_gpu,
    renderer: ffi::pl_renderer,
    dispatch: ffi::pl_dispatch,
    planes: [ffi::pl_tex; 2],
    imports: ImportCache<ImportedInput>,
    in_flight: bool,
    clear_imports_pending: bool,
    gbm: Option<gbm::Device<File>>,
    // libplacebo compares this pointer when deciding whether metadata changed.
    // Allocate its replacement before dropping this box, never mutate in place.
    metadata: Option<Box<ffi::pl_dovi_metadata>>,
}

// SAFETY: all access, including destruction, is serialized by the shared mutex.
// The Vulkan GPU is checked for thread-safe operation before publication.
// No native pointer is exposed to clients.
unsafe impl Send for Device {}

impl Device {
    fn lock(core: &Mutex<Self>) -> MutexGuard<'_, Self> {
        // Retaining native resources after a Rust panic is preferable to leaking
        // them; native logging uses its own lock, and no partial public
        // mutation can run concurrently with this lock.
        core.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    fn clear_imports(&mut self) {
        if self.in_flight {
            self.clear_imports_pending = true;
            return;
        }
        self.clear_imports_pending = false;
        // SAFETY: callers finish GPU work before clearing retained imports.
        unsafe {
            for (_, mut input) in self.imports.entries.drain(..) {
                ffi::pl_buf_destroy(self.gpu, &mut input.buffer);
            }
        }
    }

    fn import_input(
        &mut self,
        input: BorrowedFd<'_>,
        layout: Nv15Layout,
    ) -> Result<(ffi::pl_buf, usize)> {
        let identity = InputIdentity::of(input)?;
        if let Some(entry) = self.imports.get(identity) {
            layout.validate(entry.allocation)?;
            return Ok((entry.buffer, entry.allocation));
        }
        let allocation = usize::try_from(
            nix::unistd::lseek(input, 0, nix::unistd::Whence::SeekEnd)
                .context("query NV15 allocation length")?,
        )
        .context("invalid NV15 allocation length")?;
        layout.validate(allocation)?;
        let fd = input.try_clone_to_owned().context("retain NV15 DMA-BUF")?;
        // SAFETY: context is locked, parameters and descriptor live through
        // creation, and every cached import is destroyed before the device.
        unsafe {
            ensure!(
                allocation <= (*self.gpu).limits.max_ssbo_size,
                "NV15 exceeds GPU storage limit"
            );
            let buffer = ffi::pl_buf_create(
                self.gpu,
                &ffi::pl_buf_params {
                    size: allocation,
                    storable: true,
                    import_handle: ffi::PL_HANDLE_DMA_BUF,
                    shared_mem: ffi::pl_shared_mem {
                        handle: ffi::pl_handle { fd: fd.as_raw_fd() },
                        size: allocation,
                        drm_format_mod: 0,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            ensure!(!buffer.is_null(), "import decoder NV15 storage buffer");
            if let Some(mut retired) = self.imports.insert(
                identity,
                ImportedInput {
                    buffer,
                    allocation,
                    _fd: fd,
                },
            ) {
                ffi::pl_buf_destroy(self.gpu, &mut retired.buffer);
            }
            Ok((buffer, allocation))
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: this is the final core owner, after all output targets died.
        unsafe {
            if !self.gpu.is_null() {
                ffi::pl_gpu_finish(self.gpu);
            }
            if !self.gpu.is_null() {
                self.clear_imports();
                for plane in &mut self.planes {
                    ffi::pl_tex_destroy(self.gpu, plane);
                }
            }
            ffi::pl_dispatch_destroy(&mut self.dispatch);
            ffi::pl_renderer_destroy(&mut self.renderer);
            ffi::pl_vulkan_destroy(&mut self.vulkan);
            ffi::pl_log_destroy(&mut self.log);
        }
    }
}

struct TargetState {
    texture: ffi::pl_tex,
    semaphore: ffi::VkSemaphore,
    value: u64,
    held: bool,
    bo: Option<gbm::BufferObject<()>>,
}
// SAFETY: target state is accessed with the core lock held, then its own lock.
unsafe impl Send for TargetState {}

struct Target {
    core: Arc<Mutex<Device>>,
    state: Mutex<TargetState>,
    fd: OwnedFd,
    layout: OutputLayout,
}

impl Drop for Target {
    fn drop(&mut self) {
        let device = Device::lock(&self.core);
        let state = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
        // SAFETY: final target lease means no KMS consumer still owns it. The
        // context is retained and locked until all native resources are freed.
        unsafe {
            if state.held {
                ffi::pl_vulkan_release_ex(
                    device.gpu,
                    &ffi::pl_vulkan_release_params {
                        tex: state.texture,
                        layout: ffi::VK_IMAGE_LAYOUT_GENERAL,
                        qf: ffi::VK_QUEUE_FAMILY_EXTERNAL as u32,
                        ..Default::default()
                    },
                );
            }
            ffi::pl_gpu_finish(device.gpu);
            ffi::pl_tex_destroy(device.gpu, &mut state.texture);
            ffi::pl_vulkan_sem_destroy(device.gpu, &mut state.semaphore);
        }
        // GBM's safe wrapper is not Send. Its destruction, just like allocation,
        // must finish before releasing the core lock used by this boundary.
        drop(state.bo.take());
    }
}

/// Lease on a finished RGB10 frame. Keep this alive through its replacing page
/// flip; dropping the lease makes its allocation eligible for the next render.
#[derive(Clone)]
pub struct RenderedFrame(Arc<Target>);

impl fmt::Debug for RenderedFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RenderedFrame")
            .field("layout", &self.0.layout)
            .finish()
    }
}
impl AsFd for RenderedFrame {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.fd.as_fd()
    }
}
impl RenderedFrame {
    pub fn layout(&self) -> OutputLayout {
        self.0.layout
    }
}

/// An in-flight conversion that owns its decoder input until GPU completion.
/// It exposes no scanout descriptor until `wait` confirms external ownership.
/// Dropping it drains the work before releasing the input, including on errors.
#[must_use = "wait for conversion before submitting its output to KMS"]
pub struct PendingFrame<I> {
    target: Arc<Target>,
    buffer: ffi::pl_buf,
    input: Option<I>,
    completed: bool,
}

impl<I> PendingFrame<I> {
    fn complete(&mut self) -> Result<()> {
        if self.completed {
            return Ok(());
        }
        let mut device = Device::lock(&self.target.core);
        let state = self.target.state.lock().unwrap_or_else(|p| p.into_inner());
        // SAFETY: this guard retains the input, target, semaphore and context.
        // Only one conversion may be submitted, so its input import cannot be
        // evicted. Explicit flush at submission makes semaphore waits progress.
        let status = unsafe {
            let wait = ffi::VkSemaphoreWaitInfo {
                sType: ffi::VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                semaphoreCount: 1,
                pSemaphores: &state.semaphore,
                pValues: &state.value,
                ..Default::default()
            };
            let status = ffi::vkWaitSemaphores((*device.vulkan).device, &wait, u64::MAX);
            if status == ffi::VK_SUCCESS {
                // Buffer export can be on a different queue from RGB output.
                // Both must finish before the decoder may overwrite its input.
                while ffi::pl_buf_poll(device.gpu, self.buffer, u64::MAX) {}
            } else {
                // On device failure, retain the old conservative cleanup path.
                ffi::pl_gpu_finish(device.gpu);
            }
            status
        };
        self.completed = true;
        device.in_flight = false;
        if device.clear_imports_pending {
            device.clear_imports();
        }
        drop(state);
        drop(device);
        // Release decoder ownership only after both GPU completion conditions.
        drop(self.input.take());
        ensure!(
            status == ffi::VK_SUCCESS,
            "wait for converted image ownership: Vulkan status {status}"
        );
        Ok(())
    }

    /// Waits for this picture's output semaphore and input ownership transfer.
    /// Other CPU preparation can run between submission and this call.
    pub fn wait(mut self) -> Result<RenderedFrame> {
        self.complete()?;
        Ok(RenderedFrame(Arc::clone(&self.target)))
    }
}

impl<I> Drop for PendingFrame<I> {
    fn drop(&mut self) {
        let _ = self.complete();
    }
}

/// GPU converter with a fixed number of leased output allocations.
///
/// Submission permits CPU preparation to overlap GPU work. A pending frame
/// retains the input until completion; finished leases retain scanout outputs.
pub struct Converter {
    core: Arc<Mutex<Device>>,
    targets: Vec<Arc<Target>>,
    width: u32,
    height: u32,
}

impl Converter {
    /// Opens a hardware Vulkan device matching the GBM render node and creates
    /// the output pool. Failure leaves the caller's display untouched.
    pub fn new(
        render_node: &Path,
        width: u32,
        height: u32,
        pool_size: usize,
        capture_buffers: NonZeroUsize,
    ) -> Result<Self> {
        ensure!(
            (2..=16).contains(&pool_size),
            "output pool must contain 2..16 buffers"
        );
        ensure!(
            width > 0
                && width <= 4096
                && width.is_multiple_of(4)
                && height > 0
                && height <= 2304
                && height.is_multiple_of(2),
            "invalid converter dimensions"
        );
        Nv15Layout {
            width,
            height,
            offsets: [0, width * 5 / 4 * height],
            pitches: [width * 5 / 4; 2],
        }
        .validate((width as usize * height as usize * 15 / 8).next_multiple_of(4))?;
        let file = File::options()
            .read(true)
            .write(true)
            .open(render_node)
            .context("open Vulkan render node")?;
        let node = nix::sys::stat::fstat(&file).context("identify Vulkan render node")?;
        let mut device = Device {
            log: ptr::null(),
            diagnostics: Box::default(),
            gpu_timings: Box::default(),
            vulkan: ptr::null(),
            gpu: ptr::null(),
            renderer: ptr::null_mut(),
            dispatch: ptr::null_mut(),
            planes: [ptr::null(); 2],
            imports: ImportCache::new(capture_buffers),
            in_flight: false,
            clear_imports_pending: false,
            gbm: None,
            metadata: None,
        };
        // SAFETY: pointers reference local parameter values for synchronous
        // creation. The owned Device cleans up partial initialization on error.
        unsafe {
            device.log = ffi::pl_log_create(
                ffi::PL_API_VER as i32,
                &ffi::pl_log_params {
                    log_level: ffi::PL_LOG_WARN,
                    log_cb: Some(capture_native_log),
                    log_priv: (&mut *device.diagnostics as *mut NativeDiagnostics).cast(),
                },
            );
            ensure!(!device.log.is_null(), "create libplacebo log");
            device.vulkan = ffi::pl_vulkan_create(
                device.log,
                &ffi::pl_vulkan_params {
                    device_uuid: [0; 16],
                    ..ffi::pl_vulkan_default_params
                },
            );
            ensure!(!device.vulkan.is_null(), "create hardware Vulkan device");
            device.gpu = (*device.vulkan).gpu;
            ensure!(
                (*device.gpu).limits.thread_safe,
                "Vulkan GPU is not thread safe"
            );
            ensure!(
                (*device.gpu).import_caps.buf & u64::from(ffi::PL_HANDLE_DMA_BUF) != 0
                    && (*device.gpu).import_caps.tex & u64::from(ffi::PL_HANDLE_DMA_BUF) != 0,
                "Vulkan GPU cannot import DMA-BUF buffers and textures"
            );
            let mut drm = ffi::VkPhysicalDeviceDrmPropertiesEXT {
                sType: ffi::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
                ..Default::default()
            };
            let mut properties = ffi::VkPhysicalDeviceProperties2 {
                sType: ffi::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                pNext: ptr::from_mut(&mut drm).cast(),
                ..Default::default()
            };
            ffi::vkGetPhysicalDeviceProperties2((*device.vulkan).phys_device, &mut properties);
            ensure!(
                drm.hasRender != 0
                    && drm.renderMajor == nix::sys::stat::major(node.st_rdev) as i64
                    && drm.renderMinor == nix::sys::stat::minor(node.st_rdev) as i64,
                "selected Vulkan GPU does not match the GBM render node"
            );
            device.renderer = ffi::pl_renderer_create(device.log, device.gpu);
            device.dispatch = ffi::pl_dispatch_create(device.log, device.gpu);
            ensure!(
                !device.renderer.is_null() && !device.dispatch.is_null(),
                "create renderer"
            );
            for (i, plane) in device.planes.iter_mut().enumerate() {
                let shift = u32::from(i != 0);
                let format = ffi::pl_find_fmt(
                    device.gpu,
                    ffi::PL_FMT_UNORM,
                    (i + 1) as i32,
                    16,
                    16,
                    ffi::PL_FMT_CAP_SAMPLEABLE
                        | ffi::PL_FMT_CAP_STORABLE
                        | ffi::PL_FMT_CAP_RENDERABLE,
                );
                ensure!(
                    !format.is_null(),
                    "Vulkan GPU lacks R16/RG16 storage textures"
                );
                *plane = ffi::pl_tex_create(
                    device.gpu,
                    &ffi::pl_tex_params {
                        w: (width >> shift) as i32,
                        h: (height >> shift) as i32,
                        format,
                        sampleable: true,
                        storable: true,
                        renderable: true,
                        ..Default::default()
                    },
                );
                ensure!(!plane.is_null(), "allocate unpacked NV15 plane");
            }
        }
        device.gbm = Some(gbm::Device::new(file).context("create GBM output allocator")?);
        let core = Arc::new(Mutex::new(device));
        let mut converter = Self {
            core,
            targets: Vec::new(),
            width,
            height,
        };
        for _ in 0..pool_size {
            converter.targets.push(converter.allocate_target()?);
        }
        Ok(converter)
    }

    /// Releases retained decoder allocations before capture-pool teardown.
    /// If a conversion is pending, defers release until its completion.
    pub fn clear_input_imports(&mut self) {
        Device::lock(&self.core).clear_imports();
    }

    /// Copies already available, delayed GPU timing summaries. This performs
    /// no GPU operation or wait. Statistics reset when the converter is rebuilt.
    pub fn gpu_timing_snapshot(&self) -> GpuTimingSnapshot {
        Device::lock(&self.core).gpu_timings.snapshot()
    }

    fn allocate_target(&self) -> Result<Arc<Target>> {
        let device = Device::lock(&self.core);
        let bo = device
            .gbm
            .as_ref()
            .unwrap()
            .create_buffer_object_with_modifiers2::<()>(
                self.width,
                self.height,
                gbm::Format::Xbgr2101010,
                std::iter::once(gbm::Modifier::from(OUTPUT_MODIFIER)),
                gbm::BufferObjectFlags::SCANOUT | gbm::BufferObjectFlags::RENDERING,
            )
            .context("allocate XB30 AFBC 16x16 YTR sparse scanout output")?;
        ensure!(
            u64::from(bo.modifier()) == OUTPUT_MODIFIER,
            "GBM output did not preserve the requested AFBC modifier"
        );
        ensure!(
            bo.plane_count() == 1 && bo.offset(0) == 0,
            "AFBC output must have one memory plane at offset zero"
        );
        let fd = bo.fd().context("export RGB10 output")?;
        let allocation = nix::unistd::lseek(&fd, 0, nix::unistd::Whence::SeekEnd)
            .context("query RGB10 allocation length")?;
        ensure!(
            allocation >= i64::from(bo.stride()) * i64::from(self.height),
            "short RGB10 allocation"
        );
        let layout = OutputLayout {
            width: self.width,
            height: self.height,
            pitch: bo.stride(),
            fourcc: OUTPUT_FOURCC,
            modifier: OUTPUT_MODIFIER,
            allocation_bytes: allocation as u64,
        };
        let mut state = TargetState {
            texture: ptr::null(),
            semaphore: ptr::null_mut(),
            value: 0,
            held: false,
            bo: Some(bo),
        };
        // SAFETY: the GBM object and its exported fd are retained in Target.
        // Vulkan imports its own reference; all calls are serialized by core.
        unsafe {
            // Vulkan represents XB30 storage as A2B10G10R10. The unused X
            // bits occupy the alpha field; KMS ignores them. Keep the GBM
            // layout and scanout fourcc XB30, including its actual modifier.
            let format = ffi::pl_find_fourcc(device.gpu, gbm::Format::Abgr2101010 as u32);
            ensure!(
                !format.is_null()
                    && !(*format).opaque
                    && (*format).texel_size == 4
                    && (*format).caps & ffi::PL_FMT_CAP_RENDERABLE != 0,
                "RGB10 output format unavailable"
            );
            ensure!(
                ffi::pl_fmt_has_modifier(format, layout.modifier),
                "RGB10 Vulkan format does not advertise requested modifier {:#018x}; \
                 layout={layout:?}. On PanVK, enable PANVK_DEBUG=wsi_afbc before \
                 starting the receiver to expose AFBC DMA-BUF imports",
                layout.modifier,
            );
            device.diagnostics.clear();
            // Unsupported Vulkan image configurations are logged at DEBUG.
            // Capture only this synchronous import, then restore normal level.
            ffi::pl_log_level_update(device.log, ffi::PL_LOG_DEBUG);
            state.texture = ffi::pl_tex_create(
                device.gpu,
                &ffi::pl_tex_params {
                    w: self.width as i32,
                    h: self.height as i32,
                    format,
                    renderable: true,
                    import_handle: ffi::PL_HANDLE_DMA_BUF,
                    shared_mem: ffi::pl_shared_mem {
                        handle: ffi::pl_handle { fd: fd.as_raw_fd() },
                        size: allocation as usize,
                        stride_w: layout.pitch as usize,
                        drm_format_mod: layout.modifier,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            ffi::pl_log_level_update(device.log, ffi::PL_LOG_WARN);
            ensure!(
                !state.texture.is_null(),
                "import RGB10 GBM texture: layout={layout:?}; native: {}",
                device.diagnostics.summary(),
            );
            state.semaphore = ffi::pl_vulkan_sem_create(
                device.gpu,
                &ffi::pl_vulkan_sem_params {
                    type_: ffi::VK_SEMAPHORE_TYPE_TIMELINE,
                    ..Default::default()
                },
            );
            if state.semaphore.is_null() {
                ffi::pl_tex_destroy(device.gpu, &mut state.texture);
                bail!("create output timeline semaphore");
            }
        }
        Ok(Arc::new(Target {
            core: Arc::clone(&self.core),
            state: Mutex::new(state),
            fd,
            layout,
        }))
    }

    /// Converts one full-size picture. No output buffer is overwritten while
    /// any caller still retains a lease. GPU and KMS synchronization are separate:
    /// this waits for GPU completion, the caller must retire KMS leases on flips.
    pub fn render(
        &mut self,
        input: BorrowedFd<'_>,
        layout: Nv15Layout,
        metadata: &DolbyVisionMetadata,
    ) -> Result<RenderedFrame> {
        self.submit(input.try_clone_to_owned()?, layout, metadata)?
            .wait()
    }

    /// Submits one picture without waiting for GPU completion. The supplied
    /// input owner must prevent decoder reuse while it is retained by the
    /// pending frame. Only one conversion may be pending on this converter.
    pub fn submit<I: AsFd + 'static>(
        &mut self,
        input: I,
        layout: Nv15Layout,
        metadata: &DolbyVisionMetadata,
    ) -> Result<PendingFrame<I>> {
        ensure!(
            layout.width == self.width && layout.height == self.height,
            "NV15 extent changed"
        );
        let native = metadata.native()?;
        let target = self
            .targets
            .iter()
            .find(|slot| Arc::strong_count(slot) == 1)
            .context("all converted output buffers are still leased")?;
        let mut device = Device::lock(&self.core);
        ensure!(
            !device.in_flight,
            "a Profile 5 conversion is already pending"
        );
        let (buffer, allocation) = device.import_input(input.as_fd(), layout)?;
        let mut state = target.state.lock().unwrap_or_else(|p| p.into_inner());
        // SAFETY: input ownership lives through GPU completion, all native
        // pointers are retained and locked, and validated layouts bound
        // every shader load. Target uniqueness prevents external scanout races.
        unsafe {
            if state.held {
                ffi::pl_vulkan_release_ex(
                    device.gpu,
                    &ffi::pl_vulkan_release_params {
                        tex: state.texture,
                        layout: ffi::VK_IMAGE_LAYOUT_GENERAL,
                        qf: ffi::VK_QUEUE_FAMILY_EXTERNAL as u32,
                        ..Default::default()
                    },
                );
                state.held = false;
            }
            // Even an error after dispatch must complete reads before returning
            // the borrowed decoder buffer to its pool.
            let result = (|| -> Result<()> {
                for plane in 0..2 {
                    unpack(&device, buffer, allocation, layout, plane)?;
                }
                device.metadata = Some(native);
                let mut source = ffi::pl_frame {
                    num_planes: 2,
                    repr: ffi::pl_color_repr {
                        sys: ffi::PL_COLOR_SYSTEM_DOLBYVISION,
                        levels: ffi::PL_COLOR_LEVELS_FULL,
                        bits: ffi::pl_bit_encoding {
                            sample_depth: 16,
                            color_depth: 10,
                            bit_shift: 0,
                        },
                        dovi: &**device.metadata.as_ref().unwrap(),
                        ..Default::default()
                    },
                    color: ffi::pl_color_space_hdr10,
                    ..Default::default()
                };
                source.color.hdr.min_luma = ffi::pl_hdr_rescale(
                    ffi::PL_HDR_PQ,
                    ffi::PL_HDR_NITS,
                    metadata.source_min_pq as f32 / 4095.0,
                );
                source.color.hdr.max_luma = ffi::pl_hdr_rescale(
                    ffi::PL_HDR_PQ,
                    ffi::PL_HDR_NITS,
                    metadata.source_max_pq as f32 / 4095.0,
                );
                source.color.hdr.max_pq_y =
                    metadata.scene_max_pq.map_or(0.0, |v| f32::from(v) / 4095.0);
                source.color.hdr.avg_pq_y =
                    metadata.scene_avg_pq.map_or(0.0, |v| f32::from(v) / 4095.0);
                for (i, plane) in source.planes[..2].iter_mut().enumerate() {
                    plane.texture = device.planes[i];
                    plane.components = (i + 1) as i32;
                    plane.component_mapping = if i == 0 {
                        [0, -1, -1, -1]
                    } else {
                        [1, 2, -1, -1]
                    };
                    if i != 0 {
                        plane.shift_x = -0.5;
                    }
                }
                let mut output = ffi::pl_frame {
                    num_planes: 1,
                    repr: ffi::pl_color_repr {
                        sys: ffi::PL_COLOR_SYSTEM_RGB,
                        levels: ffi::PL_COLOR_LEVELS_FULL,
                        alpha: ffi::PL_ALPHA_INDEPENDENT,
                        bits: ffi::pl_bit_encoding {
                            sample_depth: 10,
                            color_depth: 10,
                            bit_shift: 0,
                        },
                        ..Default::default()
                    },
                    color: ffi::pl_color_space_hdr10,
                    ..Default::default()
                };
                output.color.hdr.max_luma = 1000.0;
                output.planes[0] = ffi::pl_plane {
                    texture: state.texture,
                    components: 4,
                    component_mapping: [0, 1, 2, 3],
                    ..Default::default()
                };
                let params = ffi::pl_render_params {
                    dither_params: ptr::null(),
                    peak_detect_params: ptr::null(),
                    info_callback: Some(gpu_timing::capture_render),
                    info_priv: ptr::from_ref(&*device.gpu_timings).cast_mut().cast(),
                    ..ffi::pl_render_default_params
                };
                ensure!(
                    ffi::pl_render_image(device.renderer, &source, &output, &params),
                    "render Profile 5 HDR10 picture"
                );
                state.value = state
                    .value
                    .checked_add(1)
                    .context("output timeline exhausted")?;
                ensure!(
                    ffi::pl_vulkan_hold_ex(
                        device.gpu,
                        &ffi::pl_vulkan_hold_params {
                            tex: state.texture,
                            layout: ffi::VK_IMAGE_LAYOUT_GENERAL,
                            qf: ffi::VK_QUEUE_FAMILY_EXTERNAL as u32,
                            semaphore: ffi::pl_vulkan_sem {
                                sem: state.semaphore,
                                value: state.value
                            },
                            ..Default::default()
                        }
                    ),
                    "transfer converted image to external display ownership"
                );
                state.held = true;
                Ok(())
            })();
            // Return shared-buffer ownership before the decoder can reuse it.
            let exported = ffi::pl_buf_export(device.gpu, buffer);
            if result.is_err() || !exported {
                ffi::pl_gpu_finish(device.gpu);
                if !exported {
                    device.clear_imports();
                }
                result?;
                ensure!(exported, "return NV15 storage to decoder ownership");
            }
            ffi::pl_gpu_flush(device.gpu);
        }
        device.in_flight = true;
        Ok(PendingFrame {
            target: Arc::clone(target),
            buffer,
            input: Some(input),
            completed: false,
        })
    }
}

unsafe fn unpack(
    device: &Device,
    buffer: ffi::pl_buf,
    allocation: usize,
    layout: Nv15Layout,
    plane: usize,
) -> Result<()> {
    // SAFETY: only called with the device lock and live buffer, after checked
    // layout validation. Shader generation copies every temporary description.
    unsafe {
        let target = device.planes[plane];
        let p = usize::from(plane != 0);
        let mut words = ffi::pl_buffer_var {
            var: ffi::pl_var_uint(c"words".as_ptr()),
            ..Default::default()
        };
        words.var.dim_a = (allocation / 4) as i32;
        words.layout = ffi::pl_std430_layout(0, &words.var);
        let descriptor = ffi::pl_shader_desc {
            desc: ffi::pl_desc {
                name: c"packed_data".as_ptr(),
                type_: ffi::PL_DESC_BUF_STORAGE,
                access: ffi::PL_DESC_ACCESS_READONLY,
                ..Default::default()
            },
            binding: ffi::pl_desc_binding {
                object: buffer.cast(),
                ..Default::default()
            },
            buffer_vars: &mut words,
            num_buffer_vars: 1,
            ..Default::default()
        };
        // Chroma stays interleaved: one invocation loads both components and
        // writes RG16, avoiding a second pass over the same packed UV storage.
        let body = CString::new(format!(
            "uvec2 pos = gl_GlobalInvocationID.xy;
            if (pos.x >= {w}u || pos.y >= {h}u) return;
            color = vec4(0.0, 0.0, 0.0, 1.0);
            for (uint c = 0u; c < {components}u; c++) {{
                uint bit_idx = (pos.x * {components}u + c) * 10u;
                uint byte_idx = {offset}u + pos.y * {pitch}u + bit_idx / 8u;
                uint a = (words[byte_idx / 4u] >> ((byte_idx % 4u) * 8u)) & 255u;
                uint b = (words[(byte_idx + 1u) / 4u] >> (((byte_idx + 1u) % 4u) * 8u)) & 255u;
                uint value = ((a | (b << 8u)) >> (bit_idx % 8u)) & 1023u;
                color[c] = float(value) / 65535.0;
            }}",
            w = layout.width >> p,
            h = layout.height >> p,
            components = p + 1,
            offset = layout.offsets[p],
            pitch = layout.pitches[p]
        ))?;
        let mut shader = ffi::pl_dispatch_begin(device.dispatch);
        ensure!(!shader.is_null(), "begin NV15 unpack shader");
        if !ffi::pl_shader_custom(
            shader,
            &ffi::pl_custom_shader {
                body: body.as_ptr(),
                description: c"NV15 10-bit unpack".as_ptr(),
                output: ffi::PL_SHADER_SIG_COLOR,
                compute: true,
                compute_group_size: [16, 16],
                output_w: (*target).params.w,
                output_h: (*target).params.h,
                descriptors: &descriptor,
                num_descriptors: 1,
                ..Default::default()
            },
        ) {
            ffi::pl_dispatch_abort(device.dispatch, &mut shader);
            bail!("generate NV15 unpack shader");
        }
        // Callback state outlives the dispatch and owns no native resources.
        // v7.351 dispatch.c run_pass() queries this shader's own pass->timer
        // and invokes its callback inline before pl_dispatch_finish returns.
        // Delayed samples therefore retain this pass's luma/chroma category.
        ffi::pl_dispatch_callback(
            device.dispatch,
            ptr::from_ref(&*device.gpu_timings).cast_mut().cast(),
            Some(if plane == 0 {
                gpu_timing::capture_luma
            } else {
                gpu_timing::capture_chroma
            }),
        );
        ensure!(
            ffi::pl_dispatch_finish(
                device.dispatch,
                &ffi::pl_dispatch_params {
                    shader: &mut shader,
                    target,
                    ..Default::default()
                }
            ),
            "dispatch NV15 unpack shader"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn import_cache_reuses_identity_and_evicts_the_least_recent_allocation() {
        let key = |inode| InputIdentity { device: 7, inode };
        let mut cache = ImportCache::new(NonZeroUsize::new(2).unwrap());
        assert_eq!(cache.insert(key(1), "first"), None);
        assert_eq!(cache.insert(key(2), "second"), None);
        assert_eq!(cache.get(key(1)), Some(&"first"));
        assert_eq!(cache.insert(key(3), "third"), Some("second"));
        assert!(cache.get(key(2)).is_none());
        assert!(
            cache
                .get(InputIdentity {
                    device: 8,
                    inode: 1
                })
                .is_none()
        );
        assert_eq!(cache.entries.len(), 2);
    }

    #[test]
    fn input_identity_survives_descriptor_duplication() -> Result<()> {
        let original = nix::sys::memfd::memfd_create(
            c"input-identity",
            nix::sys::memfd::MFdFlags::MFD_CLOEXEC,
        )?;
        let duplicate = original.try_clone()?;
        let other = nix::sys::memfd::memfd_create(
            c"input-identity",
            nix::sys::memfd::MFdFlags::MFD_CLOEXEC,
        )?;
        let identity = InputIdentity::of(original.as_fd())?;
        drop(original);
        assert_eq!(identity, InputIdentity::of(duplicate.as_fd())?);
        assert_ne!(identity, InputIdentity::of(other.as_fd())?);
        Ok(())
    }

    #[test]
    fn native_diagnostics_keep_bounded_recent_unicode_messages() {
        let diagnostics = NativeDiagnostics::default();
        for i in 0..NATIVE_LOG_MESSAGES + 3 {
            diagnostics.record(
                ffi::PL_LOG_DEBUG,
                &format!("entry-{i}: {}", "é".repeat(2000)),
            );
        }
        let messages = diagnostics.0.lock().unwrap();
        assert_eq!(messages.len(), NATIVE_LOG_MESSAGES);
        assert!(messages.front().unwrap().contains("entry-3:"));
        assert!(
            messages
                .iter()
                .all(|m| m.chars().count() <= NATIVE_LOG_CHARS + 4)
        );
        drop(messages);
        diagnostics.clear();
        assert_eq!(
            diagnostics.summary(),
            "libplacebo supplied no native diagnostic"
        );
    }

    #[test]
    fn native_callback_copies_messages_without_reentering_device_lock() {
        let mut diagnostics = Box::<NativeDiagnostics>::default();
        let message = CString::new("Texture creation failed: not supported").unwrap();
        // SAFETY: both allocations outlive the synchronous callback.
        unsafe {
            capture_native_log(
                (&mut *diagnostics as *mut NativeDiagnostics).cast(),
                ffi::PL_LOG_DEBUG,
                message.as_ptr(),
            );
            capture_native_log(ptr::null_mut(), ffi::PL_LOG_DEBUG, message.as_ptr());
        }
        drop(message);
        assert!(
            diagnostics
                .summary()
                .contains("Texture creation failed: not supported")
        );
    }

    #[test]
    fn rejects_nv15_overlaps_short_buffers_and_bad_rows() {
        let valid = Nv15Layout {
            width: 64,
            height: 32,
            offsets: [0, 4096],
            pitches: [128, 128],
        };
        assert!(valid.validate(6144).is_ok());
        assert!(valid.validate(6000).is_err());
        assert!(
            Nv15Layout {
                offsets: [0, 0],
                ..valid
            }
            .validate(6144)
            .is_err()
        );
        assert!(
            Nv15Layout {
                pitches: [64, 128],
                ..valid
            }
            .validate(6144)
            .is_err()
        );
        assert!(
            Nv15Layout {
                width: u32::MAX,
                ..valid
            }
            .validate(6144)
            .is_err()
        );
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;

    struct CheckedInput {
        device: ffi::VkDevice,
        semaphore: ffi::VkSemaphore,
        released: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Drop for CheckedInput {
        fn drop(&mut self) {
            let value = 1;
            let wait = ffi::VkSemaphoreWaitInfo {
                sType: ffi::VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                semaphoreCount: 1,
                pSemaphores: &self.semaphore,
                pValues: &value,
                ..Default::default()
            };
            // SAFETY: PendingFrame drops its input before its target/context.
            assert_eq!(
                unsafe { ffi::vkWaitSemaphores(self.device, &wait, 0) },
                ffi::VK_SUCCESS
            );
            self.released
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    fn pending_upload() -> Result<(
        PendingFrame<CheckedInput>,
        Arc<std::sync::atomic::AtomicBool>,
    )> {
        let mut device = Device {
            log: ptr::null(),
            diagnostics: Box::default(),
            gpu_timings: Box::default(),
            vulkan: ptr::null(),
            gpu: ptr::null(),
            renderer: ptr::null_mut(),
            dispatch: ptr::null_mut(),
            planes: [ptr::null(); 2],
            imports: ImportCache::new(NonZeroUsize::new(1).unwrap()),
            in_flight: false,
            clear_imports_pending: false,
            gbm: None,
            metadata: None,
        };
        // SAFETY: this fixture owns all GPU resources. The target owns the
        // texture/semaphore and Device owns the upload buffer after insertion.
        unsafe {
            device.vulkan = ffi::pl_vulkan_create(
                ptr::null(),
                &ffi::pl_vulkan_params {
                    allow_software: true,
                    ..ffi::pl_vulkan_default_params
                },
            );
            ensure!(!device.vulkan.is_null(), "create asynchronous test device");
            device.gpu = (*device.vulkan).gpu;
            let format = ffi::pl_find_fmt(
                device.gpu,
                ffi::PL_FMT_UNORM,
                4,
                8,
                8,
                ffi::PL_FMT_CAP_SAMPLEABLE | ffi::PL_FMT_CAP_HOST_READABLE,
            );
            ensure!(!format.is_null(), "find asynchronous test texture format");
            let mut texture = ffi::pl_tex_create(
                device.gpu,
                &ffi::pl_tex_params {
                    w: 16,
                    h: 16,
                    format,
                    sampleable: true,
                    host_writable: true,
                    host_readable: true,
                    export_handle: ffi::PL_HANDLE_FD,
                    ..Default::default()
                },
            );
            ensure!(!texture.is_null(), "create asynchronous test texture");
            let semaphore = ffi::pl_vulkan_sem_create(
                device.gpu,
                &ffi::pl_vulkan_sem_params {
                    type_: ffi::VK_SEMAPHORE_TYPE_TIMELINE,
                    ..Default::default()
                },
            );
            if semaphore.is_null() {
                ffi::pl_tex_destroy(device.gpu, &mut texture);
                bail!("create asynchronous test semaphore");
            }
            let bytes = [0x5a_u8; 16 * 16 * 4];
            let buffer = ffi::pl_buf_create(
                device.gpu,
                &ffi::pl_buf_params {
                    size: bytes.len(),
                    export_handle: ffi::PL_HANDLE_FD,
                    initial_data: bytes.as_ptr().cast(),
                    ..Default::default()
                },
            );
            let fd = nix::sys::memfd::memfd_create(
                c"pending-upload",
                nix::sys::memfd::MFdFlags::MFD_CLOEXEC,
            )?;
            device.imports.insert(
                InputIdentity::of(fd.as_fd())?,
                ImportedInput {
                    buffer,
                    allocation: bytes.len(),
                    _fd: fd.try_clone()?,
                },
            );
            let vk_device = (*device.vulkan).device;
            let core = Arc::new(Mutex::new(device));
            let target = Arc::new(Target {
                core: Arc::clone(&core),
                fd,
                layout: OutputLayout {
                    width: 16,
                    height: 16,
                    pitch: 64,
                    fourcc: 0,
                    modifier: 0,
                    allocation_bytes: bytes.len() as u64,
                },
                state: Mutex::new(TargetState {
                    texture,
                    semaphore,
                    value: 1,
                    held: false,
                    bo: None,
                }),
            });
            let mut device = Device::lock(&core);
            ensure!(!buffer.is_null(), "create asynchronous test upload buffer");
            ensure!(
                ffi::pl_tex_upload(
                    device.gpu,
                    &ffi::pl_tex_transfer_params {
                        tex: texture,
                        buf: buffer,
                        ..Default::default()
                    }
                ),
                "submit asynchronous test upload"
            );
            ensure!(
                ffi::pl_vulkan_hold_ex(
                    device.gpu,
                    &ffi::pl_vulkan_hold_params {
                        tex: texture,
                        layout: ffi::VK_IMAGE_LAYOUT_GENERAL,
                        qf: ffi::VK_QUEUE_FAMILY_EXTERNAL as u32,
                        semaphore: ffi::pl_vulkan_sem {
                            sem: semaphore,
                            value: 1
                        },
                        ..Default::default()
                    }
                ),
                "submit asynchronous test ownership transfer"
            );
            target.state.lock().unwrap().held = true;
            ensure!(
                ffi::pl_buf_export(device.gpu, buffer),
                "export asynchronous test input"
            );
            ffi::pl_gpu_flush(device.gpu);
            device.in_flight = true;
            let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
            Ok((
                PendingFrame {
                    target,
                    buffer,
                    completed: false,
                    input: Some(CheckedInput {
                        device: vk_device,
                        semaphore,
                        released: Arc::clone(&released),
                    }),
                },
                released,
            ))
        }
    }

    #[test]
    #[ignore = "requires a Vulkan implementation; explicitly runnable on llvmpipe"]
    fn gpu_pending_wait_retains_input_and_produces_finished_pixels() -> Result<()> {
        let (pending, released) = pending_upload()?;
        assert!(!released.load(std::sync::atomic::Ordering::Acquire));
        let frame = pending.wait()?;
        assert!(released.load(std::sync::atomic::Ordering::Acquire));
        let device = Device::lock(&frame.0.core);
        assert!(!device.in_flight);
        let mut state = frame.0.state.lock().unwrap();
        let mut bytes = [0_u8; 16 * 16 * 4];
        // SAFETY: wait confirmed the ownership transfer; fixture has no KMS
        // user. Acquire the texture back before downloading its contents.
        unsafe {
            ffi::pl_vulkan_release_ex(
                device.gpu,
                &ffi::pl_vulkan_release_params {
                    tex: state.texture,
                    layout: ffi::VK_IMAGE_LAYOUT_GENERAL,
                    qf: ffi::VK_QUEUE_FAMILY_EXTERNAL as u32,
                    ..Default::default()
                },
            );
            state.held = false;
            ensure!(
                ffi::pl_tex_download(
                    device.gpu,
                    &ffi::pl_tex_transfer_params {
                        tex: state.texture,
                        ptr: bytes.as_mut_ptr().cast(),
                        ..Default::default()
                    }
                ),
                "download asynchronous test output"
            );
        }
        assert_eq!(bytes, [0x5a_u8; 16 * 16 * 4]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Vulkan implementation; explicitly runnable on llvmpipe"]
    fn gpu_pending_drop_drains_before_input_release_and_deferred_cache_clear() -> Result<()> {
        let (pending, released) = pending_upload()?;
        let core = Arc::clone(&pending.target.core);
        {
            let mut device = Device::lock(&core);
            device.clear_imports();
            assert!(device.clear_imports_pending);
            assert_eq!(device.imports.entries.len(), 1);
        }
        // Simulate early return from CPU overlay preparation. No explicit wait.
        let failed = (|| -> Result<()> {
            let _pending = pending;
            bail!("overlay preparation failed");
        })();
        assert!(failed.is_err());
        assert!(released.load(std::sync::atomic::Ordering::Acquire));
        let device = Device::lock(&core);
        assert!(!device.in_flight);
        assert!(!device.clear_imports_pending);
        assert!(device.imports.entries.is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "requires a Vulkan implementation; explicitly runnable on llvmpipe"]
    fn gpu_unpack_matches_padded_nv15() -> Result<()> {
        let width = 68u32;
        let height = 34u32;
        let pitch = 96u32;
        let layout = Nv15Layout {
            width,
            height,
            pitches: [pitch; 2],
            offsets: [0, pitch * height],
        };
        let mut packed = vec![0u8; (pitch * height * 3 / 2) as usize];
        layout.validate(packed.len())?;
        for plane in 0..2 {
            for y in 0..(height >> plane) {
                for x in 0..width {
                    let value = ((x * 53 + y * 97 + plane as u32 * 311) & 1023) as u16;
                    let bit = x * 10;
                    let index = (layout.offsets[plane] + y * pitch + bit / 8) as usize;
                    let shifted = value << (bit % 8);
                    packed[index] |= shifted as u8;
                    packed[index + 1] |= (shifted >> 8) as u8;
                }
            }
        }
        let mut device = Device {
            log: ptr::null(),
            diagnostics: Box::default(),
            gpu_timings: Box::default(),
            vulkan: ptr::null(),
            gpu: ptr::null(),
            renderer: ptr::null_mut(),
            dispatch: ptr::null_mut(),
            planes: [ptr::null(); 2],
            imports: ImportCache::new(NonZeroUsize::new(1).unwrap()),
            in_flight: false,
            clear_imports_pending: false,
            gbm: None,
            metadata: None,
        };
        // SAFETY: test owns the core and all host allocations through finish.
        unsafe {
            device.log = ffi::pl_log_create(ffi::PL_API_VER as i32, ptr::null());
            device.vulkan = ffi::pl_vulkan_create(
                device.log,
                &ffi::pl_vulkan_params {
                    allow_software: true,
                    ..ffi::pl_vulkan_default_params
                },
            );
            ensure!(
                !device.vulkan.is_null(),
                "create software Vulkan test device"
            );
            device.gpu = (*device.vulkan).gpu;
            device.dispatch = ffi::pl_dispatch_create(device.log, device.gpu);
            ensure!(!device.dispatch.is_null(), "create test dispatch");
            for (i, plane) in device.planes.iter_mut().enumerate() {
                let format = ffi::pl_find_fmt(
                    device.gpu,
                    ffi::PL_FMT_UNORM,
                    (i + 1) as i32,
                    16,
                    16,
                    ffi::PL_FMT_CAP_SAMPLEABLE
                        | ffi::PL_FMT_CAP_STORABLE
                        | ffi::PL_FMT_CAP_RENDERABLE
                        | ffi::PL_FMT_CAP_HOST_READABLE,
                );
                ensure!(!format.is_null(), "find test R16/RG16 format");
                let shift = u32::from(i != 0);
                *plane = ffi::pl_tex_create(
                    device.gpu,
                    &ffi::pl_tex_params {
                        w: (width >> shift) as i32,
                        h: (height >> shift) as i32,
                        format,
                        sampleable: true,
                        storable: true,
                        renderable: true,
                        host_readable: true,
                        ..Default::default()
                    },
                );
                ensure!(!plane.is_null(), "allocate test plane");
            }
            let mut buffer = ffi::pl_buf_create(
                device.gpu,
                &ffi::pl_buf_params {
                    size: packed.len(),
                    storable: true,
                    initial_data: packed.as_ptr().cast(),
                    ..Default::default()
                },
            );
            ensure!(!buffer.is_null(), "create test NV15 buffer");
            let result = (|| -> Result<()> {
                for plane in 0..2 {
                    unpack(&device, buffer, packed.len(), layout, plane)?;
                    let shift = u32::from(plane != 0);
                    let w = width >> shift;
                    let h = height >> shift;
                    let components = plane as u32 + 1;
                    let mut values = vec![0u16; (w * h * components) as usize];
                    ensure!(
                        ffi::pl_tex_download(
                            device.gpu,
                            &ffi::pl_tex_transfer_params {
                                tex: device.planes[plane],
                                ptr: values.as_mut_ptr().cast(),
                                ..Default::default()
                            }
                        ),
                        "download unpacked samples"
                    );
                    for y in 0..h {
                        for x in 0..w {
                            for component in 0..components {
                                let sample = x * components + component;
                                let expected = ((sample * 53 + y * 97 + shift * 311) & 1023) as u16;
                                ensure!(
                                    values[((y * w + x) * components + component) as usize]
                                        == expected,
                                    "unpack mismatch at plane {plane}, {x},{y}, component {component}"
                                );
                            }
                        }
                    }
                }
                Ok(())
            })();
            ffi::pl_gpu_finish(device.gpu);
            ffi::pl_buf_destroy(device.gpu, &mut buffer);
            if result.is_ok() {
                let timings = device.gpu_timings.snapshot();
                let passes: Vec<_> = timings.passes().collect();
                assert_eq!(passes.len(), 2);
                assert_eq!(passes[0].kind, GpuPassKind::Nv15Luma);
                assert_eq!(passes[1].kind, GpuPassKind::Nv15Chroma);
                assert!(passes.iter().all(|pass| pass.dispatches == 1));
                assert_eq!(timings.invalid_callbacks, 0);
            }
            result
        }
    }
}
