//! Bounded copies of libplacebo's asynchronous, rolling GPU timer results.

use libplacebo_sys as ffi;
use std::{ffi::c_void, sync::Mutex};

// Diagnostic storage, independent of the frame/capture pools. Unknown shader
// variants after this limit are counted without growing callback storage.
const MAX_PASSES: usize = 16;
const DESCRIPTION_BYTES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuPassKind {
    Nv15Luma,
    Nv15Chroma,
    Render,
}

/// The latest window from one shader's native timer. Results can be delayed or
/// absent; this is neither the current frame's timing nor a cumulative total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTimingWindow {
    pub samples: u16,
    pub last_ns: u64,
    pub average_ns: u64,
    pub peak_ns: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuPassTiming {
    pub kind: GpuPassKind,
    pub signature: u64,
    pub dispatches: u64,
    pub render_stage: Option<u32>,
    pub render_index: Option<u32>,
    pub window: Option<GpuTimingWindow>,
    description: [u8; DESCRIPTION_BYTES],
    description_len: usize,
}

impl GpuPassTiming {
    /// Shader description copied during dispatch. Lossy UTF-8 conversion, if
    /// needed, happens here on the reporting caller, outside native callbacks.
    pub fn description(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(&self.description[..self.description_len])
    }
}

/// A snapshot scoped to one converter lifetime. Each pass retains at most the
/// latest 256 native timing samples' summary; windows must not be accumulated.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuTimingSnapshot {
    passes: [Option<GpuPassTiming>; MAX_PASSES],
    pub untracked_dispatches: u64,
    pub invalid_callbacks: u64,
}

impl GpuTimingSnapshot {
    pub fn passes(&self) -> impl Iterator<Item = &GpuPassTiming> {
        self.passes.iter().flatten()
    }
}

#[derive(Default)]
pub(super) struct TimingCapture(Mutex<GpuTimingSnapshot>);

impl TimingCapture {
    pub fn snapshot(&self) -> GpuTimingSnapshot {
        *self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn record(
        &self,
        kind: GpuPassKind,
        info: &ffi::pl_dispatch_info,
        stage: Option<u32>,
        index: Option<u32>,
        description: impl FnOnce() -> ([u8; DESCRIPTION_BYTES], usize),
    ) {
        let mut state = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if !(0..=256).contains(&info.num_samples) {
            state.invalid_callbacks = state.invalid_callbacks.saturating_add(1);
            return;
        }
        let slot = state
            .passes
            .iter()
            .position(|p| p.is_some_and(|p| p.kind == kind && p.signature == info.signature))
            .or_else(|| state.passes.iter().position(Option::is_none));
        let Some(slot) = slot else {
            state.untracked_dispatches = state.untracked_dispatches.saturating_add(1);
            return;
        };
        let pass = state.passes[slot].get_or_insert_with(|| {
            let (description, description_len) = description();
            GpuPassTiming {
                kind,
                signature: info.signature,
                dispatches: 0,
                render_stage: stage,
                render_index: index,
                window: None,
                description,
                description_len,
            }
        });
        pass.dispatches = pass.dispatches.saturating_add(1);
        pass.render_stage = stage;
        pass.render_index = index;
        pass.window = (info.num_samples != 0).then_some(GpuTimingWindow {
            samples: info.num_samples as u16,
            last_ns: info.last,
            average_ns: info.average,
            peak_ns: info.peak,
        });
    }
}

// SAFETY: info.shader and its description must be valid through this call.
unsafe fn copy_description(info: &ffi::pl_dispatch_info) -> ([u8; DESCRIPTION_BYTES], usize) {
    let mut bytes = [0; DESCRIPTION_BYTES];
    if info.shader.is_null() {
        return (bytes, 0);
    }
    // SAFETY: libplacebo's shader description is valid until the callback
    // returns. Only bounded bytes are copied; no native pointer is retained.
    unsafe {
        let description = (*info.shader).description;
        if description.is_null() {
            return (bytes, 0);
        }
        for (i, byte) in bytes.iter_mut().enumerate() {
            let value = *description.add(i) as u8;
            if value == 0 {
                return (bytes, i);
            }
            *byte = value;
        }
    }
    (bytes, DESCRIPTION_BYTES)
}

fn capture(
    private: *mut c_void,
    info: *const ffi::pl_dispatch_info,
    kind: GpuPassKind,
    stage: Option<u32>,
    index: Option<u32>,
) {
    // No unwind crosses C, including after future changes to record(). The
    // dedicated lock never calls native code or takes the outer Device lock.
    let _ = std::panic::catch_unwind(|| {
        if private.is_null() || info.is_null() {
            return;
        }
        // SAFETY: Device owns the boxed state through renderer/dispatch
        // destruction, and libplacebo supplies info for this callback's scope.
        unsafe {
            (&*private.cast::<TimingCapture>())
                .record(kind, &*info, stage, index, || copy_description(&*info));
        }
    });
}

pub(super) unsafe extern "C" fn capture_luma(
    private: *mut c_void,
    info: *const ffi::pl_dispatch_info,
) {
    capture(private, info, GpuPassKind::Nv15Luma, None, None);
}

pub(super) unsafe extern "C" fn capture_chroma(
    private: *mut c_void,
    info: *const ffi::pl_dispatch_info,
) {
    capture(private, info, GpuPassKind::Nv15Chroma, None, None);
}

pub(super) unsafe extern "C" fn capture_render(
    private: *mut c_void,
    info: *const ffi::pl_render_info,
) {
    if info.is_null() {
        return;
    }
    // SAFETY: libplacebo supplies valid render/pass info for this call only.
    let info = unsafe { &*info };
    capture(
        private,
        info.pass,
        GpuPassKind::Render,
        Some(info.stage),
        u32::try_from(info.index).ok(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callbacks_replace_delayed_windows_and_keep_passes_separate() {
        let outer_device = Mutex::new(());
        let _device = outer_device.lock().unwrap();
        let capture = Box::<TimingCapture>::default();
        let private = std::ptr::from_ref(&*capture).cast_mut().cast();
        let mut info = ffi::pl_dispatch_info {
            signature: 7,
            num_samples: 2,
            last: 20,
            average: 15,
            peak: 20,
            ..Default::default()
        };
        // SAFETY: synchronous callbacks borrow owned, live fixture storage.
        unsafe {
            capture_luma(private, &info);
            capture_luma(private, &info);
            capture_chroma(private, &info);
            capture_render(
                private,
                &ffi::pl_render_info {
                    pass: &info,
                    stage: ffi::PL_RENDER_STAGE_FRAME,
                    index: 1,
                    ..Default::default()
                },
            );
            info.num_samples = 256;
            info.last = 30;
            capture_luma(private, &info);
        }
        let snapshot = capture.snapshot();
        let passes: Vec<_> = snapshot.passes().collect();
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[0].dispatches, 3);
        assert_eq!(passes[0].window.unwrap().samples, 256);
        assert_eq!(passes[0].window.unwrap().last_ns, 30);
        assert_eq!(passes[1].kind, GpuPassKind::Nv15Chroma);
        assert_eq!(passes[1].window.unwrap().samples, 2);
        assert_eq!(passes[2].render_index, Some(1));
    }

    #[test]
    fn empty_and_invalid_samples_do_not_claim_gpu_measurements() {
        let capture = TimingCapture::default();
        let mut info = ffi::pl_dispatch_info::default();
        capture.record(GpuPassKind::Render, &info, Some(0), Some(0), || {
            ([0; DESCRIPTION_BYTES], 0)
        });
        assert!(capture.snapshot().passes().next().unwrap().window.is_none());
        for count in [-1, 257] {
            info.num_samples = count;
            capture.record(GpuPassKind::Render, &info, Some(0), Some(0), || {
                ([0; DESCRIPTION_BYTES], 0)
            });
        }
        assert_eq!(capture.snapshot().invalid_callbacks, 2);
        assert_eq!(capture.snapshot().passes().next().unwrap().dispatches, 1);
        // SAFETY: null callbacks are ignored before dereferencing pointers.
        unsafe {
            capture_luma(std::ptr::null_mut(), &info);
            capture_render(std::ptr::null_mut(), std::ptr::null());
        }
    }

    #[test]
    fn callback_storage_and_copied_descriptions_stay_bounded() {
        let capture = TimingCapture::default();
        let text = std::ffi::CString::new("a".repeat(256)).unwrap();
        let shader = ffi::pl_shader_info_t {
            description: text.as_ptr(),
            ..Default::default()
        };
        for signature in 0..MAX_PASSES as u64 + 3 {
            let info = ffi::pl_dispatch_info {
                signature,
                shader: &shader,
                ..Default::default()
            };
            // SAFETY: the description fixture outlives this immediate copy.
            capture.record(GpuPassKind::Render, &info, Some(0), Some(0), || unsafe {
                copy_description(&info)
            });
        }
        drop(text);
        let snapshot = capture.snapshot();
        assert_eq!(snapshot.passes().count(), MAX_PASSES);
        assert_eq!(snapshot.untracked_dispatches, 3);
        assert!(
            snapshot
                .passes()
                .all(|p| p.description().len() == DESCRIPTION_BYTES)
        );
        // Repeated known passes still update after all slots are occupied.
        capture.record(
            GpuPassKind::Render,
            &ffi::pl_dispatch_info::default(),
            Some(0),
            Some(0),
            || panic!("known pass must not copy its description again"),
        );
        assert_eq!(capture.snapshot().passes().next().unwrap().dispatches, 2);
    }

    #[test]
    fn moved_callback_owner_keeps_storage_and_new_converter_resets_counts() {
        let original = Box::<TimingCapture>::default();
        let private = std::ptr::from_ref(&*original).cast_mut().cast();
        let retained_by_device = original;
        let info = ffi::pl_dispatch_info {
            num_samples: 1,
            last: 42,
            ..Default::default()
        };
        // SAFETY: moving the Box does not move its allocation, which remains
        // owned throughout the synchronous callback and snapshot copy.
        unsafe { capture_luma(private, &info) };
        let old = retained_by_device.snapshot();
        drop(retained_by_device);
        let recreated_device = Box::<TimingCapture>::default();
        assert_eq!(recreated_device.snapshot().passes().count(), 0);
        assert_eq!(recreated_device.snapshot().untracked_dispatches, 0);
        assert_eq!(old.passes().next().unwrap().dispatches, 1);
        assert_eq!(old.passes().next().unwrap().window.unwrap().last_ns, 42);
    }
}
