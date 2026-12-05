//! Stage 4A Direct-to-COM `ID3D12GraphicsCommandList` pass-through (`VICTORY_DIRECT_COM=1`).
//!
//! On eligible command lists (by default `COMPUTE` (`kind == 2`) and `COPY` (`kind == 3`);
//! or all kinds including `DIRECT` (`kind == 0`) when `VICTORY_DIRECT_COM=all`), recording
//! executes directly on the calling title thread onto an uncontended per-list [`HostList`]
//! and uncontended [`crate::draw::State`]:
//! - Zero `Front::words` word-stream serialization,
//! - Zero `READY` mutex or `victory-list-*` worker thread handoff,
//! - Zero `Mutex<draw::State>` lock contention on the hot recording path,
//! - Zero `Recording::wait()` at `ExecuteCommandLists` submission.
//!
//! Opt-in behind `VICTORY_DIRECT_COM=1` (or `VICTORY_DIRECT_COM=all`); defaults to `false`
//! so `VICTORY_DIRECT_COM=0` stays 100% identical to the existing recording path.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::time::Instant;

use super::*;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// `D3D12_COMMAND_LIST_TYPE_DIRECT`.
#[cfg(test)]
pub(crate) const KIND_DIRECT: u32 = 0;
/// `D3D12_COMMAND_LIST_TYPE_BUNDLE`.
#[cfg(test)]
pub(crate) const KIND_BUNDLE: u32 = 1;
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE`.
pub(crate) const KIND_COMPUTE: u32 = 2;
/// `D3D12_COMMAND_LIST_TYPE_COPY`.
pub(crate) const KIND_COPY: u32 = 3;

/// Telemetry reporting interval (30 seconds).
const TELEMETRY_INTERVAL_MS: u64 = 30_000;

/// Operating mode selected by `VICTORY_DIRECT_COM`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectMode {
    /// Disabled (default): zero overhead, existing `VICTORY_THIN` / `list.rs` path untouched.
    Off,
    /// Stage 4A default (`VICTORY_DIRECT_COM=1`): `COMPUTE` (`kind == 2`) and `COPY` (`kind == 3`).
    ComputeAndCopy,
    /// Explicit full-coverage test mode (`VICTORY_DIRECT_COM=all`): all command list kinds.
    All,
}

impl DirectMode {
    /// Pure parser for `VICTORY_DIRECT_COM` values.
    pub(crate) fn parse(val: Option<&str>) -> Self {
        match val.map(str::trim) {
            Some(s) if s == "1" => Self::ComputeAndCopy,
            Some(s) if s.eq_ignore_ascii_case("all") => Self::All,
            _ => Self::Off,
        }
    }

    #[inline]
    pub(crate) const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[inline]
    pub(crate) const fn eligible_kind(self, kind: u32) -> bool {
        match self {
            Self::Off => false,
            Self::ComputeAndCopy => kind == KIND_COMPUTE || kind == KIND_COPY,
            Self::All => true,
        }
    }
}

fn mode() -> DirectMode {
    static MODE: OnceLock<DirectMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_DIRECT_COM").ok();
        let parsed = DirectMode::parse(raw.as_deref());
        if parsed.is_enabled() {
            tracing::info!(
                mode = ?parsed,
                "Direct-to-COM command list recording enabled (VICTORY_DIRECT_COM)"
            );
        }
        parsed
    })
}

/// Whether Direct-to-COM pass-through recording is enabled (`VICTORY_DIRECT_COM=1`
/// or `VICTORY_DIRECT_COM=all`; defaults to `false`).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| mode().is_enabled())
}

/// Whether a command list of `kind` (`D3D12_COMMAND_LIST_TYPE`) is eligible for
/// Direct-to-COM recording under the active `VICTORY_DIRECT_COM` setting.
#[inline]
pub(crate) fn eligible_kind(kind: u32) -> bool {
    mode().eligible_kind(kind)
}

// Atomic telemetry counters logged every 30s when `VICTORY_DIRECT_COM=1`.
static DIRECT_COM_LISTS: AtomicU64 = AtomicU64::new(0);
static DIRECT_COM_TIER_A_CALLS: AtomicU64 = AtomicU64::new(0);
static DIRECT_COM_TIER_BC_CALLS: AtomicU64 = AtomicU64::new(0);
static DIRECT_COM_RESET_US: AtomicU64 = AtomicU64::new(0);
static DIRECT_COM_CLOSE_US: AtomicU64 = AtomicU64::new(0);
static LAST_TELEMETRY_MS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of Direct-to-COM atomic telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TelemetrySnapshot {
    pub(crate) direct_com_lists: u64,
    pub(crate) direct_com_tier_a_calls: u64,
    pub(crate) direct_com_tier_bc_calls: u64,
    pub(crate) direct_com_reset_us: u64,
    pub(crate) direct_com_close_us: u64,
}

#[allow(dead_code)]
pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        direct_com_lists: DIRECT_COM_LISTS.load(Relaxed),
        direct_com_tier_a_calls: DIRECT_COM_TIER_A_CALLS.load(Relaxed),
        direct_com_tier_bc_calls: DIRECT_COM_TIER_BC_CALLS.load(Relaxed),
        direct_com_reset_us: DIRECT_COM_RESET_US.load(Relaxed),
        direct_com_close_us: DIRECT_COM_CLOSE_US.load(Relaxed),
    }
}

fn maybe_log_telemetry() {
    if !enabled() {
        return;
    }
    let now = crate::host::now_ms();
    let prev = LAST_TELEMETRY_MS.load(Relaxed);
    if prev == 0 {
        let _ = LAST_TELEMETRY_MS.compare_exchange(0, now.max(1), AcqRel, Relaxed);
        return;
    }
    if now.saturating_sub(prev) < TELEMETRY_INTERVAL_MS {
        return;
    }
    if LAST_TELEMETRY_MS
        .compare_exchange(prev, now, AcqRel, Relaxed)
        .is_ok()
    {
        let direct_com_lists = DIRECT_COM_LISTS.swap(0, Relaxed);
        let direct_com_tier_a_calls = DIRECT_COM_TIER_A_CALLS.swap(0, Relaxed);
        let direct_com_tier_bc_calls = DIRECT_COM_TIER_BC_CALLS.swap(0, Relaxed);
        let direct_com_reset_us = DIRECT_COM_RESET_US.swap(0, Relaxed);
        let direct_com_close_us = DIRECT_COM_CLOSE_US.swap(0, Relaxed);
        tracing::info!(
            direct_com_lists,
            direct_com_tier_a_calls,
            direct_com_tier_bc_calls,
            direct_com_reset_us,
            direct_com_close_us,
            "Direct-to-COM telemetry (30s window)"
        );
    }
}

#[inline(always)]
fn current_tid() -> u32 {
    // SAFETY: `GetCurrentThreadId` has no preconditions and returns the current OS thread ID.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// Per-list Direct-to-COM state embedded in [`super::List`].
///
/// When `active == false`, `state` is `None` (zero heap allocation, zero lock/atomic cost).
/// When `active == true`, D3D12 guarantees single-writer ownership per list between `Reset`
/// and `Close`; `owner_tid` checks that invariant via `debug_assert!` while `state` gives
/// uncontended mutable access to `draw::State` without acquiring a `Mutex`.
pub(super) struct DirectState {
    active: bool,
    closed: AtomicBool,
    owner_tid: AtomicU32,
    state: UnsafeCell<Option<Box<crate::draw::State>>>,
}

impl DirectState {
    pub(super) fn inactive() -> Self {
        Self {
            active: false,
            closed: AtomicBool::new(true),
            owner_tid: AtomicU32::new(0),
            state: UnsafeCell::new(None),
        }
    }

    pub(super) fn new_active(pipeline: This) -> Self {
        let mut draw_state = Box::new(crate::draw::State::default());
        draw_state.set_pipeline(pipeline);
        DIRECT_COM_LISTS.fetch_add(1, Relaxed);
        Self {
            active: true,
            // D3D12 command lists start open on CreateCommandList.
            closed: AtomicBool::new(false),
            // Left 0 until the first recording call or `Reset` so init-thread-created
            // pooled command lists transfer cleanly to worker threads.
            owner_tid: AtomicU32::new(0),
            state: UnsafeCell::new(Some(draw_state)),
        }
    }

    #[inline(always)]
    pub(super) fn is_active(&self) -> bool {
        self.active
    }

    #[inline(always)]
    pub(super) fn is_closed(&self) -> bool {
        self.closed.load(Acquire)
    }

    /// Records the owning thread and marks the list open on `Reset` / `ResetX`.
    #[inline(always)]
    pub(super) fn claim_on_reset(&self) {
        self.closed.store(false, Release);
        self.owner_tid.store(current_tid(), Release);
    }

    /// Verifies in debug builds that only one thread records into this list between
    /// `Reset` and `Close` (lazy-claiming on first call after `CreateCommandList`).
    #[inline(always)]
    pub(super) fn check_owner(&self) {
        #[cfg(debug_assertions)]
        {
            let tid = current_tid();
            let owner = self.owner_tid.load(Acquire);
            if owner == 0 {
                let _ = self.owner_tid.compare_exchange(0, tid, AcqRel, Acquire);
            } else {
                debug_assert_eq!(
                    owner, tid,
                    "Direct-to-COM command list accessed concurrently by thread {tid} while owned by thread {owner}"
                );
            }
        }
    }

    /// Transitions the list from open to closed atomically, returning `true` only
    /// on the open -> closed transition (making repeated `Close()` idempotent).
    #[inline(always)]
    pub(super) fn mark_closed(&self) -> bool {
        !self.closed.swap(true, AcqRel)
    }

    /// Releases single-writer ownership after `host.close()` completes, verifying
    /// in debug builds that the closing thread matches the recording owner (or 0).
    #[inline(always)]
    pub(super) fn release_owner(&self) {
        #[cfg(debug_assertions)]
        {
            let tid = current_tid();
            let owner = self.owner_tid.swap(0, AcqRel);
            debug_assert!(
                owner == 0 || owner == tid,
                "Direct-to-COM Close() called by thread {tid} while owned by thread {owner}"
            );
        }
        #[cfg(not(debug_assertions))]
        {
            self.owner_tid.store(0, Release);
        }
    }

    /// Marks the list closed and clears thread ownership when detached during
    /// `ExecuteCommandLists` (which may run on a different thread than recording).
    /// Returns `true` if the list was still open and its `HostList` needs `close()`.
    #[inline(always)]
    pub(super) fn force_close_on_detach(&self) -> bool {
        self.owner_tid.store(0, Release);
        !self.closed.swap(true, AcqRel)
    }

    /// Runs `f` on the uncontended per-list `draw::State` without acquiring a `Mutex`.
    ///
    /// # Safety
    /// Must only be called when `self.active == true` and the caller has exclusive
    /// access to the `List` (single-writer title thread during recording, or submit
    /// thread after `Close`).
    #[inline(always)]
    pub(super) unsafe fn with_state_unchecked<R>(
        &self,
        f: impl FnOnce(&mut crate::draw::State) -> R,
    ) -> R {
        // SAFETY: `active == true` always initializes `state` to `Some(Box<State>)`;
        // exclusive access is guaranteed by the caller.
        let state = unsafe { (*self.state.get()).as_deref_mut().expect("active DirectState missing draw::State") };
        f(state)
    }
}

#[inline(always)]
fn items<'a, T>(ptr: *const T, count: u32) -> &'a [T] {
    if ptr.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` contiguous items.
    unsafe { std::slice::from_raw_parts(ptr, count as usize) }
}

/// Runs `f` directly against the list's `HostList` and uncontended `draw::State`
/// on the calling title thread (zero `Mutex`, zero `Front::words`).
#[inline(always)]
fn with_direct_state(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    if this.is_null() {
        return;
    }
    // SAFETY: `this` is one of our Direct-to-COM `List`s.
    let list = unsafe { &*this.cast::<List>() };
    list.direct.check_owner();
    let Some(host) = list.host.as_ref() else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    let started = Instant::now();
    // SAFETY: single-writer title thread owns `this` while recording.
    unsafe {
        list.direct.with_state_unchecked(|state| f(host, state));
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

#[inline(always)]
fn note_tier_a(this: This) {
    if !this.is_null() {
        // SAFETY: `this` is one of our Direct-to-COM `List`s.
        unsafe { (*this.cast::<List>()).direct.check_owner() };
    }
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
}

#[inline(always)]
fn note_tier_bc(this: This) {
    if !this.is_null() {
        // SAFETY: `this` is one of our Direct-to-COM `List`s.
        unsafe { (*this.cast::<List>()).direct.check_owner() };
    }
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
}

// ============================================================================
// Tier-A Fast-Forward Methods (Direct per-list COM / uncontended HostList)
// ============================================================================

extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Direct-to-COM Close");
    let started = Instant::now();
    if !this.is_null() {
        // SAFETY: `this` is one of our Direct-to-COM `List`s.
        let list = unsafe { &*this.cast::<List>() };
        if !list.direct.is_closed() {
            list.direct.check_owner();
            if list.direct.mark_closed()
                && let Some(host) = list.host.as_ref()
            {
                host.close();
            }
            list.direct.release_owner();
        }
    }
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    DIRECT_COM_CLOSE_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    maybe_log_telemetry();
    S_OK
}

extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if this.is_null() || allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's Direct-to-COM list Reset");
    let started = Instant::now();
    if !crate::queue::cuts() {
        VALUE_WAITS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&(list, _)| list != this as usize);
    }
    // SAFETY: the title passes one of our lists and neither records into nor
    // submits it during `Reset`.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let was_closed = list.direct.is_closed();
    list.direct.claim_on_reset();
    {
        let mut uploads = list.uploads.lock().unwrap_or_else(|e| e.into_inner());
        if !uploads.is_empty() {
            uploads.clear();
        }
    }
    list.earlier.clear();
    list.gate.clear();
    let had_host = list.host.is_some();
    if !had_host {
        list.host = fresh_list();
    }
    if let Some(host) = list.host.as_ref()
        && had_host
    {
        // D3D12 requires a list to be closed before Reset(); if the title
        // abandoned an open list without calling Close(), close it first.
        if !was_closed {
            host.close();
        }
        host.reset();
    }
    // Always reset draw::State even if `fresh_list()` returned None so stale
    // pipeline, render target, and descriptor-table state never leaks across Reset.
    // SAFETY: single-writer title thread owns `this` during `Reset`.
    unsafe {
        list.direct.with_state_unchecked(|state| state.reset(pipeline));
    }
    crate::pipeline::bound(pipeline);
    DIRECT_COM_LISTS.fetch_add(1, Relaxed);
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    DIRECT_COM_RESET_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    S_OK
}

extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

extern "system" fn topology(this: This, topology: u32) {
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| s.set_topology(host, topology));
}

extern "system" fn viewports(this: This, count: u32, viewports: *const D3D12_VIEWPORT) {
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| s.set_viewports(host, items(viewports, count)));
}

extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| s.set_scissors(host, items(rects, count)));
}

extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| {
        // SAFETY: the title passes four floats or null.
        s.set_blend_factor(host, unsafe { factor.as_ref() });
    });
}

extern "system" fn stencil_ref(this: This, reference: u32) {
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| s.set_stencil_ref(host, reference));
}

extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| s.set_depth_bounds(host, min, max));
}

extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    super::count_dispatch();
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| s.dispatch(host, x, y, z, 0));
}

extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    super::count_dispatch();
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| s.dispatch(host, x, y, z, flags));
}

extern "system" fn draw(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    super::count_draw();
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| {
        s.draw(host, vertices, instances, first, first_instance)
    });
}

extern "system" fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    super::count_draw();
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |host, s| {
        s.draw_indexed(host, indices, instances, first, base, first_instance)
    });
}

extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    super::count_draw();
    DIRECT_COM_TIER_A_CALLS.fetch_add(1, Relaxed);
    if y * z != 1 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
    }
    with_direct_state(this, |host, s| s.dispatch_mesh(host, x));
}

extern "system" fn dispatch_mesh_x(
    this: This,
    x: u32,
    _flags: u64,
    indirect: u64,
    _payload: u64,
) {
    super::count_draw();
    note_tier_a(this);
    if indirect != 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
        return;
    }
    with_direct_state(this, |host, s| s.dispatch_mesh(host, x));
}

// ============================================================================
// Tier-B & Tier-C Inline Direct-Thread Methods (0 Front::words, 0 State Mutex)
// ============================================================================

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| s.set_pipeline(pipeline));
}

extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| s.set_heaps(items(heaps, count)));
}

extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| s.set_table(true, slot, handle));
}

extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| s.set_table(false, slot, handle));
}

extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
}

extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
}

extern "system" fn compute_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| {
        s.set_constants(true, slot, items(values, count), offset)
    });
}

extern "system" fn graphics_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| {
        s.set_constants(false, slot, items(values, count), offset)
    });
}

extern "system" fn compute_view(this: This, slot: u32, address: u64) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| s.set_view(true, slot, address));
}

extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| s.set_view(false, slot, address));
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    // SAFETY: the title passes an index view or null.
    with_direct_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
}

extern "system" fn vertex_buffers(
    this: This,
    start: u32,
    count: u32,
    views: *const VertexView,
) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    with_direct_state(this, |_, s| {
        if views.is_null() {
            s.clear_vertex_buffers(start, count);
        } else {
            s.set_vertex_buffers(start, items(views, count));
        }
    });
}

extern "system" fn targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    DIRECT_COM_TIER_BC_CALLS.fetch_add(1, Relaxed);
    // SAFETY: the title passes a depth handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let n = count as usize;
    if one_range != 0 && count > 0 && !handles.is_null() {
        // SAFETY: the title passes the first handle of a contiguous 128B-stride range.
        let first = unsafe { *handles };
        if n <= 8 {
            let mut stack = [0u64; 8];
            for (i, slot) in stack[..n].iter_mut().enumerate() {
                *slot = first + 128 * i as u64;
            }
            with_direct_state(this, |host, s| s.set_targets(host, &stack[..n], depth));
        } else {
            let heap: Vec<u64> = (0..u64::from(count)).map(|i| first + 128 * i).collect();
            with_direct_state(this, |host, s| s.set_targets(host, &heap, depth));
        }
    } else {
        let slice = items(handles, count);
        with_direct_state(this, |host, s| s.set_targets(host, slice, depth));
    }
}

extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    note_tier_bc(this);
    super::copy_buffer_region(this, dst, dst_offset, src, src_offset, len);
}

#[allow(clippy::too_many_arguments)]
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    note_tier_bc(this);
    super::copy_texture_region(this, dst, x, y, z, src, source_box);
}

#[allow(clippy::too_many_arguments)]
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    flags: u32,
) {
    note_tier_bc(this);
    super::copy_texture_region_x(this, dst, x, y, z, src, source_box, flags);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    note_tier_bc(this);
    super::copy_resource(this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, flags: u32) {
    note_tier_bc(this);
    super::copy_resource_x(this, dst, src, flags);
}

extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, flags: u32) {
    note_tier_bc(this);
    super::copy_memory(this, dst, src, len, flags);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    note_tier_bc(this);
    super::resolve(this, dst, dst_sub, src, src_sub, format);
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    note_tier_bc(this);
    super::barrier(this, count, barriers)
}

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    note_tier_bc(this);
    super::barrier_groups(this, count, groups);
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    note_tier_bc(this);
    super::clear_rtv(this, handle, color, count, rects);
}

extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    note_tier_bc(this);
    super::clear_dsv(this, handle, flags, depth, stencil, count, rects);
}

extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    note_tier_bc(this);
    super::resolve_queries(this, heap, kind, first, count, buffer, offset);
}

extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    note_tier_bc(this);
    super::execute_indirect(this, signature, max, arguments, offset, count, count_offset);
}

extern "system" fn write32(this: This, address: u64, value: u32, flush: u32, flags: u32) {
    note_tier_bc(this);
    super::write32(this, address, value, flush, flags);
}

extern "system" fn write64(this: This, address: u64, value: u64, flush: u32, flags: u32) {
    note_tier_bc(this);
    super::write64(this, address, value, flush, flags);
}

extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    note_tier_bc(this);
    super::wait_value(this, address, comparison, reference);
}

extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    note_tier_bc(this);
    super::wait_value64(this, address, comparison, reference);
}

extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    note_tier_bc(this);
    super::sync(this, flags, control, address, size);
}

extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    note_tier_bc(this);
    super::allocate_upload(this, size, alignment)
}

// ============================================================================
// Direct-to-COM Vtable (`DIRECT_COM_FUNCTIONS` / `NEWER_DIRECT_COM_FUNCTIONS`)
// ============================================================================

/// All 50 base recording methods (slots in older layout; slots >= 59 shift +2
/// via `newer_slot` on newer Scarlett SDK builds).
const DIRECT_RECORDING_METHODS: [(usize, *const ()); 50] = [
    // Tier-A fast-forward (15 methods)
    (9, close as *const ()),
    (10, reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (68, depth_bounds as *const ()),
    (78, dispatch_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (137, reset_x as *const ()),
    // Tier-B / Tier-C inline direct-thread methods (35 base methods)
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
];

/// Newer-SDK-only recording methods (slots 146 and 148; slot 142 is `ignored_state`).
const DIRECT_NEWER_METHODS: [(usize, *const ()); 2] = [
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

/// Builds the 160-slot Direct-to-COM vtable, respecting `newer_slot` (+2 for slots >= 59)
/// and preserving every non-recording COM / no-op slot from [`super::list_table`].
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < DIRECT_RECORDING_METHODS.len() {
        let (slot, method) = DIRECT_RECORDING_METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut j = 0;
    while newer && j < DIRECT_NEWER_METHODS.len() {
        f[DIRECT_NEWER_METHODS[j].0] = DIRECT_NEWER_METHODS[j].1;
        j += 1;
    }
    f
}

/// Older-SDK Direct-to-COM vtable (`ID3D12GraphicsCommandList6`, 160 slots).
pub(super) static DIRECT_COM_FUNCTIONS: Table<160> = Table(table(false));
/// Newer Scarlett-SDK Direct-to-COM vtable (`+2` shift for slots `>= 59` + slots `142/146/148`).
pub(super) static NEWER_DIRECT_COM_FUNCTIONS: Table<160> = Table(table(true));

/// Test helper creating a Direct-to-COM `List` of any `kind` without needing
/// the global `VICTORY_DIRECT_COM` env var to be set at process startup.
#[cfg(test)]
pub(crate) fn test_direct_list(kind: u32) -> This {
    let mut list = std::ptr::null();
    let boxed = super::boxed_direct(kind, std::ptr::null());
    assert_eq!(
        object::hand_out(LIST, boxed, &LIST_IIDS[1], &LIST_IIDS, &mut list),
        S_OK
    );
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies `enabled()` defaults to `false` when `VICTORY_DIRECT_COM` is unset
    /// and validates `DirectMode::parse` / `eligible_kind` across all modes.
    #[test]
    fn enabled_defaults_false_and_mode_eligibility_matches_spec() {
        if std::env::var_os("VICTORY_DIRECT_COM").is_none() {
            assert!(!enabled(), "VICTORY_DIRECT_COM must default to false");
            assert!(!eligible_kind(KIND_DIRECT));
            assert!(!eligible_kind(KIND_COMPUTE));
            assert!(!eligible_kind(KIND_COPY));
        }

        assert_eq!(DirectMode::parse(None), DirectMode::Off);
        assert_eq!(DirectMode::parse(Some("")), DirectMode::Off);
        assert_eq!(DirectMode::parse(Some("0")), DirectMode::Off);
        assert_eq!(DirectMode::parse(Some("false")), DirectMode::Off);
        assert_eq!(DirectMode::parse(Some("1")), DirectMode::ComputeAndCopy);
        assert_eq!(DirectMode::parse(Some(" 1 ")), DirectMode::ComputeAndCopy);
        assert_eq!(DirectMode::parse(Some("all")), DirectMode::All);
        assert_eq!(DirectMode::parse(Some("ALL")), DirectMode::All);

        assert!(!DirectMode::Off.is_enabled());
        assert!(!DirectMode::Off.eligible_kind(KIND_COMPUTE));
        assert!(!DirectMode::Off.eligible_kind(KIND_COPY));

        assert!(DirectMode::ComputeAndCopy.is_enabled());
        assert!(!DirectMode::ComputeAndCopy.eligible_kind(KIND_DIRECT));
        assert!(!DirectMode::ComputeAndCopy.eligible_kind(KIND_BUNDLE));
        assert!(DirectMode::ComputeAndCopy.eligible_kind(KIND_COMPUTE));
        assert!(DirectMode::ComputeAndCopy.eligible_kind(KIND_COPY));

        assert!(DirectMode::All.is_enabled());
        assert!(DirectMode::All.eligible_kind(KIND_DIRECT));
        assert!(DirectMode::All.eligible_kind(KIND_BUNDLE));
        assert!(DirectMode::All.eligible_kind(KIND_COMPUTE));
        assert!(DirectMode::All.eligible_kind(KIND_COPY));
    }

    /// Strict 100% vtable slot coverage test matching `thin::tests::every_recording_method_is_written_down`:
    /// verifies every single active non-stub slot in `METHODS + MORE_METHODS + NEWER_METHODS`
    /// is populated in BOTH `DIRECT_COM_FUNCTIONS` (`newer=false`) and
    /// `NEWER_DIRECT_COM_FUNCTIONS` (`newer=true`, respecting `+2` shift for slots `>= 59`).
    #[test]
    fn direct_com_functions_covers_all_64_active_vtable_slots() {
        // Non-recording COM / no-op slots shared verbatim with `list_table`.
        const NON_RECORDING_BASE: [usize; 11] = [0, 2, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        const NON_RECORDING_NEWER: [usize; 1] = [142];

        // 1. Exact partition of `METHODS (52) + MORE_METHODS (9) = 61` base active slots.
        let direct_base: Vec<usize> = DIRECT_RECORDING_METHODS.iter().map(|m| m.0).collect();
        assert_eq!(
            METHODS.len() + MORE_METHODS.len() + NEWER_METHODS.len(),
            64,
            "expected 64 active Xbox ID3D12GraphicsCommandList6 vtable slots"
        );
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(
                direct_base.contains(slot) != NON_RECORDING_BASE.contains(slot),
                "base slot {slot} must be either in DIRECT_RECORDING_METHODS or NON_RECORDING_BASE"
            );
        }
        for &slot in &direct_base {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "direct slot {slot} is not present in METHODS + MORE_METHODS"
            );
        }
        // Check no duplicate slots in `DIRECT_RECORDING_METHODS`.
        let mut sorted = direct_base.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), direct_base.len(), "duplicate slot in DIRECT_RECORDING_METHODS");

        // 2. Exact partition of `NEWER_METHODS (3)`.
        let direct_newer: Vec<usize> = DIRECT_NEWER_METHODS.iter().map(|m| m.0).collect();
        for (slot, _) in NEWER_METHODS.iter() {
            assert!(
                direct_newer.contains(slot) != NON_RECORDING_NEWER.contains(slot),
                "newer slot {slot} must be either in DIRECT_NEWER_METHODS or NON_RECORDING_NEWER"
            );
        }

        // 3. Verify built tables (`newer=false` and `newer=true`) differ from the missing stub
        //    at EVERY single active slot and apply `newer_slot (+2 for >= 59)` identically to `list_table`.
        let missing = object::missing_table::<LIST, 160>();
        for newer in [false, true] {
            let direct_tbl = if newer {
                &NEWER_DIRECT_COM_FUNCTIONS.0
            } else {
                &DIRECT_COM_FUNCTIONS.0
            };
            let base_tbl = list_table(newer);

            // Check every base slot (52 + 9 = 61).
            for &(raw_slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
                let s = if newer { newer_slot(raw_slot) } else { raw_slot };
                assert_ne!(
                    direct_tbl[s], missing[s],
                    "newer={newer} slot {raw_slot} (mapped {s}) fell through to missing stub"
                );
                if direct_base.contains(&raw_slot) {
                    assert_ne!(
                        direct_tbl[s], base_tbl[s],
                        "newer={newer} recording slot {raw_slot} (mapped {s}) must override list_table with Direct-to-COM handler"
                    );
                } else {
                    assert_eq!(
                        direct_tbl[s], base_tbl[s],
                        "newer={newer} non-recording slot {raw_slot} (mapped {s}) must match list_table"
                    );
                }
            }

            // Check newer-only slots (3 slots: 142, 146, 148).
            if newer {
                for &(s, _) in NEWER_METHODS.iter() {
                    assert_ne!(
                        direct_tbl[s], missing[s],
                        "newer slot {s} fell through to missing stub"
                    );
                    if direct_newer.contains(&s) {
                        assert_ne!(
                            direct_tbl[s], base_tbl[s],
                            "newer recording slot {s} must override list_table"
                        );
                    } else {
                        assert_eq!(direct_tbl[s], base_tbl[s], "newer non-recording slot {s} must match list_table");
                    }
                }
            }

            // Verify critical `newer_slot` +2 shifted entries explicitly.
            if newer {
                assert_eq!(direct_tbl[61], execute_indirect as *const ()); // 59 -> 61 (0x1e8)
                assert_eq!(direct_tbl[62], copy_memory as *const ());      // 60 -> 62 (0x1f0)
                assert_eq!(direct_tbl[70], depth_bounds as *const ());     // 68 -> 70 (0x230)
                assert_eq!(direct_tbl[80], dispatch_x as *const ());       // 78 -> 80 (0x280)
                assert_eq!(direct_tbl[100], dispatch_mesh_x as *const ()); // 98 -> 100 (0x320)
                assert_eq!(direct_tbl[129], dispatch_mesh as *const ());   // 127 -> 129 (0x408)
                assert_eq!(direct_tbl[139], reset_x as *const ());         // 137 -> 139 (0x458)
                assert_eq!(direct_tbl[146], barrier_groups as *const ());  // 0x490
                assert_eq!(direct_tbl[148], allocate_upload as *const ()); // 0x4a0
            }
        }
    }

    /// Exercises Direct-to-COM `List` lifecycle (`boxed_direct`, `Reset`, Tier-A/Tier-BC
    /// recording, `Close`, `is_direct_com`, `take_direct_host`, telemetry counters, and
    /// cross-thread owner transfer after `Close`).
    #[test]
    fn direct_com_list_lifecycle_and_take_direct_host_work_without_thin() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, KIND_COMPUTE, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );

        let before = telemetry_snapshot();
        let mut list = null;
        let boxed = super::boxed_direct(KIND_COMPUTE, null);
        assert_eq!(
            object::hand_out(LIST, boxed, &LIST_IIDS[1], &LIST_IIDS, &mut list),
            S_OK
        );
        assert!(super::is_direct_com(list));

        // Verify vtable pointer is DIRECT_COM_FUNCTIONS / NEWER_DIRECT_COM_FUNCTIONS.
        // SAFETY: first field of `List` is `Object` whose first word is the vtable pointer.
        let vtbl = unsafe { *list.cast::<*const *const ()>() };
        assert!(
            vtbl == DIRECT_COM_FUNCTIONS.0.as_ptr() || vtbl == NEWER_DIRECT_COM_FUNCTIONS.0.as_ptr(),
            "Direct-to-COM list must use DIRECT_COM_FUNCTIONS vtable"
        );

        // D3D12 command lists start open: record -> Close -> Reset -> record -> Close.
        let reset_fn = crate::object::slot::<extern "system" fn(This, This, This) -> HRESULT>(list, 0x50);
        let close_fn = crate::object::slot::<extern "system" fn(This) -> HRESULT>(list, 0x48);
        let topo_fn = crate::object::slot::<extern "system" fn(This, u32)>(list, 0xa0);
        let ctable_fn = crate::object::slot::<extern "system" fn(This, u32, u64)>(list, 0x118);

        // Idempotent Close() + safe Reset() on an abandoned open list.
        assert_eq!(close_fn(list), S_OK);
        assert_eq!(reset_fn(list, allocator, null), S_OK);
        topo_fn(list, 4); // TRIANGLELIST (Tier A)
        ctable_fn(list, 0, 0); // SetComputeRootDescriptorTable (Tier B)
        // Reset while still open must auto-close cleanly without E_FAIL.
        assert_eq!(reset_fn(list, allocator, null), S_OK);
        assert_eq!(close_fn(list), S_OK);
        // Second Close() is cleanly idempotent.
        assert_eq!(close_fn(list), S_OK);

        // Verify ownership was cleanly released on Close so another thread can Reset+Close.
        let list_addr = list as usize;
        let alloc_addr = allocator as usize;
        std::thread::spawn(move || {
            let l = list_addr as This;
            let a = alloc_addr as This;
            let reset_fn = crate::object::slot::<extern "system" fn(This, This, This) -> HRESULT>(l, 0x50);
            let close_fn = crate::object::slot::<extern "system" fn(This) -> HRESULT>(l, 0x48);
            assert_eq!(reset_fn(l, a, std::ptr::null()), S_OK);
            assert_eq!(close_fn(l), S_OK);
        })
        .join()
        .expect("cross-thread Reset/Close after Close must succeed");

        // Detach host list directly with zero `Recording::wait()`.
        let detached = super::take_direct_host(list);
        if crate::host::host().is_some() {
            assert!(detached.is_some(), "take_direct_host must yield closed HostList when host GPU exists");
            // Second take before Reset returns None.
            assert!(super::take_direct_host(list).is_none());
            drop(detached);
        }

        let after = telemetry_snapshot();
        assert!(after.direct_com_lists >= before.direct_com_lists + 3);
        assert!(after.direct_com_tier_a_calls >= before.direct_com_tier_a_calls + 5);
        assert!(after.direct_com_tier_bc_calls >= before.direct_com_tier_bc_calls + 1);

        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// Exercises `VICTORY_DIRECT_COM=all` graphics (`KIND_DIRECT`) recording,
    /// `OMSetRenderTargets` edge cases (`one_range=1` with `count=0` non-null sentinel),
    /// cross-thread `detach_direct` of an unclosed list (`force_close_on_detach`),
    /// DXR `enqueue_build_rtas` / `enqueue_copy_rtas` + `ListRtasFlight` handoff and
    /// `Reset()` cancellation, and `wait_value` `cut_list` / `detach_parts` cleanup.
    #[test]
    fn direct_com_all_graphics_rtas_flight_and_detach_cleanup() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, KIND_DIRECT, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );

        let list = test_direct_list(KIND_DIRECT);
        assert!(super::is_direct_com(list));

        let close_fn = crate::object::slot::<extern "system" fn(This) -> HRESULT>(list, 0x48);
        let reset_fn = crate::object::slot::<extern "system" fn(This, This, This) -> HRESULT>(list, 0x50);
        let topo_fn = crate::object::slot::<extern "system" fn(This, u32)>(list, 0xa0);
        let vp_fn = crate::object::slot::<extern "system" fn(This, u32, *const D3D12_VIEWPORT)>(list, 0xa8);
        let sc_fn = crate::object::slot::<extern "system" fn(This, u32, *const RECT)>(list, 0xb0);
        let blend_fn = crate::object::slot::<extern "system" fn(This, *const [f32; 4])>(list, 0xb8);
        let stencil_fn = crate::object::slot::<extern "system" fn(This, u32)>(list, 0xc0);
        let ib_fn = crate::object::slot::<extern "system" fn(This, *const IndexView)>(list, 0x178);
        let vb_fn = crate::object::slot::<extern "system" fn(This, u32, u32, *const VertexView)>(list, 0x180);
        let om_rt_fn =
            crate::object::slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190);

        // 1. Graphics Tier-A / Tier-BC calls + `OMSetRenderTargets(0, dangling_non_null, one_range=1, null)`.
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1280.0,
            Height: 720.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let sc = RECT { left: 0, top: 0, right: 1280, bottom: 720 };
        let bf = [1.0f32, 0.5, 0.25, 1.0];
        topo_fn(list, 4);
        vp_fn(list, 1, &vp);
        sc_fn(list, 1, &sc);
        blend_fn(list, &bf);
        stencil_fn(list, 0xff);
        ib_fn(list, std::ptr::null());
        vb_fn(list, 0, 1, std::ptr::null());
        // Sentinel non-null pointer with count == 0 and one_range == 1 must never dereference!
        om_rt_fn(list, 0, 0x10usize as *const u64, 1, std::ptr::null());
        om_rt_fn(list, 0, std::ptr::null(), 0, std::ptr::null());

        // 2. Verify DXR RTAS IAT entrypoints route directly to `HostList` (never into `thin::Front::words`)
        //    and survive `Close` -> `detach_direct` cleanly.
        let hdr = crate::rtas::EncodedRtasBuildHeader {
            dest_va: 0,
            src_va: 0,
            scratch_va: 0,
            instance_descs_va: 0,
            kind: 1,
            flags: 0,
            num_descs: 0,
            geom_count: 0,
        };
        crate::list::thin::enqueue_build_rtas(list, &hdr, &[], false);
        crate::list::thin::enqueue_copy_rtas(list, 0, 0, 0);

        // 3. Cross-thread `detach_direct` on an UNCLOSED Direct-to-COM list must auto-close
        //    cleanly via `force_close_on_detach` without tripping same-thread `Close()` asserts.
        let list_addr = list as usize;
        let detached_count = std::thread::spawn(move || {
            let l = list_addr as This;
            let (taken, order) = super::detach_direct(&[l]);
            let n = taken.len();
            assert_eq!(order.len(), n);
            drop(taken);
            n
        })
        .join()
        .expect("cross-thread detach_direct of unclosed Direct-to-COM list must succeed");
        if crate::host::host().is_some() {
            assert_eq!(detached_count, 1);
        }

        // 4. Reset after detach re-acquires a fresh HostList and clears draw state cleanly.
        assert_eq!(reset_fn(list, allocator, null), S_OK);
        assert_eq!(reset_fn(std::ptr::null(), allocator, null), E_INVALIDARG);
        assert_eq!(reset_fn(list, std::ptr::null(), null), E_INVALIDARG);

        // 5. Exercise `ListRtasFlight` attachment + Reset() cancellation and `detach_direct` handoff.
        if let Some(hl) = super::host_list(list) {
            assert!(hl.take_rtas_flight().is_none());
            // Empty flight is ignored cleanly.
            hl.append_rtas_flight(crate::rtas::ListRtasFlight::default());
            assert!(hl.take_rtas_flight().is_none());
        }

        // 6. Exercise `wait_value` (`cut_list`) on a Direct-to-COM list + `detach_parts`.
        let mem_val: u64 = 0;
        let wait_slot = if crate::device::newer() { 73 * 8 } else { 71 * 8 };
        let wait_fn = crate::object::slot::<extern "system" fn(This, u64, u32, u64)>(list, wait_slot);
        wait_fn(list, (&raw const mem_val) as u64, 7, 1);
        assert_eq!(close_fn(list), S_OK);
        if crate::queue::cuts() && crate::host::host().is_some() {
            assert!(super::cut_list(list), "Direct-to-COM list with wait_value must report cut_list=true");
            let parts = super::detach_parts(&[list]);
            assert_eq!(parts.len(), 1);
            assert_eq!(parts[0].0.len(), 1, "expected 1 ValueWait gating the Direct-to-COM part");
            assert_eq!(parts[0].1.len(), 1);
            assert_eq!(parts[0].2, [0]);
            drop(parts);
            assert!(!super::cut_list(list), "detach_parts must clear cut_list state");
        }

        // 7. Reset + Close + Release cleanly.
        assert_eq!(reset_fn(list, allocator, null), S_OK);
        assert_eq!(close_fn(list), S_OK);
        let release = |o: This| crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }
}
