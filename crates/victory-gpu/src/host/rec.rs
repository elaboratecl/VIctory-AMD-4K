//! A host list's D3D12 list, with barrier calls joined
//! (`VICTORY_JOIN_BARRIERS=1`; off by default; A/B-able with
//! `VICTORY_AB=<s>,VICTORY_JOIN_BARRIERS`).
//!
//! The state changes the host asks for (`crate::list::ensure_state`, the
//! aliasing before a texture's first upload) and the title's own barriers
//! wait here instead of going to the list at once; they go, in the order
//! they were asked for, in one call, at the next use of the list for
//! anything else. Every use goes through [`Rec`]'s `Deref`, so nothing is
//! recorded before a barrier asked for earlier. In a replay of capture
//! replay5 joining the calls that had no work between them saved 2.4 ms of
//! 79.5 (2,490 calls joined, 1,619 of them a texture's state change after
//! its upload followed by the next texture's aliasing).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// Whether the host device supports D3D12 Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`).
fn enhanced_supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        let Some(host) = crate::host::host() else {
            return false;
        };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its exact size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    })
}

/// Whether barriers are held now (`VICTORY_JOIN_BARRIERS=1`, or its phase
/// of `VICTORY_AB`).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_BARRIERS").is_some_and(|v| v == "1"))
}

/// Barriers held. Their resources are borrowed: the list's states hold the
/// textures (`HostList::transition`), and the title's barriers name what
/// the title keeps alive until the list has run.
struct Held {
    legacy: Vec<D3D12_RESOURCE_BARRIER>,
    global: Option<[u32; 4]>,
}

// SAFETY: borrowed interface pointers of free-threaded objects.
unsafe impl Send for Held {}

/// Since the last frame-rate line: barrier calls asked for while held, and
/// calls made of them.
pub(crate) static STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    list7: Option<ID3D12GraphicsCommandList7>,
    any: AtomicBool,
    held: Mutex<Held>,
    /// Last Enhanced Global Barrier masks `[sync_before, sync_after, access_before, access_after]`
    /// queued or emitted on this list (lock-free diagnostic for `Close()` failure reports).
    last_gb: [std::sync::atomic::AtomicU32; 4],
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        let list7 = list.cast::<ID3D12GraphicsCommandList7>().ok();
        Self {
            list,
            list7,
            any: AtomicBool::new(false),
            held: Mutex::new(Held {
                legacy: Vec::new(),
                global: None,
            }),
            last_gb: [const { std::sync::atomic::AtomicU32::new(0) }; 4],
        }
    }

    /// Discards any held barriers without flushing them to the underlying command list
    /// (used on `HostList::reset` and `HostList::close` error recovery).
    pub(crate) fn clear_held(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.legacy.clear();
        held.global = None;
        self.any.store(false, Relaxed);
        for slot in &self.last_gb {
            slot.store(0, Relaxed);
        }
    }

    /// Returns the last Enhanced Global Barrier masks recorded on this list.
    pub(crate) fn last_global(&self) -> [u32; 4] {
        [
            self.last_gb[0].load(Relaxed),
            self.last_gb[1].load(Relaxed),
            self.last_gb[2].load(Relaxed),
            self.last_gb[3].load(Relaxed),
        ]
    }

    /// Returns `(pending_legacy_barriers, has_pending_global_barrier)`.
    pub(crate) fn held_counts(&self) -> (usize, bool) {
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        (held.legacy.len(), held.global.is_some())
    }

    /// Raw command list handle WITHOUT flushing pending barriers.
    /// ONLY use for pure state-setting calls (`SetPipelineState`, `Set*Root*`,
    /// `IASet*`, `OMSet*`, `RSSet*`, `SetDescriptorHeaps`, `SetMarker`) that do
    /// not read or write GPU memory. Every GPU execution call (`Draw*`,
    /// `Dispatch*`, `ExecuteIndirect`, `Copy*`, `Clear*`, `Resolve*`, `Close`)
    /// MUST go through `Deref` or call [`Rec::flush_if_needed`] first.
    #[inline]
    pub(crate) fn raw(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// Flushes any held legacy/enhanced barriers if present (used before direct
    /// `ID3D12GraphicsCommandList6::DispatchMesh` calls that bypass `Deref`).
    #[inline]
    pub(crate) fn flush_if_needed(&self) {
        if self.any.load(Relaxed) {
            self.flush();
        }
    }

    /// Emits (or holds and OR-merges when `VICTORY_JOIN_BARRIERS=1`) a scoped
    /// D3D12 Enhanced Global Barrier via `ID3D12GraphicsCommandList7::Barrier`.
    /// Returns `false` if Enhanced Barriers are unavailable on this device/list.
    ///
    /// # Safety
    /// An open DIRECT command list and valid D3D12 Enhanced Barrier sync/access masks.
    pub(crate) unsafe fn global_barrier(
        &self,
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    ) -> bool {
        if !enhanced_supported() {
            return false;
        }
        let Some(list7) = self.list7.as_ref() else {
            return false;
        };
        self.last_gb[0].store(sync_before, Relaxed);
        self.last_gb[1].store(sync_after, Relaxed);
        self.last_gb[2].store(access_before, Relaxed);
        self.last_gb[3].store(access_after, Relaxed);
        if !on() {
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: open DIRECT list and valid Enhanced Barrier masks.
            unsafe { emit_global(list7, [sync_before, sync_after, access_before, access_after]) };
            return true;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        STATS[0].fetch_add(1, Relaxed);
        let merged = match held.global {
            Some([sb, sa, ab, aa]) => [sb | sync_before, sa | sync_after, ab | access_before, aa | access_after],
            None => [sync_before, sync_after, access_before, access_after],
        };
        held.global = Some(merged);
        self.last_gb[0].store(merged[0], Relaxed);
        self.last_gb[1].store(merged[1], Relaxed);
        self.last_gb[2].store(merged[2], Relaxed);
        self.last_gb[3].store(merged[3], Relaxed);
        self.any.store(true, Relaxed);
        true
    }

    /// Records `barriers` now, or holds them for the next use of the list.
    ///
    /// # Safety
    /// As `ResourceBarrier`'s: an open list, live resources.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        if !on() {
            // (What was held while it was on goes first.)
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: the caller's.
            unsafe { self.list.ResourceBarrier(barriers) };
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        // Preserve exact ordering if an Enhanced Global Barrier was queued ahead
        // of these legacy barriers (flush what came before first).
        if held.global.is_some() {
            // SAFETY: as in `flush`.
            unsafe { self.flush_locked(&mut held) };
        }
        // Coalesce transitions (`A->B` + `B->C` -> `A->C`, cancel `A->B->A`,
        // drop no-ops `A->A`) and deduplicate global/per-resource UAV barriers
        // (flushing before any non-collapsible same-resource conflict).
        coalesce_barriers(&mut held.legacy, barriers, |queued| {
            if !queued.is_empty() {
                // SAFETY: queued barriers are in order on this open list.
                unsafe { self.list.ResourceBarrier(queued) };
                queued.clear();
                STATS[1].fetch_add(1, Relaxed);
            }
        });
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(!held.legacy.is_empty() || held.global.is_some(), Relaxed);
    }

    /// Flushes `held` while `self.held` is locked.
    unsafe fn flush_locked(&self, held: &mut Held) {
        if !held.legacy.is_empty() {
            // SAFETY: the barriers were asked for on this open list, in order;
            // their resources are alive (`Held`).
            unsafe { self.list.ResourceBarrier(&held.legacy) };
            held.legacy.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        if let Some(g) = held.global.take()
            && let Some(list7) = self.list7.as_ref()
        {
            // SAFETY: open DIRECT list and valid coalesced Enhanced Barrier masks.
            unsafe { emit_global(list7, g) };
            STATS[1].fetch_add(1, Relaxed);
        }
    }

    /// What is held goes to the list, in one call.
    fn flush(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        if held.legacy.is_empty() && held.global.is_none() {
            return;
        }
        // SAFETY: open list, live resources.
        unsafe { self.flush_locked(&mut held) };
    }
}

unsafe fn emit_global(list7: &ID3D12GraphicsCommandList7, [sb, sa, ab, aa]: [u32; 4]) {
    let barrier = [D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
        SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
        AccessBefore: D3D12_BARRIER_ACCESS(ab as i32),
        AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
    }];
    // SAFETY: open DIRECT list, `barrier` lives through the call.
    unsafe {
        list7.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: barrier.as_ptr(),
            },
        }]);
    }
}

/// Coalesces incoming `barriers` into `held` when no GPU work separates them:
/// - Drops no-op transitions (`StateBefore == StateAfter`).
/// - Collapses non-split `A -> B` + `B -> C` on the same `(resource, subresource)`
///   into `A -> C` in place, and cancels `A -> B -> A` completely.
/// - Deduplicates global and per-resource UAV barriers (global subsumes per-resource).
/// - Calls `flush(held)` before pushing any non-collapsible conflict on the same resource.
fn coalesce_barriers(
    held: &mut Vec<D3D12_RESOURCE_BARRIER>,
    barriers: &[D3D12_RESOURCE_BARRIER],
    mut flush: impl FnMut(&mut Vec<D3D12_RESOURCE_BARRIER>),
) {
    for b in barriers {
        match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                // SAFETY: `Type == UAV` selects the `UAV` union arm; borrowed pointer read only.
                let target = unsafe {
                    b.Anonymous
                        .UAV
                        .pResource
                        .as_ref()
                        .map(|r| windows::core::Interface::as_raw(r) as usize)
                };
                let redundant = held.iter().any(|h| {
                    h.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV && {
                        // SAFETY: `h.Type == UAV`.
                        let ht = unsafe {
                            h.Anonymous
                                .UAV
                                .pResource
                                .as_ref()
                                .map(|r| windows::core::Interface::as_raw(r) as usize)
                        };
                        ht.is_none() || ht == target
                    }
                });
                if redundant {
                    continue;
                }
                if target.is_none() {
                    // Incoming global UAV subsumes any earlier per-resource UAVs in `held`.
                    held.retain(|h| h.Type != D3D12_RESOURCE_BARRIER_TYPE_UAV);
                }
                // SAFETY: plain copy of borrowed barrier description (`ManuallyDrop`).
                held.push(unsafe { std::ptr::read(b) });
            }
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                // SAFETY: `Type == TRANSITION` selects the `Transition` union arm.
                let (res, sub, before, after) = unsafe {
                    let t = &b.Anonymous.Transition;
                    let r = t
                        .pResource
                        .as_ref()
                        .map(|r| windows::core::Interface::as_raw(r) as usize);
                    (r, t.Subresource, t.StateBefore, t.StateAfter)
                };
                if before == after {
                    continue;
                }
                if let Some(r) = res
                    && let Some(idx) = held.iter().rposition(|h| named(h) == Some(r))
                {
                    if held[idx].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
                        && held[idx].Flags == D3D12_RESOURCE_BARRIER_FLAG_NONE
                        && b.Flags == D3D12_RESOURCE_BARRIER_FLAG_NONE
                    {
                        // SAFETY: `held[idx].Type == TRANSITION`.
                        let (h_sub, h_before, h_after) = unsafe {
                            let t = &held[idx].Anonymous.Transition;
                            (t.Subresource, t.StateBefore, t.StateAfter)
                        };
                        if h_sub == sub && h_after == before {
                            if h_before == after {
                                // `A -> B -> A` with no commands in between: cancel completely.
                                held.remove(idx);
                            } else {
                                // Collapse `A -> B` + `B -> C` into `A -> C` in place.
                                // SAFETY: `held[idx].Type == TRANSITION`.
                                unsafe {
                                    (*held[idx].Anonymous.Transition).StateAfter = after;
                                }
                            }
                            continue;
                        }
                    }
                    flush(held);
                }
                // SAFETY: plain copy of borrowed barrier description (`ManuallyDrop`).
                held.push(unsafe { std::ptr::read(b) });
            }
            _ => {
                if let Some(r) = named(b)
                    && held.iter().any(|h| named(h) == Some(r))
                {
                    flush(held);
                }
                // SAFETY: plain copy of borrowed barrier description (`ManuallyDrop`).
                held.push(unsafe { std::ptr::read(b) });
            }
        }
    }
}

/// The resource a state change or aliasing names (its interface pointer).
fn named(b: &D3D12_RESOURCE_BARRIER) -> Option<usize> {
    // SAFETY: the union's member is the one `Type` says; a pointer read.
    unsafe {
        let p: Option<&ID3D12Resource> = match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => b.Anonymous.Transition.pResource.as_ref(),
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => b.Anonymous.Aliasing.pResourceAfter.as_ref(),
            _ => None,
        };
        p.map(|r| windows::core::Interface::as_raw(r) as usize)
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    /// The list, with what is held recorded first.
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        &self.list
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if asked > 0.0 {
        tracing::info!(
            "barrier calls per frame (VICTORY_JOIN_BARRIERS): {asked:.0} asked for, {made:.0} made of them"
        );
    }
}
