//! Real host GPU occlusion queries (`VICTORY_REAL_OCCLUSION_QUERIES=0` disables):
//! backs console `D3D12_QUERY_HEAP_TYPE_OCCLUSION` heaps with real host
//! `ID3D12QueryHeap` objects and records real `BeginQuery` / `EndQuery` /
//! `ResolveQueryData` on `DIRECT` command lists, landing the GPU's measured
//! `u64` sample counts into title memory when each submission completes
//! instead of writing the hardcoded `1 << 20` fallback.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

/// Whether real host occlusion queries are enabled (on by default;
/// `VICTORY_REAL_OCCLUSION_QUERIES=0` restores the `1 << 20` fallback).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_REAL_OCCLUSION_QUERIES").is_none_or(|v| v != "0");
        if on {
            tracing::info!(
                "real host occlusion queries enabled (VICTORY_REAL_OCCLUSION_QUERIES=0 to disable)"
            );
        }
        on
    })
}

static HEAPS_CREATED: AtomicU64 = AtomicU64::new(0);
static BEGUN: AtomicU64 = AtomicU64::new(0);
static ENDED: AtomicU64 = AtomicU64::new(0);
static UNCLOSED_AUTO: AtomicU64 = AtomicU64::new(0);
static UNMATCHED_END: AtomicU64 = AtomicU64::new(0);
static RESOLVED_CALLS: AtomicU64 = AtomicU64::new(0);
static RESOLVED_QUERIES: AtomicU64 = AtomicU64::new(0);
static RESOLVED_ZERO: AtomicU64 = AtomicU64::new(0);
static RESOLVED_NONZERO: AtomicU64 = AtomicU64::new(0);
static MAX_SAMPLES: AtomicU64 = AtomicU64::new(0);
static POOL_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_MISSES: AtomicU64 = AtomicU64::new(0);
static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
pub(crate) struct SendHeap(pub(crate) ID3D12QueryHeap);
#[cfg(windows)]
// SAFETY: D3D12 query heaps are free-threaded COM objects.
unsafe impl Send for SendHeap {}
#[cfg(windows)]
// SAFETY: D3D12 query heaps are free-threaded COM objects.
unsafe impl Sync for SendHeap {}

#[cfg(windows)]
struct SendBuf(ID3D12Resource, u64);
#[cfg(windows)]
// SAFETY: D3D12 resources are free-threaded COM objects.
unsafe impl Send for SendBuf {}

#[cfg(windows)]
static ACTIVE: OnceLock<Mutex<HashMap<usize, (SendHeap, u32)>>> = OnceLock::new();

#[cfg(windows)]
fn active() -> &'static Mutex<HashMap<usize, (SendHeap, u32)>> {
    ACTIVE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(windows)]
const MAX_POOLED: usize = 64;

#[cfg(windows)]
static POOL: OnceLock<Mutex<Vec<SendBuf>>> = OnceLock::new();

#[cfg(windows)]
fn pool() -> &'static Mutex<Vec<SendBuf>> {
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

fn readback_cap(bytes: u64) -> u64 {
    bytes.max(256).next_multiple_of(4096)
}

#[cfg(windows)]
fn take_readback(bytes: u64) -> Option<(ID3D12Resource, u64)> {
    let want = readback_cap(bytes);
    {
        let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = p.iter().position(|b| b.1 >= want && b.1 <= want * 4) {
            let b = p.swap_remove(pos);
            POOL_HITS.fetch_add(1, Relaxed);
            return Some((b.0, b.1));
        }
    }
    let host = crate::host::host()?;
    let buf = host.read_back_buffer(want)?;
    crate::host::name(&buf, || format!("occlusion query readback {want:#x}"));
    POOL_MISSES.fetch_add(1, Relaxed);
    Some((buf, want))
}

#[cfg(windows)]
fn return_readback(buf: ID3D12Resource, cap: u64) {
    let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
    if p.len() < MAX_POOLED {
        p.push(SendBuf(buf, cap));
    }
}

/// Creates a host `D3D12_QUERY_HEAP_TYPE_OCCLUSION` heap when enabled and
/// `kind == 0` (occlusion).
#[cfg(windows)]
pub(crate) fn create_heap(kind: u32, count: u32) -> Option<SendHeap> {
    if !on() || kind != 0 || count == 0 {
        return None;
    }
    let host = crate::host::host()?;
    let desc = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        Count: count,
        NodeMask: 0,
    };
    let mut out: Option<ID3D12QueryHeap> = None;
    // SAFETY: valid device and desc.
    let hr = unsafe { host.device.CreateQueryHeap(&desc, &mut out) };
    if let (Ok(()), Some(heap)) = (&hr, out) {
        HEAPS_CREATED.fetch_add(1, Relaxed);
        Some(SendHeap(heap))
    } else {
        tracing::warn!(count, ?hr, "query_real: CreateQueryHeap(OCCLUSION) failed");
        None
    }
}

/// Records `BeginQuery(OCCLUSION)` on a `DIRECT` command list when enabled.
#[cfg(windows)]
pub(crate) fn begin(
    list: &crate::host::HostList,
    list_kind: u32,
    heap: crate::object::This,
    kind: u32,
    index: u32,
) {
    if !on() || kind != 0 || list_kind != 0 {
        return;
    }
    let Some((host_heap, count)) = crate::query::host_occlusion_heap(heap) else {
        return;
    };
    if index >= count {
        return;
    }
    list.keep(&host_heap);
    list.list.flush_if_needed();
    let key = std::ptr::from_ref(list) as usize;
    let prev = {
        let mut map = active().lock().unwrap_or_else(|e| e.into_inner());
        map.insert(key, (SendHeap(host_heap.clone()), index))
    };
    if let Some((old_heap, old_idx)) = prev {
        UNCLOSED_AUTO.fetch_add(1, Relaxed);
        // SAFETY: open direct list and live query heap.
        unsafe {
            list.list
                .raw()
                .EndQuery(&old_heap.0, D3D12_QUERY_TYPE_OCCLUSION, old_idx);
        }
    }
    // SAFETY: open direct list, valid occlusion heap and in-bounds index.
    unsafe {
        list.list
            .raw()
            .BeginQuery(&host_heap, D3D12_QUERY_TYPE_OCCLUSION, index);
    }
    BEGUN.fetch_add(1, Relaxed);
}

/// Records `EndQuery(OCCLUSION)` on a `DIRECT` command list when enabled.
#[cfg(windows)]
pub(crate) fn end(
    list: &crate::host::HostList,
    list_kind: u32,
    heap: crate::object::This,
    kind: u32,
    index: u32,
) {
    if !on() || kind != 0 || list_kind != 0 {
        return;
    }
    let Some((host_heap, count)) = crate::query::host_occlusion_heap(heap) else {
        return;
    };
    if index >= count {
        return;
    }
    let key = std::ptr::from_ref(list) as usize;
    let matched = {
        use windows::core::Interface;
        let want_raw = host_heap.as_raw();
        let mut map = active().lock().unwrap_or_else(|e| e.into_inner());
        match map.get(&key) {
            Some((open_heap, idx)) if *idx == index && open_heap.0.as_raw() == want_raw => {
                map.remove(&key);
                true
            }
            _ => false,
        }
    };
    if !matched {
        UNMATCHED_END.fetch_add(1, Relaxed);
        return;
    }
    list.list.flush_if_needed();
    // SAFETY: matched an open BeginQuery on this list.
    unsafe {
        list.list
            .raw()
            .EndQuery(&host_heap, D3D12_QUERY_TYPE_OCCLUSION, index);
    }
    ENDED.fetch_add(1, Relaxed);
}

/// Ensures no occlusion query remains open on `list` before `Close()` / list cut.
#[cfg(windows)]
pub(crate) fn before_close(list: &crate::host::HostList) {
    if !on() {
        return;
    }
    let key = std::ptr::from_ref(list) as usize;
    let leftover = active()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
    if let Some((old_heap, old_idx)) = leftover {
        UNCLOSED_AUTO.fetch_add(1, Relaxed);
        list.list.flush_if_needed();
        // SAFETY: still-open list closing now.
        unsafe {
            list.list
                .raw()
                .EndQuery(&old_heap.0, D3D12_QUERY_TYPE_OCCLUSION, old_idx);
        }
    }
}

/// Resolves `count` occlusion queries via the host GPU into a pooled readback
/// buffer and lands the exact `u64` sample counts into `dst` when `list`
/// finishes on the GPU. Returns `true` if handled.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve(
    list: &crate::host::HostList,
    list_kind: u32,
    heap: crate::object::This,
    kind: u32,
    first: u32,
    count: u32,
    dst: *mut u8,
) -> bool {
    if !on() || kind != 0 || list_kind != 0 || count == 0 || dst.is_null() {
        return false;
    }
    let Some((host_heap, heap_count)) = crate::query::host_occlusion_heap(heap) else {
        return false;
    };
    if first.saturating_add(count) > heap_count {
        return false;
    }
    let bytes = usize::try_from(u64::from(count) * 8).ok().unwrap_or(0);
    if bytes == 0 {
        return false;
    }
    // Guard against D3D12 ResolveQueryData while a query in the target range is still open.
    {
        use windows::core::Interface;
        let key = std::ptr::from_ref(list) as usize;
        let want_raw = host_heap.as_raw();
        let open_in_range = {
            let mut map = active().lock().unwrap_or_else(|e| e.into_inner());
            match map.get(&key) {
                Some((open_heap, idx))
                    if open_heap.0.as_raw() == want_raw
                        && *idx >= first
                        && *idx < first.saturating_add(count) =>
                {
                    map.remove(&key)
                }
                _ => None,
            }
        };
        if let Some((old_heap, old_idx)) = open_in_range {
            UNCLOSED_AUTO.fetch_add(1, Relaxed);
            list.list.flush_if_needed();
            // SAFETY: open direct list and live query heap.
            unsafe {
                list.list
                    .raw()
                    .EndQuery(&old_heap.0, D3D12_QUERY_TYPE_OCCLUSION, old_idx);
            }
        }
    }
    let Some((rb, cap)) = take_readback(bytes as u64) else {
        return false;
    };
    list.keep(&host_heap);
    list.keep(&rb);
    list.list.flush_if_needed();
    // SAFETY: open direct list, live query heap, readback buffer >= bytes.
    unsafe {
        list.list
            .raw()
            .ResolveQueryData(&host_heap, D3D12_QUERY_TYPE_OCCLUSION, first, count, &rb, 0);
    }
    RESOLVED_CALLS.fetch_add(1, Relaxed);
    let dst_addr = dst as usize;
    let holder = Mutex::new(Some(SendBuf(rb, cap)));
    list.defer_after(dst_addr, bytes, move || {
        let Some(SendBuf(buf, cap)) = holder.lock().unwrap_or_else(|e| e.into_inner()).take()
        else {
            return;
        };
        let mut ptr = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: bytes,
        };
        // SAFETY: list has finished on the GPU; readback buffer holds `bytes` of u64 counts.
        unsafe {
            if buf.Map(0, Some(&range), Some(&mut ptr)).is_ok() && !ptr.is_null() {
                let src = std::slice::from_raw_parts(ptr.cast::<u64>(), count as usize);
                let mut zero = 0u64;
                let mut nonzero = 0u64;
                let mut hi = 0u64;
                for &v in src {
                    if v == 0 {
                        zero += 1;
                    } else {
                        nonzero += 1;
                        if v > hi {
                            hi = v;
                        }
                    }
                }
                std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), dst_addr as *mut u8, bytes);
                let empty = D3D12_RANGE { Begin: 0, End: 0 };
                buf.Unmap(0, Some(&empty));
                RESOLVED_QUERIES.fetch_add(u64::from(count), Relaxed);
                RESOLVED_ZERO.fetch_add(zero, Relaxed);
                RESOLVED_NONZERO.fetch_add(nonzero, Relaxed);
                MAX_SAMPLES.fetch_max(hi, Relaxed);
                log_if_due();
            }
        }
        return_readback(buf, cap);
    });
    true
}

#[cfg(windows)]
fn log_if_due() {
    let now = crate::host::coarse_ms();
    let prev = LAST_LOG_MS.load(Relaxed);
    if now.saturating_sub(prev) < 5_000 {
        return;
    }
    if LAST_LOG_MS
        .compare_exchange(prev, now, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let q = RESOLVED_QUERIES.load(Relaxed);
    if q == 0 {
        return;
    }
    let z = RESOLVED_ZERO.load(Relaxed);
    let nz = RESOLVED_NONZERO.load(Relaxed);
    let pct_occluded = 100.0 * z as f64 / q as f64;
    tracing::info!(
        "real occlusion queries: heaps={} begun={} ended={} unclosed={} unmatched={} resolves={} queries={} occluded={} ({pct_occluded:.1}%) visible={} max_samples={} pool(hits={} misses={})",
        HEAPS_CREATED.load(Relaxed),
        BEGUN.load(Relaxed),
        ENDED.load(Relaxed),
        UNCLOSED_AUTO.load(Relaxed),
        UNMATCHED_END.load(Relaxed),
        RESOLVED_CALLS.load(Relaxed),
        q,
        z,
        nz,
        MAX_SAMPLES.load(Relaxed),
        POOL_HITS.load(Relaxed),
        POOL_MISSES.load(Relaxed),
    );
}
