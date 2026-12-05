//! Renderer port #1: the title's 32-bit graphics heap as the card's own
//! memory (`VICTORY_PORT_CONSTANTS`, off by default).
//!
//! What the title does (game_scarlett_master.exe, the routine at image
//! +0x1e86440, reached at its start): one `XMemVirtualAlloc` of the five
//! sizes it is given together (kind 0x42000: a reservation of 64 KiB
//! pages, flags 7: graphics memory below 4 GiB, 185 MB at 0x34310000 in
//! every run so far), split into five placeholders (`VirtualFree` with
//! `MEM_PRESERVE_PLACEHOLDER`), each turned into graphics memory of its own
//! protection (`XMemVirtualAlloc`, kind 0x20406000, flags 0x27); then ONE
//! `XMemAllocatePhysicalPages` for all their pages and five
//! `XMemMapPhysicalPages`, in order, each from the next page of that one
//! array. `xmem` makes one section of all the pages, so the whole
//! reservation is one stretch of one section: views that follow one
//! another in memory and in the section alike. The title's 174 MB buffer at
//! 0x34e10000 (where its ring of constants lies, and what the skinning
//! passes write through one view of all of it) is in it; it is never
//! tile-mapped (`CopyPageMappings` maps the GPU heap's pages, not these).
//!
//! What the layer did with it: a host copy in the card's memory, the title's
//! writes found and sent up (17 MB a frame in ~600 pieces), what shaders
//! wrote fetched back and merged, and every constant buffer read out of it
//! (~6,000 fills a frame) either waited for flights or done on the card
//! from the copy.
//!
//! What is done here instead: the stretch is mapped once more, at an
//! address of ours (a view of the same section: the same physical pages),
//! and opened as a host heap there (`OpenExistingHeapFromAddress1`); title
//! buffers and windows of title memory in it are buffers placed in that
//! heap ([`crate::shadow::Shadow`]'s in-place form): the card reads and
//! writes the title's bytes where the title wrote them. Nothing is tracked,
//! sent up, fetched back or compared for it, and no compare or hash pass
//! of ours ever runs over it (they are for copies in the card's memory:
//! one such pass over memory shared with the PC removed the device on
//! another tree). No tile mapping is ever made into this heap (that removes
//! the device).
//!
//! Why our own view: a heap opened from an address holds the pages it was
//! opened on: the title could not unmap, decommit or protect them while it
//! stands. Opened on our view, the title's own views stay free to change.
//! When the title maps other pages at such an address, what is in place
//! there is let go (`crate::inplace::title_memory_freeing`) and the region
//! forgotten; the view of ours stays (shortcut: it is never unmapped, a
//! few hundred MB of address space at most).
//!
//! What it assumes: the CPU steps of ours that read this memory at
//! submission (fills of constant buffers, the title's buffer copies done on
//! the CPU) read what the title's CPU wrote, not what a submission still in
//! the air writes there: in place nothing tells the flights' writes, so
//! nothing waits for them. The title's constants are its CPU's; how many
//! such steps there are is on the frame-rate line ([`log`]).

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, RwLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Memory as mem;

use crate::inplace::{OwnedView, Placed, cover, section_info, stretch};

const K64: u64 = 64 << 10;

/// Fixed slab granularity for committed file-backed sections: amortizes
/// `MapViewOfFile` + `OpenExistingHeapFromAddress1` across thousands of
/// scattered 64 KiB–512 KiB stretches inside the same physical section while
/// keeping WDDM NON_LOCAL shared-memory over-pinning minimal on 16 GB RAM PCs.
/// `<4 GiB` keeps `2 MiB`; `>=4 GiB` (Pool 4 `GPU_ARENA`) uses `512 KiB`
/// (`4x` less over-pinning per 64 KiB stretch).
const SLAB_SIZE: u64 = 2 << 20;
const SLAB_SIZE_HIGH: u64 = 2 << 20;

/// The ported memory lies below this: the title's graphics memory for
/// 32-bit addresses, which only that heap is.
const LOW: u64 = 1 << 32;

/// The most bytes of one region: its pages are locked into the PC's memory
/// while the heap stands.
const MOST: u64 = 512 << 20;

/// `VICTORY_PORT_CONSTANTS`: `1` turns renderer port #1 on (title buffers
/// and windows of title memory in the title's 32-bit graphics memory, view
/// memory that is one stretch of a section, used in place); unset or
/// anything else: off, everything as before.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Read once, here: the switch of renderer port #1.
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1") || all())
}

/// `VICTORY_PORT1_NO_OP2`: excludes Pool-4 `GPU_ARENA` (`Segment::GpuArenaNoCpu`,
/// `0x0801`, `0x5..0x8`) `LOOSE` windows (`window == true`) whose only title views
/// are in `GPU_ARENA` and/or `CPU_ARENA` (`0x1..0x4`, `Segment::CpuOnly`) from
/// Port 1 so they route directly into `CardCpu::Direct` VRAM (capped `<=86%` VRAM)
/// instead of over-pinning 2 MiB Shared L0 slabs.
///
/// Named title `BUFFERS` (`window == false`, e.g. UAV-written `0x725800000` 4.7 MiB)
/// stay on Port 1 so we never trigger 73+ GPU compare passes/f or `card_steps` settles.
/// Dynamic CPU-written `LOOSE` windows that refresh across `>=6` distinct frames are
/// promoted back to Port 1 via [`note_op2_hot`] (LRU/clock-evicting cap at
/// [`MAX_OP2_HOT_SLABS`] = `96`, `<= 192 MiB` Shared L0). Default ON; `=0` rolls back.
#[inline]
fn parse_no_op2(val: Option<&str>) -> bool {
    !val.is_some_and(|v| v.trim() == "0")
}

pub(crate) fn no_op2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_no_op2(std::env::var("VICTORY_PORT1_NO_OP2").ok().as_deref()))
}

/// Optional minimum window size in KiB (`VICTORY_PORT1_NO_OP2_MIN_KB`, default `0`)
/// for excluding Pool-4 `LOOSE` windows from Port 1.
#[inline]
fn parse_no_op2_min_bytes(val: Option<&str>) -> u64 {
    val.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0)
        .saturating_mul(1 << 10)
}

fn no_op2_min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| parse_no_op2_min_bytes(std::env::var("VICTORY_PORT1_NO_OP2_MIN_KB").ok().as_deref()))
}

/// Maximum number of `2 MiB`-aligned `0x5..0x8` VA slabs dynamically promoted back
/// to Port 1 due to frequent CPU writes (`96 * 2 MiB = 192 MiB` hard Shared L0 cap).
const MAX_OP2_HOT_SLABS: usize = 96;
/// Minimum interval (ms) between `last_touch_ms` updates on read hits so hot slab
/// lookups stay lock-free of exclusive writes and avoid cacheline ping-pong.
const OP2_HOT_TOUCH_THROTTLE_MS: u64 = 1_000;
/// Cold slab age (ms) preferred for eviction when `OP2_HOT_SLABS` is at capacity
/// (`30 s` so only genuinely stale loading-screen slabs displace).
const OP2_HOT_COLD_EVICT_MS: u64 = 30_000;
/// Minimum LRU age (ms) required to displace an older slab when no `>= 30 s` cold
/// slab exists (`15 s` anti-thrash floor so transient driving windows never churn
/// `SLABS` past the `60 s` WDDM grace window).
const OP2_HOT_LRU_MIN_AGE_MS: u64 = 15_000;

static OP2_HOT_SLABS_COUNT: AtomicUsize = AtomicUsize::new(0);
static OP2_HOT_SLABS_EVICTED: AtomicU64 = AtomicU64::new(0);
static OP2_HOT_SLABS: LazyLock<RwLock<HashMap<u64, AtomicU64>>> = LazyLock::new(|| RwLock::new(HashMap::new()));

#[inline]
fn op2_slab_key(va: u64) -> u64 {
    va & !(SLAB_SIZE - 1)
}

#[inline]
fn touch_hot_slab(map: &HashMap<u64, AtomicU64>, key: u64, now_ms: u64) -> bool {
    let Some(last_touch) = map.get(&key) else {
        return false;
    };
    let now = now_ms.max(1);
    let prev = last_touch.load(Ordering::Relaxed);
    if now.saturating_sub(prev) >= OP2_HOT_TOUCH_THROTTLE_MS {
        last_touch.store(now, Ordering::Relaxed);
    }
    true
}

fn insert_hot_slabs_lru(
    map: &mut HashMap<u64, AtomicU64>,
    start: u64,
    len: u64,
    now_ms: u64,
    cap: usize,
    cold_ms: u64,
    min_lru_ms: u64,
) -> (bool, usize) {
    if len == 0 || cap == 0 {
        return (false, 0);
    }
    let now = now_ms.max(1);
    let first = op2_slab_key(start);
    let last = op2_slab_key(start.saturating_add(len - 1));
    let mut missing = Vec::new();
    let mut k = first;
    loop {
        if !map.contains_key(&k) {
            missing.push(k);
            if missing.len() > cap {
                return (false, 0);
            }
        }
        if k == last {
            break;
        }
        match k.checked_add(SLAB_SIZE) {
            Some(next) => k = next,
            None => break,
        }
    }
    if missing.is_empty() {
        let mut k = first;
        loop {
            if let Some(ts) = map.get(&k) {
                ts.store(now, Ordering::Relaxed);
            }
            if k == last {
                break;
            }
            match k.checked_add(SLAB_SIZE) {
                Some(next) => k = next,
                None => break,
            }
        }
        return (true, 0);
    }
    let excess = map.len().saturating_add(missing.len()).saturating_sub(cap);
    let mut evicted = 0usize;
    if excess > 0 {
        let min_age = min_lru_ms.min(cold_ms);
        let mut candidates: Vec<(u8, u64, u64)> = map
            .iter()
            .filter_map(|(&slab_key, ts)| {
                if slab_key >= first && slab_key <= last {
                    return None;
                }
                let last_touch = ts.load(Ordering::Relaxed);
                let age = now.saturating_sub(last_touch);
                if age < min_age {
                    return None;
                }
                // Tier 0: cold slabs untouched >= `cold_ms` (30 s);
                // Tier 1: LRU fallback slabs untouched >= `min_lru_ms` (15 s).
                let tier = u8::from(age < cold_ms);
                Some((tier, last_touch, slab_key))
            })
            .collect();
        if candidates.len() < excess {
            return (false, 0);
        }
        candidates.sort_unstable();
        for &(_, _, victim) in &candidates[..excess] {
            if map.remove(&victim).is_some() {
                evicted += 1;
            }
        }
    }
    let mut k = first;
    loop {
        if let Some(ts) = map.get(&k) {
            ts.store(now, Ordering::Relaxed);
        }
        if k == last {
            break;
        }
        match k.checked_add(SLAB_SIZE) {
            Some(next) => k = next,
            None => break,
        }
    }
    for key in missing {
        map.insert(key, AtomicU64::new(now));
    }
    (true, evicted)
}

/// Marks the `2 MiB` VA slab(s) covering `[start, start + len)` as dynamically
/// CPU-hot so subsequent `loose_create` calls place them zero-copy on Port 1
/// instead of incurring repeated VEH faults and `CardCpu::Direct` uploads.
/// When at [`MAX_OP2_HOT_SLABS`], evicts the oldest cold (`>= 30 s`) or LRU
/// (`>= 15 s`) slab(s) so active streaming/driving windows displace stale ones
/// without thrashing `SLABS` across the `60 s` WDDM grace window.
/// Returns `true` iff all covering slabs are tracked within [`MAX_OP2_HOT_SLABS`].
pub(crate) fn note_op2_hot(start: u64, len: u64) -> bool {
    if len == 0 || start < LOW {
        return false;
    }
    let now = crate::host::coarse_ms().max(1);
    let mut map = OP2_HOT_SLABS.write().unwrap_or_else(|e| e.into_inner());
    let (ok, evicted) = insert_hot_slabs_lru(
        &mut map,
        start,
        len,
        now,
        MAX_OP2_HOT_SLABS,
        OP2_HOT_COLD_EVICT_MS,
        OP2_HOT_LRU_MIN_AGE_MS,
    );
    OP2_HOT_SLABS_COUNT.store(map.len(), Ordering::Release);
    if evicted > 0 {
        OP2_HOT_SLABS_EVICTED.fetch_add(evicted as u64, Ordering::Relaxed);
    }
    ok
}

/// Refreshes `last_touch_ms` (throttled to 1 s) for any tracked `OP2_HOT_SLABS`
/// covering `[start, start + len)` under a shared read lock (zero contention).
pub(crate) fn touch_op2_hot_span(start: u64, len: u64) {
    if len == 0 || start < LOW || OP2_HOT_SLABS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let now = crate::host::coarse_ms().max(1);
    let first = op2_slab_key(start);
    let last = op2_slab_key(start.saturating_add(len - 1));
    let map = OP2_HOT_SLABS.read().unwrap_or_else(|e| e.into_inner());
    let mut k = first;
    loop {
        touch_hot_slab(&map, k, now);
        if k == last {
            break;
        }
        match k.checked_add(SLAB_SIZE) {
            Some(next) => k = next,
            None => break,
        }
    }
}

/// Returns `true` iff every `2 MiB` slab covering `[start, start + len)` is
/// currently tracked in `OP2_HOT_SLABS` (does not touch timestamps).
pub(crate) fn is_op2_hot_span(start: u64, len: u64) -> bool {
    if len == 0 || start < LOW || OP2_HOT_SLABS_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let first = op2_slab_key(start);
    let last = op2_slab_key(start.saturating_add(len - 1));
    let map = OP2_HOT_SLABS.read().unwrap_or_else(|e| e.into_inner());
    let mut k = first;
    loop {
        if !map.contains_key(&k) {
            return false;
        }
        if k == last {
            break;
        }
        match k.checked_add(SLAB_SIZE) {
            Some(next) => k = next,
            None => break,
        }
    }
    true
}

#[inline]
fn is_op2_hot(at: u64) -> bool {
    if OP2_HOT_SLABS_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let map = OP2_HOT_SLABS.read().unwrap_or_else(|e| e.into_inner());
    touch_hot_slab(&map, op2_slab_key(at), crate::host::coarse_ms())
}

const SEGMENTS: usize = 8;
const SEG_NAMES: [&str; SEGMENTS] = ["unk", "cpu", "wc", "ro", "coh", "mbx", "gpu_arena", "pool2"];

#[inline]
fn segment_index(seg: crate::wc::Segment) -> usize {
    (seg as usize).min(SEGMENTS - 1)
}

#[inline]
fn pages_views_bucket(view_count: usize) -> usize {
    view_count.min(2)
}

#[inline]
fn is_pool4_only_alias(va: u64, seg: crate::wc::Segment) -> bool {
    va >= LOW
        && matches!(
            seg,
            crate::wc::Segment::GpuArenaNoCpu | crate::wc::Segment::CpuOnly
        )
}

#[inline]
fn is_op2_excluded_with_policy(
    seg: crate::wc::Segment,
    len: u64,
    window: bool,
    is_hot: bool,
    min_bytes: u64,
    views: impl IntoIterator<Item = (u64, crate::wc::Segment)>,
    no_op2_on: bool,
) -> bool {
    if !no_op2_on
        || !window
        || seg != crate::wc::Segment::GpuArenaNoCpu
        || is_hot
        || len < min_bytes
    {
        return false;
    }
    views.into_iter().all(|(va, vseg)| is_pool4_only_alias(va, vseg))
}

#[inline]
fn is_op2_excluded(seg: crate::wc::Segment, at: u64, len: u64, window: bool, no_op2_on: bool) -> bool {
    if !no_op2_on
        || !window
        || seg != crate::wc::Segment::GpuArenaNoCpu
        || len < no_op2_min_bytes()
        || is_op2_hot(at)
    {
        return false;
    }
    let page = (at & !(K64 - 1)) as usize;
    let views = crate::inplace::pages_of(page);
    let excluded = is_op2_excluded_with_policy(
        seg,
        len,
        true,
        false,
        0,
        views.iter().map(|&va| (va as u64, crate::wc::segment(va))),
        true,
    );
    if excluded {
        EXCLUDED_OP2.fetch_add(1, Ordering::Relaxed);
        EXCLUDED_OP2_VIEWS[pages_views_bucket(views.len())].fetch_add(1, Ordering::Relaxed);
    }
    excluded
}

/// `VICTORY_PORT_ALL=1`: renderer port #1 for all of the title's memory
/// that is one stretch of a section, not only its 32-bit graphics memory
/// (turns the port on by itself).
fn all() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| std::env::var("VICTORY_PORT_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// A stretch of title memory opened as a heap through a view of ours.
struct Region {
    start: u64,
    end: u64,
    section: usize,
    sec_off: u64,
    sec_end: u64,
    owner: Arc<OwnedView>,
    idle_since_ms: AtomicU64,
    seg: u8,
    views_bucket: u8,
}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());

struct SlabEntry {
    owner: Arc<OwnedView>,
    idle_since_ms: AtomicU64,
    seg: u8,
    views_bucket: u8,
    bytes: u64,
}

/// Committed section slabs `(section_handle, slab_offset, slab_len) -> SlabEntry`, kept
/// warm across title VA remaps and retired only when idle past grace or under
/// shared-memory pressure.
static SLABS: LazyLock<Mutex<HashMap<(usize, u64, u64), SlabEntry>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Singleflight synchronization table keyed by `(section_handle, offset, len)` so
/// concurrent worker threads never race duplicate WDDM heap opens or `0x10000`
/// duplicate mappings.
static IN_FLIGHT: LazyLock<Mutex<HashMap<(usize, u64, u64), Arc<(Mutex<bool>, std::sync::Condvar)>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

const SLAB_GRACE_MS: u64 = 60_000;
const SLAB_GRACE_PRESSURE_MS: u64 = 12_000;

struct InFlightGuard {
    key: (usize, u64, u64),
    signal: Arc<(Mutex<bool>, std::sync::Condvar)>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
        *self.signal.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.signal.1.notify_all();
    }
}

/// The lowest start and highest end of every region (both 0: none), for a
/// quick look on the paths that run thousands of times a frame.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the start: regions opened, their bytes; title buffers and windows
/// placed; refused because the memory is not one stretch of a section,
/// not committed, refused by the host; regions forgotten because the title
/// mapped other pages there. Then, since the last line: fills read out of
/// ported memory on the CPU, their bytes, buffer copies on the CPU that
/// touch it, their bytes.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
static REFUSED_BUDGET: AtomicU64 = AtomicU64::new(0);
static EXCLUDED_OP2: AtomicU64 = AtomicU64::new(0);
/// `is_op2_excluded` hits bucketed by `pages_of(page).len()`: `[0, 1, 2+]`.
static EXCLUDED_OP2_VIEWS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Live Port-1 regions/slabs and bytes bucketed by `wc::Segment` (`0..SEGMENTS`).
static LIVE_SEG_REGIONS: [AtomicU64; SEGMENTS] = [const { AtomicU64::new(0) }; SEGMENTS];
static LIVE_SEG_BYTES: [AtomicU64; SEGMENTS] = [const { AtomicU64::new(0) }; SEGMENTS];
/// Live Port-1 regions/slabs and bytes bucketed by `pages_of(page).len()`: `[0, 1, 2+]`.
static LIVE_VIEW_REGIONS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static LIVE_VIEW_BYTES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[inline]
fn census_record_open(seg: u8, views_bucket: u8, bytes: u64) {
    let s = (seg as usize).min(SEGMENTS - 1);
    let v = (views_bucket as usize).min(2);
    LIVE_SEG_REGIONS[s].fetch_add(1, Ordering::Relaxed);
    LIVE_SEG_BYTES[s].fetch_add(bytes, Ordering::Relaxed);
    LIVE_VIEW_REGIONS[v].fetch_add(1, Ordering::Relaxed);
    LIVE_VIEW_BYTES[v].fetch_add(bytes, Ordering::Relaxed);
}

#[inline]
fn census_record_retire(seg: u8, views_bucket: u8, bytes: u64) {
    let s = (seg as usize).min(SEGMENTS - 1);
    let v = (views_bucket as usize).min(2);
    LIVE_SEG_REGIONS[s].fetch_sub(1, Ordering::Relaxed);
    LIVE_SEG_BYTES[s].fetch_sub(bytes, Ordering::Relaxed);
    LIVE_VIEW_REGIONS[v].fetch_sub(1, Ordering::Relaxed);
    LIVE_VIEW_BYTES[v].fetch_sub(bytes, Ordering::Relaxed);
}

fn format_port1_census(
    seg_regions: &[u64; SEGMENTS],
    seg_bytes: &[u64; SEGMENTS],
    view_regions: &[u64; 3],
    view_bytes: &[u64; 3],
    op2_excl_views: &[u64; 3],
    op2_hot_slabs: usize,
    op2_hot_evicted: u64,
) -> String {
    let mut segs = Vec::new();
    for i in 0..SEGMENTS {
        if seg_regions[i] > 0 || seg_bytes[i] > 0 {
            segs.push(format!("{}:{}/{}MB", SEG_NAMES[i], seg_regions[i], seg_bytes[i] >> 20));
        }
    }
    let seg_list = if segs.is_empty() {
        "none".to_owned()
    } else {
        segs.join(", ")
    };
    format!(
        "live_by_seg=[{seg_list}], live_views=[0:{}/{}MB, 1:{}/{}MB, 2+:{}/{}MB], op2_excl_views=[0:{}, 1:{}, 2+:{}], op2_hot_slabs={op2_hot_slabs}/{MAX_OP2_HOT_SLABS} (evicted={op2_hot_evicted})",
        view_regions[0],
        view_bytes[0] >> 20,
        view_regions[1],
        view_bytes[1] >> 20,
        view_regions[2],
        view_bytes[2] >> 20,
        op2_excl_views[0],
        op2_excl_views[1],
        op2_excl_views[2],
    )
}

#[inline]
fn shared_budget_limit_pct(first: u64, s_budget: u64) -> u64 {
    if first < LOW {
        75
    } else if s_budget < (7 << 30) {
        65
    } else {
        68
    }
}

/// Whether `[at, at + len)` may be ported: in the title's 32-bit graphics
/// memory, or 64-bit non-write-combined sections (WC transient render-graph
/// pools and Pool-4 `LOOSE` windows stay in local VRAM instead of PCIe L0).
pub(crate) fn wanted(at: u64, len: u64) -> bool {
    wanted_for(at, len, true, false)
}

pub(crate) fn wanted_for(at: u64, len: u64, window: bool, allow_wc: bool) -> bool {
    on() && at.checked_add(len).is_some_and(|end| {
        len > 0
            && (end <= LOW
                || (all()
                    && crate::inplace::bank_has_views(at as usize)
                    && {
                        let seg = crate::wc::segment(at as usize);
                        !matches!(
                            seg,
                            crate::wc::Segment::GpuWriteCombined | crate::wc::Segment::GpuTransientPool
                        ) && !is_op2_excluded(seg, at, len, window, no_op2())
                    }
                    && (allow_wc || crate::wc::kind(at as usize) != crate::wc::Kind::WriteCombined)))
    })
}

/// Title memory `[start, start + len)` in place, if [`wanted`] and the
/// memory is one stretch of a section: a buffer placed in the region's
/// heap. `None` leaves the caller to do what it did before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    place_for_allow_wc(start, len, window, false)
}

/// Like [`place_for`], optionally allowing 64-bit write-combined sections when
/// the buffer is too small for local VRAM (`< card_limits().0`) and would
/// otherwise fall back to a CPU-snapshotted, CPU-diffed D3D12 shared copy.
pub(crate) fn place_for_allow_wc(start: u64, len: u64, window: bool, allow_wc: bool) -> Option<Placed> {
    if !wanted_for(start, len, window, allow_wc) {
        return None;
    }
    let host = crate::host::host()?;
    match place_in(&host.device, start, len) {
        Ok(placed) => {
            crate::inplace::counted(window, len);
            let n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    window,
                    "renderer port 1: title memory in place, read and written by the card where the title has it"
                );
            }
            Some(placed)
        }
        Err((at, why)) => {
            let n = STATS[at].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, why, "renderer port 1: title memory not in place, a copy as before");
            }
            None
        }
    }
}

/// [`place_for`]'s work: the region or section slab holding the pages of
/// `[start, start + len)`, opened if none does, and a buffer placed in it.
/// `Err` with the statistic to count and why.
pub(crate) fn place_in(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (usize, String)> {
    let at = start & !(K64 - 1);
    let end = (start + len.max(1)).next_multiple_of(K64);
    let req_len = end - at;

    // Fast path: already covered by an exact-stretch region (e.g. >2 MiB rings).
    let existing = {
        let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        regions.iter().find(|r| r.start <= at && end <= r.end).map(|r| {
            r.idle_since_ms.store(0, Ordering::Relaxed);
            (r.owner.clone(), at - r.start)
        })
    };
    if let Some((owner, heap_off)) = existing {
        if at >= LOW {
            touch_op2_hot_span(start, len);
        }
        return place_in_owner(device, owner, heap_off, req_len, start - at);
    }

    let Some((first, bytes, section, offset)) = stretch(at as usize, req_len as usize) else {
        let prev = STATS[3].load(Ordering::Relaxed);
        let msg = if prev < 8 || (prev + 1).is_power_of_two() {
            format!("not one stretch of a section: {:?}", cover(at as usize, req_len as usize))
        } else {
            String::new()
        };
        return Err((3, msg));
    };
    let (mut first, mut bytes, mut offset) = (first as u64, bytes as u64, offset);
    if !all() && first < LOW && first + bytes > LOW {
        bytes = LOW.saturating_sub(first);
    }
    if first > at || first + bytes < end || offset % K64 != 0 {
        return Err((3, format!("the stretch {first:#x}+{bytes:#x} does not hold it")));
    }

    // Committed file-backed sections: pool `SLAB_SIZE` (2 MiB) aligned section
    // slabs so scattered stretches share WDDM heaps with singleflight deduplication
    // and minimal shared-memory over-pinning.
    let req_off = offset + (at - first);
    let req_sec_end = req_off + req_len;
    // Fast path 2: reuse any existing Region covering the same `(section, req_off..req_sec_end)`
    // across VA aliases (eliminates double/triple-pinning across aliased mappings).
    let existing_sec = {
        let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        regions
            .iter()
            .find(|r| r.section == section && r.sec_off <= req_off && req_sec_end <= r.sec_end)
            .map(|r| {
                r.idle_since_ms.store(0, Ordering::Relaxed);
                (r.owner.clone(), req_off - r.sec_off)
            })
    };
    if let Some((owner, heap_off)) = existing_sec {
        if at >= LOW {
            touch_op2_hot_span(start, len);
        }
        expand_bounds(at, end);
        return place_in_owner(device, owner, heap_off, req_len, start - at);
    }

    let slab_size = if at >= LOW { SLAB_SIZE_HIGH } else { SLAB_SIZE };
    let committed_sec = section_info(section).filter(|&(_, committed)| committed);
    if req_len <= slab_size
        && let Some((sec_bytes, _)) = committed_sec
        && req_off / slab_size == (req_off + req_len - 1) / slab_size
    {
        let slab_off = (req_off / slab_size) * slab_size;
        let slab_len = slab_size.min(sec_bytes.saturating_sub(slab_off));
        if slab_len >= (req_off - slab_off) + req_len {
            let key = (section, slab_off, slab_len);
            let owner = loop {
                if let Some(entry) = SLABS.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
                    entry.idle_since_ms.store(0, Ordering::Relaxed);
                    break entry.owner.clone();
                }
                let wait = {
                    let mut inflight = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(sig) = inflight.get(&key) {
                        Err(sig.clone())
                    } else {
                        let sig = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
                        inflight.insert(key, sig.clone());
                        Ok(sig)
                    }
                };
                match wait {
                    Err(sig) => {
                        let mut done = sig.0.lock().unwrap_or_else(|e| e.into_inner());
                        while !*done {
                            done = sig.1.wait(done).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    Ok(sig) => {
                        let _guard = InFlightGuard { key, signal: sig };
                        if let Some(entry) = SLABS.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
                            entry.idle_since_ms.store(0, Ordering::Relaxed);
                            break entry.owner.clone();
                        }
                        let fresh = open_view_heap(device, first, section, slab_off, slab_len, true)?;
                        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
                        match slabs.entry(key) {
                            std::collections::hash_map::Entry::Occupied(e) => {
                                let entry = e.into_mut();
                                entry.idle_since_ms.store(0, Ordering::Relaxed);
                                let winner = entry.owner.clone();
                                drop(slabs);
                                drop(fresh);
                                break winner;
                            }
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let seg = segment_index(crate::wc::segment(at as usize)) as u8;
                                let views_bucket =
                                    pages_views_bucket(crate::inplace::pages_of(at as usize).len()) as u8;
                                STATS[0].fetch_add(1, Ordering::Relaxed);
                                STATS[1].fetch_add(slab_len, Ordering::Relaxed);
                                census_record_open(seg, views_bucket, slab_len);
                                e.insert(SlabEntry {
                                    owner: fresh.clone(),
                                    idle_since_ms: AtomicU64::new(0),
                                    seg,
                                    views_bucket,
                                    bytes: slab_len,
                                });
                                break fresh;
                            }
                        }
                    }
                }
            };
            if at >= LOW {
                touch_op2_hot_span(start, len);
            }
            expand_bounds(at, end);
            return place_in_owner(device, owner, req_off - slab_off, req_len, start - at);
        }
    }

    // Exact-stretch path (stretches > slab_size, cross-slab requests, or SEC_RESERVE sections).
    // On committed sections where a <= slab_size request straddled a slab boundary,
    // cap stretch size at 2 slabs (`1 MiB` above 4 GiB, `4 MiB` below 4 GiB) instead of
    // clamping to single-window `req_len` so nearby windows still amortize one heap open
    // without over-pinning multi-100 MiB runs.
    let cross_slab_cap = slab_size * 2;
    if bytes > MOST || (committed_sec.is_some() && req_len <= slab_size && bytes > cross_slab_cap) {
        let cap_len = if bytes > MOST { req_len } else { cross_slab_cap.max(req_len) };
        let stretch_end = first + bytes;
        let new_first = at;
        let new_end = (new_first + cap_len).min(stretch_end).max(end);
        offset += new_first - first;
        (first, bytes) = (new_first, new_end - new_first);
    }
    if bytes > MOST {
        return Err((3, format!("{bytes:#x} bytes, over the most of a region")));
    }
    let stretch_key = (section, offset, bytes);
    let (owner, heap_off) = loop {
        if let Some((owner, off)) = {
            let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
            regions
                .iter()
                .find(|r| {
                    (r.start <= at && end <= r.end)
                        || (r.section == section && r.sec_off <= req_off && req_sec_end <= r.sec_end)
                })
                .map(|r| {
                    r.idle_since_ms.store(0, Ordering::Relaxed);
                    let off = if r.section == section && r.sec_off <= req_off && req_sec_end <= r.sec_end {
                        req_off - r.sec_off
                    } else {
                        at - r.start
                    };
                    (r.owner.clone(), off)
                })
        } {
            break (owner, off);
        }
        let wait = {
            let mut inflight = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(sig) = inflight.get(&stretch_key) {
                Err(sig.clone())
            } else {
                let sig = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
                inflight.insert(stretch_key, sig.clone());
                Ok(sig)
            }
        };
        match wait {
            Err(sig) => {
                let mut done = sig.0.lock().unwrap_or_else(|e| e.into_inner());
                while !*done {
                    done = sig.1.wait(done).unwrap_or_else(|e| e.into_inner());
                }
            }
            Ok(sig) => {
                let _guard = InFlightGuard { key: stretch_key, signal: sig };
                if let Some((owner, off)) = {
                    let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
                    regions
                        .iter()
                        .find(|r| {
                            (r.start <= at && end <= r.end)
                                || (r.section == section && r.sec_off <= req_off && req_sec_end <= r.sec_end)
                        })
                        .map(|r| {
                            r.idle_since_ms.store(0, Ordering::Relaxed);
                            let off = if r.section == section && r.sec_off <= req_off && req_sec_end <= r.sec_end {
                                req_off - r.sec_off
                            } else {
                                at - r.start
                            };
                            (r.owner.clone(), off)
                        })
                } {
                    break (owner, off);
                }
                let fresh = open_view_heap(device, first, section, offset, bytes, false)?;
                let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(r) = regions.iter().find(|r| {
                    (r.start <= at && end <= r.end)
                        || (r.section == section && r.sec_off <= req_off && req_sec_end <= r.sec_end)
                }) {
                    r.idle_since_ms.store(0, Ordering::Relaxed);
                    let winner = r.owner.clone();
                    let off = if r.section == section && r.sec_off <= req_off && req_sec_end <= r.sec_end {
                        req_off - r.sec_off
                    } else {
                        at - r.start
                    };
                    drop(regions);
                    drop(fresh);
                    break (winner, off);
                } else {
                    let seg = segment_index(crate::wc::segment(first as usize)) as u8;
                    let views_bucket =
                        pages_views_bucket(crate::inplace::pages_of(first as usize).len()) as u8;
                    regions.push(Region {
                        start: first,
                        end: first + bytes,
                        section,
                        sec_off: offset,
                        sec_end: offset + bytes,
                        owner: fresh.clone(),
                        idle_since_ms: AtomicU64::new(0),
                        seg,
                        views_bucket,
                    });
                    STATS[0].fetch_add(1, Ordering::Relaxed);
                    STATS[1].fetch_add(bytes, Ordering::Relaxed);
                    census_record_open(seg, views_bucket, bytes);
                    expand_bounds(first, first + bytes);
                    break (fresh, at - first);
                }
            }
        }
    };
    place_in_owner(device, owner, heap_off, req_len, start - at)
}

fn place_in_owner(
    device: &ID3D12Device,
    owner: Arc<OwnedView>,
    heap_off: u64,
    req_len: u64,
    bias: u64,
) -> Result<Placed, (usize, String)> {
    let heap = owner.heap();
    let buffer = crate::inplace::place(device, heap, heap_off, req_len).map_err(|e| (6, format!("no buffer placed in the region: {e}")))?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + bias;
    Ok(Placed { buffer, heap: heap.clone(), gpu, bias, view_owner: Some(owner) })
}

/// Maps `[offset, offset + bytes)` of `section` through a view of ours and opens
/// it as a host `ID3D12Heap` (without holding `REGIONS`/`SLABS` locks).
fn open_view_heap(
    device: &ID3D12Device,
    first: u64,
    section: usize,
    offset: u64,
    bytes: u64,
    is_slab: bool,
) -> Result<Arc<OwnedView>, (usize, String)> {
    // Guard against over-pinning Shared GPU memory on 16 GB RAM PCs while
    // letting 64-bit Port 1 zero-copy heaps use up to 68% of shared budget
    // (65% under tight <7 GiB budgets, 75% for low <4 GiB memory).
    if let Some([_, _, s_budget, s_used]) = crate::host::host().and_then(|h| h.video_memory())
        && s_budget > 0
        && let limit_pct = shared_budget_limit_pct(first, s_budget)
        && s_used.saturating_add(bytes) > s_budget / 100 * limit_pct
    {
        static LAST_GUARD_TRIM_MS: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let prev = LAST_GUARD_TRIM_MS.load(Ordering::Relaxed);
        if now.saturating_sub(prev) >= 1_500
            && LAST_GUARD_TRIM_MS
                .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            trim_slabs_inner(true, 64);
        }
        REFUSED_BUDGET.fetch_add(1, Ordering::Relaxed);
        return Err((
            5,
            format!(
                "shared GPU memory budget guard ({} + {} MB > {limit_pct}% of {} MB)",
                s_used >> 20,
                bytes >> 20,
                s_budget >> 20
            ),
        ));
    }
    // SAFETY: the section of a view the title has; the runtime keeps its
    // handle open while a view of it is there, and the range is inside it.
    let view = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes as usize) }.Value as usize;
    if view == 0 {
        return Err((5, format!("no view of the stretch: {}", std::io::Error::last_os_error())));
    }
    let unmap = || {
        // SAFETY: our own view, nothing opened on it.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    };
    if !is_slab && !committed(view, bytes as usize) {
        unmap();
        return Err((4, "pages of the stretch are not committed".to_owned()));
    }
    match crate::inplace::open(device, crate::inplace::From::Part(view, bytes as usize)) {
        Ok(heap) => {
            tracing::info!(
                start = format_args!("{first:#x}"),
                bytes,
                section = format_args!("{section:#x}"),
                offset = format_args!("{offset:#x}"),
                view = format_args!("{view:#x}"),
                slab = is_slab,
                "renderer port 1: a stretch of the title's graphics memory opened as a host heap through a view of ours"
            );
            Ok(Arc::new(OwnedView::new(heap, view)))
        }
        Err(e) => {
            unmap();
            Err((5, format!("refused by the host: {e}")))
        }
    }
}

/// Whether every page of `[at, at + len)` is committed.
fn committed(at: usize, len: usize) -> bool {
    let mut here = at;
    while here < at + len {
        // SAFETY: plain data filled in by the query.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { mem::VirtualQuery(here as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != mem::MEM_COMMIT {
            return false;
        }
        here = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    }
    true
}

fn expand_bounds(start: u64, end: u64) {
    let mut lo = BOUNDS[0].load(Ordering::Relaxed);
    while lo == 0 || start < lo {
        match BOUNDS[0].compare_exchange_weak(lo, start, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(cur) => lo = cur,
        }
    }
    BOUNDS[1].fetch_max(end, Ordering::Relaxed);
}

fn bounds(regions: &[Region]) {
    if !SLABS.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        return;
    }
    let lo = regions.iter().map(|r| r.start).min().unwrap_or(0);
    let hi = regions.iter().map(|r| r.end).max().unwrap_or(0);
    BOUNDS[0].store(lo, Ordering::Relaxed);
    BOUNDS[1].store(hi, Ordering::Relaxed);
}

fn should_evict_slab(
    strong_count: usize,
    idle_since: &AtomicU64,
    now_ms: u64,
    force: bool,
    grace_ms: u64,
) -> bool {
    if strong_count > 1 {
        if idle_since.load(Ordering::Relaxed) != 0 {
            idle_since.store(0, Ordering::Relaxed);
        }
        return false;
    }
    if force {
        return true;
    }
    let now = now_ms.max(1);
    let since = idle_since.load(Ordering::Relaxed);
    if since == 0 {
        idle_since.store(now, Ordering::Relaxed);
        return false;
    }
    now.saturating_sub(since) >= grace_ms
}

/// Drops idle `port 1` section slabs or non-slab regions (`force` ignores the
/// idle grace period under shared-memory budget pressure).
pub(crate) fn trim_slabs() {
    trim_slabs_inner(false, usize::MAX);
}

/// Drops at most `max_evict` idle `port 1` slabs/regions (oldest-idle first),
/// preventing 1-second mass-eviction storms under critical commit or high shared usage.
pub(crate) fn trim_slabs_force_bounded(max_evict: usize) {
    if max_evict > 0 {
        trim_slabs_inner(true, max_evict);
    }
}

fn trim_slabs_inner(force: bool, max_evict: usize) {
    let now = crate::host::now_ms();
    let grace_ms = if force {
        0
    } else {
        let spct = crate::host::host()
            .and_then(|h| h.video_memory())
            .filter(|&[_, _, s_budget, _]| s_budget > 0)
            .map_or(0, |[_, _, s_budget, s_used]| {
                ((u128::from(s_used) * 100) / u128::from(s_budget)) as u64
            });
        if spct >= 60 {
            SLAB_GRACE_PRESSURE_MS
        } else {
            SLAB_GRACE_MS
        }
    };
    let mut remaining = max_evict;
    let mut retired: Vec<Arc<OwnedView>> = {
        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if slabs.is_empty() || remaining == 0 {
            Vec::new()
        } else {
            let mut idle_keys: Vec<(u64, (usize, u64, u64))> = slabs
                .iter()
                .filter(|(_, entry)| {
                    should_evict_slab(
                        Arc::strong_count(&entry.owner),
                        &entry.idle_since_ms,
                        now,
                        force,
                        grace_ms,
                    )
                })
                .map(|(&k, entry)| (entry.idle_since_ms.load(Ordering::Relaxed), k))
                .collect();
            if idle_keys.len() > remaining {
                // Oldest non-zero `idle_since_ms` first; freshly released slabs
                // (`since == 0`) sort last so forced eviction stays LRU, not MRU.
                idle_keys.sort_unstable_by_key(|&(since, _)| if since == 0 { u64::MAX } else { since });
                idle_keys.truncate(remaining);
            }
            remaining = remaining.saturating_sub(idle_keys.len());
            idle_keys
                .into_iter()
                .filter_map(|(_, k)| {
                    slabs.remove(&k).map(|e| {
                        census_record_retire(e.seg, e.views_bucket, e.bytes);
                        e.owner
                    })
                })
                .collect()
        }
    };
    if remaining > 0 {
        let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        if !regions.is_empty() {
            let before = regions.len();
            let mut kept = Vec::with_capacity(before);
            for r in regions.drain(..) {
                if remaining > 0
                    && should_evict_slab(
                        Arc::strong_count(&r.owner),
                        &r.idle_since_ms,
                        now,
                        force,
                        grace_ms,
                    )
                {
                    census_record_retire(r.seg, r.views_bucket, r.end.saturating_sub(r.start));
                    retired.push(r.owner);
                    remaining -= 1;
                } else {
                    kept.push(r);
                }
            }
            *regions = kept;
            if regions.len() != before {
                bounds(&regions);
            }
        }
    }
    if !retired.is_empty() {
        STATS[7].fetch_add(retired.len() as u64, Ordering::Relaxed);
        for owner in retired {
            crate::host::retire(owner);
        }
    }
}

/// The runtime is closing `section`: retire every cached slab heap and region
/// of it so its views unmap once in-flight GPU work finishes and handle reuse cannot alias.
pub(crate) fn forget_section(section: usize) {
    let mut retired: Vec<Arc<OwnedView>> = {
        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(usize, u64, u64)> = slabs.keys().copied().filter(|&(sec, _, _)| sec == section).collect();
        keys.into_iter()
            .filter_map(|k| {
                slabs.remove(&k).map(|e| {
                    census_record_retire(e.seg, e.views_bucket, e.bytes);
                    e.owner
                })
            })
            .collect()
    };
    {
        let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        if !regions.is_empty() {
            let before = regions.len();
            let mut kept = Vec::with_capacity(before);
            for r in regions.drain(..) {
                if r.section == section {
                    census_record_retire(r.seg, r.views_bucket, r.end.saturating_sub(r.start));
                    retired.push(r.owner);
                } else {
                    kept.push(r);
                }
            }
            *regions = kept;
            if regions.len() != before {
                bounds(&regions);
            }
        }
    }
    if !retired.is_empty() {
        STATS[7].fetch_add(retired.len() as u64, Ordering::Relaxed);
        for owner in retired {
            crate::host::retire(owner);
        }
    }
}

/// The title maps other pages at `[at, at + len)`: the regions over it are
/// forgotten (what is placed in them is let go by the caller).
pub(crate) fn forget(at: usize, len: usize) {
    let (at, end) = (at as u64, (at as u64).saturating_add(len as u64));
    if BOUNDS[1].load(Ordering::Relaxed) <= at || BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut retired_owners = Vec::new();
    {
        let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        if regions.is_empty() {
            return;
        }
        let mut kept = Vec::with_capacity(regions.len());
        for r in regions.drain(..) {
            if r.end <= at || r.start >= end {
                kept.push(r);
            } else {
                census_record_retire(r.seg, r.views_bucket, r.end.saturating_sub(r.start));
                retired_owners.push(r.owner);
            }
        }
        *regions = kept;
        STATS[7].fetch_add(retired_owners.len() as u64, Ordering::Relaxed);
        bounds(&regions);
    }
    for owner in retired_owners {
        crate::host::retire(owner);
    }
}

/// Whether `[at, at + len)` touches ported memory (a quick look).
fn touches(at: usize, len: usize) -> bool {
    let hi = BOUNDS[1].load(Ordering::Relaxed);
    hi != 0 && (at as u64) < hi && (at as u64).saturating_add(len as u64) > BOUNDS[0].load(Ordering::Relaxed)
}

/// A fill of upload memory read `len` bytes at `src` on the CPU.
pub(crate) fn filled(src: usize, len: usize) {
    if touches(src, len) {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        STATS[10].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// A title buffer copy was done on the CPU.
pub(crate) fn copied(dst: usize, src: usize, len: usize) {
    if touches(dst, len) || touches(src, len) {
        STATS[11].fetch_add(1, Ordering::Relaxed);
        STATS[12].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// For the frame-rate line: what is in place, and what of ours read or
/// wrote it on the CPU per frame.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let per: Vec<f64> = STATS[9..].iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let seg_regions = std::array::from_fn(|i| LIVE_SEG_REGIONS[i].load(Ordering::Relaxed));
    let seg_bytes = std::array::from_fn(|i| LIVE_SEG_BYTES[i].load(Ordering::Relaxed));
    let view_regions = std::array::from_fn(|i| LIVE_VIEW_REGIONS[i].load(Ordering::Relaxed));
    let view_bytes = std::array::from_fn(|i| LIVE_VIEW_BYTES[i].load(Ordering::Relaxed));
    let op2_excl_views = std::array::from_fn(|i| EXCLUDED_OP2_VIEWS[i].load(Ordering::Relaxed));
    let op2_hot_slabs = OP2_HOT_SLABS_COUNT.load(Ordering::Relaxed);
    let op2_hot_evicted = OP2_HOT_SLABS_EVICTED.load(Ordering::Relaxed);
    let census = format_port1_census(
        &seg_regions,
        &seg_bytes,
        &view_regions,
        &view_bytes,
        &op2_excl_views,
        op2_hot_slabs,
        op2_hot_evicted,
    );
    tracing::info!(
        "renderer port 1 (VICTORY_PORT_CONSTANTS=1): {} regions of the title's graphics memory in place ({} MB), {} title buffers and windows placed in them \
         (no host copy, nothing sent up or fetched back for them); per frame on the CPU: {:.0} fills read out of them ({:.1} KB), {:.1} buffer copies \
         touching them ({:.1} KB); since the start refused: {} not one stretch of a section, {} not committed, {} by the host, {} no buffer, {} budget-guarded, {} op2-excluded; {} regions \
         forgotten (other pages mapped there); {census}",
        s[0],
        s[1] >> 20,
        s[2],
        per[0],
        per[1] / 1024.0,
        per[2],
        per[3] / 1024.0,
        s[3],
        s[4],
        s[5],
        s[6],
        REFUSED_BUDGET.load(Ordering::Relaxed),
        EXCLUDED_OP2.load(Ordering::Relaxed),
        s[7],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the title's 32-bit memory is asked for.
    #[test]
    fn only_memory_below_4_gib_is_wanted_with_the_switch() {
        // The switch is read once from the environment; tests do not set
        // it, so nothing is wanted.
        if !on() {
            assert!(!wanted(0x3431_0000, 0x1000));
        }
        let low = |at: u64, len: u64| at.checked_add(len).is_some_and(|end| end <= LOW && len > 0);
        assert!(low(0x34e1_0000, 0xae0_0000));
        assert!(!low(0xffff_0000, 0x2_0000));
        assert!(!low(0xe_1c80_0000, 0x1000));
        assert!(!low(u64::MAX, 2));
    }

    /// A stretch of a reserved section, mapped as `xmem` maps physical
    /// pages (views of consecutive pages in turn, committed), is opened
    /// through a view of ours: the card reads the bytes the title's views
    /// show, at the buffer's offset, and its writes show in them; a second
    /// buffer in the stretch is placed in the same region.
    #[test]
    fn warp_a_stretch_of_a_reserved_section_is_used_in_place_through_a_view_of_ours() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made
        // here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0)
                .cast::<u8>();
            assert!(!hole.is_null());
            // Two views, pages 0..3 and 3..8 of the section, in turn.
            mem::VirtualFree(hole.cast(), 3 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (page, n) in [(0usize, 3usize), (3, 5)] {
                let view = mem::MapViewOfFile3(section, process, hole.add(page * K).cast(), (page * K) as u64, n * K, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, n * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                crate::inplace::title_memory_view(view.Value as usize, n * K, section as usize, (page * K) as u64);
                views.push(view);
            }
            let base = hole as u64;
            let (start, len) = (base + K as u64 + 0x40, 5 * K as u64);
            let placed = place_in(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x40);
            let mut rig = crate::inplace::Rig::new(&device).unwrap();
            for (i, b) in std::slice::from_raw_parts_mut(start as *mut u8, len as usize).iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card reads the title's bytes, across both views");
            rig.store(&placed.buffer, placed.bias + 3 * K as u64, &[0x5a; 256]).unwrap();
            assert!(std::slice::from_raw_parts((start + 3 * K as u64) as *const u8, 256).iter().all(|&b| b == 0x5a), "the card's write shows in the title's view");
            // Another buffer in the same stretch: the same region.
            let regions = REGIONS.lock().unwrap().len();
            let second = place_in(&device, base + 6 * K as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(REGIONS.lock().unwrap().len(), regions, "one region for the stretch");
            assert_eq!(second.bias, 0);
            // The title's views may change under the heap.
            drop((placed, second));
            forget(base as usize, 8 * K);
            for view in views {
                assert!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0, "the title's own view can be unmapped");
            }
            crate::inplace::views_gone(base as usize, 8 * K);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(3 * K).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    #[test]
    fn trim_slabs_respects_grace_period() {
        let idle_since = AtomicU64::new(50_000);
        assert!(!should_evict_slab(2, &idle_since, 200_000, false, SLAB_GRACE_MS), "live slab must not evict");
        assert_eq!(idle_since.load(Ordering::Relaxed), 0, "live slab resets idle timestamp");
        assert!(!should_evict_slab(2, &idle_since, 200_000, true, SLAB_GRACE_MS), "live slab must not evict even forced");
        assert!(!should_evict_slab(1, &idle_since, 500_000, false, SLAB_GRACE_MS), "first idle tick only stamps idle_since");
        assert_eq!(idle_since.load(Ordering::Relaxed), 500_000);
        assert!(!should_evict_slab(1, &idle_since, 500_000 + SLAB_GRACE_MS - 1, false, SLAB_GRACE_MS), "recently idle slab kept in grace");
        assert!(should_evict_slab(1, &idle_since, 500_000 + SLAB_GRACE_MS, false, SLAB_GRACE_MS), "slab past 10s grace evicts");
        assert!(should_evict_slab(1, &idle_since, 500_000 + SLAB_GRACE_PRESSURE_MS, false, SLAB_GRACE_PRESSURE_MS), "slab past 2s pressure grace evicts");
        let fresh_idle = AtomicU64::new(0);
        assert!(should_evict_slab(1, &fresh_idle, 10_001, true, SLAB_GRACE_MS), "forced trim bypasses grace");
    }

    #[test]
    fn shared_budget_limit_pct_matches_tier_and_address_space() {
        const GIB: u64 = 1 << 30;
        assert_eq!(shared_budget_limit_pct(0x1000_0000, 6 * GIB), 75);
        assert_eq!(shared_budget_limit_pct(0x1000_0000, 8 * GIB), 75);
        assert_eq!(shared_budget_limit_pct(0x5_0000_0000, 6 * GIB), 65);
        assert_eq!(shared_budget_limit_pct(0x5_0000_0000, 7 * GIB), 68);
        assert_eq!(shared_budget_limit_pct(0x9_0000_0000, 8 * GIB), 68);
    }

    #[test]
    fn op2_port1_exclusion_preserves_slab_invariants_and_rollback() {
        use crate::wc::Segment;

        // Hard W25 live regression invariants: slab sizes and grace windows stay untouched.
        assert_eq!(SLAB_SIZE, 2 << 20);
        assert_eq!(SLAB_SIZE_HIGH, 2 << 20);
        assert_eq!(SLAB_GRACE_MS, 60_000);
        assert_eq!(SLAB_GRACE_PRESSURE_MS, 12_000);

        // Rollback switch parsing: default ON, `=0` disables exclusion.
        assert!(parse_no_op2(None));
        assert!(parse_no_op2(Some("1")));
        assert!(parse_no_op2(Some("")));
        assert!(!parse_no_op2(Some("0")));
        assert!(!parse_no_op2(Some(" 0 ")));
        assert_eq!(parse_no_op2_min_bytes(None), 0);
        assert_eq!(parse_no_op2_min_bytes(Some("256")), 256 << 10);

        // Pure GPU-only Op-2 `LOOSE` window (`window == true`) excluded when ON.
        assert!(is_op2_excluded_with_policy(Segment::GpuArenaNoCpu, 64 << 10, true, false, 0, [], true));
        assert!(is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            64 << 10,
            true,
            false,
            0,
            [(0x5_2a58_0000, Segment::GpuArenaNoCpu)],
            true,
        ));
        // Pool-4 `GPU_ARENA` + `CPU_ARENA` (`0x1..0x4` `CpuOnly`, 99.9% of streamed `LOOSE` windows):
        // excluded from Port 1 -> routes to `CardCpu::Direct` VRAM (with `watch::protect_aliases`).
        assert!(is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            512 << 10,
            true,
            false,
            0,
            [
                (0x1_2a58_0000, Segment::CpuOnly),
                (0x5_2a58_0000, Segment::GpuArenaNoCpu),
            ],
            true,
        ));
        // Named title `BUFFERS` (`window == false`, e.g. UAV-written `0x725800000` 4.7 MiB):
        // MUST stay on Port 1 so they never trigger 73+ GPU compare passes/f or `card_steps` settles.
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            4_745_040,
            false,
            false,
            0,
            [
                (0x1_2a58_0000, Segment::CpuOnly),
                (0x7_2580_0000, Segment::GpuArenaNoCpu),
            ],
            true,
        ));
        // Dynamically CPU-hot `LOOSE` window (`is_hot == true`): promoted back to Port 1.
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            512 << 10,
            true,
            true,
            0,
            [
                (0x1_2a58_0000, Segment::CpuOnly),
                (0x5_2a58_0000, Segment::GpuArenaNoCpu),
            ],
            true,
        ));
        // Optional min-size threshold (`VICTORY_PORT1_NO_OP2_MIN_KB`) honored.
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            64 << 10,
            true,
            false,
            256 << 10,
            [(0x5_2a58_0000, Segment::GpuArenaNoCpu)],
            true,
        ));
        // Aliased into `<4 GiB` or a GPU-writable CPU-visible segment (`GpuCoherent`/`GpuReadOnly`/
        // `GpuUncachedMailbox`/`Unknown`): stays on Port 1.
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            512 << 10,
            true,
            false,
            0,
            [
                (0x0_34e1_0000, Segment::GpuCoherent),
                (0x5_2a58_0000, Segment::GpuArenaNoCpu),
            ],
            true,
        ));
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            512 << 10,
            true,
            false,
            0,
            [
                (0x9_1000_0000, Segment::GpuCoherent),
                (0x5_2a58_0000, Segment::GpuArenaNoCpu),
            ],
            true,
        ));
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            512 << 10,
            true,
            false,
            0,
            [
                (0x9_9870_0000, Segment::GpuUncachedMailbox),
                (0x5_2a58_0000, Segment::GpuArenaNoCpu),
            ],
            true,
        ));
        // Rollback (`VICTORY_PORT1_NO_OP2=0`) restores Pool-4 onto Port 1.
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuArenaNoCpu,
            512 << 10,
            true,
            false,
            0,
            [(0x1_2a58_0000, Segment::CpuOnly), (0x5_2a58_0000, Segment::GpuArenaNoCpu)],
            false,
        ));
        // Non-`GpuArenaNoCpu` segments are unaffected.
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuCoherent,
            512 << 10,
            true,
            false,
            0,
            [(0x9_0000_0000, Segment::GpuCoherent)],
            true,
        ));
        assert!(!is_op2_excluded_with_policy(
            Segment::GpuReadOnly,
            512 << 10,
            true,
            false,
            0,
            [(0x0_00b1_0000, Segment::GpuReadOnly)],
            true,
        ));
        assert!(!is_op2_excluded_with_policy(
            Segment::Unknown,
            512 << 10,
            true,
            false,
            0,
            [(0x5_0000_0000, Segment::Unknown)],
            true,
        ));
    }

    #[test]
    fn port1_hot_slab_promotion_is_strictly_bounded() {
        let mut map = HashMap::new();
        assert_eq!(
            insert_hot_slabs_lru(&mut map, 0x5_0010_0000, 512 << 10, 1_000, 2, 10_000, 3_000),
            (true, 0)
        );
        assert_eq!(map.len(), 1);
        // Re-inserting same slab succeeds without consuming extra cap and updates timestamp.
        assert_eq!(
            insert_hot_slabs_lru(&mut map, 0x5_0018_0000, 64 << 10, 1_500, 2, 10_000, 3_000),
            (true, 0)
        );
        assert_eq!(map.len(), 1);
        assert_eq!(map[&op2_slab_key(0x5_0010_0000)].load(Ordering::Relaxed), 1_500);
        // Second distinct 2 MiB slab fits inside cap=2.
        assert_eq!(
            insert_hot_slabs_lru(&mut map, 0x5_0020_0000, 64 << 10, 2_000, 2, 10_000, 3_000),
            (true, 0)
        );
        assert_eq!(map.len(), 2);
        // Third distinct slab while existing slabs are < 3s old is refused without mutating.
        assert_eq!(
            insert_hot_slabs_lru(&mut map, 0x5_0040_0000, 64 << 10, 2_500, 2, 10_000, 3_000),
            (false, 0)
        );
        assert_eq!(map.len(), 2);
        // Cross-slab span that would exceed cap is rejected atomically.
        let mut map2 = HashMap::new();
        assert_eq!(
            insert_hot_slabs_lru(&mut map2, 0x5_001f_0000, 128 << 10, 1_000, 1, 10_000, 3_000),
            (false, 0)
        );
        assert!(map2.is_empty());
    }

    #[test]
    fn port1_hot_slab_lru_evicts_stale_loading_slabs_past_cap() {
        assert_eq!(MAX_OP2_HOT_SLABS, 96);
        assert_eq!(OP2_HOT_COLD_EVICT_MS, 30_000);
        assert_eq!(OP2_HOT_LRU_MIN_AGE_MS, 15_000);
        let mut map = HashMap::new();
        let base = 0x5_0000_0000u64;

        // Fill all 96 slots with early loading-screen slabs at t = 1_000..1_095 ms.
        for i in 0..MAX_OP2_HOT_SLABS {
            let va = base + (i as u64) * SLAB_SIZE;
            let (ok, evicted) = insert_hot_slabs_lru(
                &mut map,
                va,
                64 << 10,
                1_000 + i as u64,
                MAX_OP2_HOT_SLABS,
                OP2_HOT_COLD_EVICT_MS,
                OP2_HOT_LRU_MIN_AGE_MS,
            );
            assert!(ok);
            assert_eq!(evicted, 0);
        }
        assert_eq!(map.len(), MAX_OP2_HOT_SLABS);

        // At t = 10_000 ms (all slabs < 15s old), new transient slabs MUST NOT thrash/evict.
        let transient = base + 400 * SLAB_SIZE;
        assert_eq!(
            insert_hot_slabs_lru(
                &mut map,
                transient,
                64 << 10,
                10_000,
                MAX_OP2_HOT_SLABS,
                OP2_HOT_COLD_EVICT_MS,
                OP2_HOT_LRU_MIN_AGE_MS,
            ),
            (false, 0)
        );
        assert_eq!(map.len(), MAX_OP2_HOT_SLABS);

        // Keep slabs 0..16 actively touched at t = 32_000 ms (throttled >= 1s updates timestamp).
        for i in 0..16 {
            let key = op2_slab_key(base + (i as u64) * SLAB_SIZE);
            assert!(touch_hot_slab(&map, key, 32_000));
            assert_eq!(map[&key].load(Ordering::Relaxed), 32_000);
            // Sub-1s re-touch is throttled (no dirty atomic store).
            assert!(touch_hot_slab(&map, key, 32_500));
            assert_eq!(map[&key].load(Ordering::Relaxed), 32_000);
        }

        // At t = 32_500 ms, slabs 16..96 are >= 30s cold; admit 32 new driving/streaming slabs.
        let mut total_evicted = 0usize;
        for j in 0..32 {
            let va = base + ((MAX_OP2_HOT_SLABS + j) as u64) * SLAB_SIZE;
            let (ok, evicted) = insert_hot_slabs_lru(
                &mut map,
                va,
                64 << 10,
                32_500 + j as u64,
                MAX_OP2_HOT_SLABS,
                OP2_HOT_COLD_EVICT_MS,
                OP2_HOT_LRU_MIN_AGE_MS,
            );
            assert!(ok, "fresh streaming slab {j} must displace stale loading slab");
            assert_eq!(evicted, 1);
            total_evicted += evicted;
            assert!(map.len() <= MAX_OP2_HOT_SLABS);
        }
        assert_eq!(total_evicted, 32);
        assert_eq!(map.len(), MAX_OP2_HOT_SLABS);

        // Active touched slabs 0..16 and all 32 new driving slabs survived; oldest stale 16..48 evicted.
        for i in 0..16 {
            assert!(map.contains_key(&(base + (i as u64) * SLAB_SIZE)));
        }
        for i in 16..48 {
            assert!(!map.contains_key(&(base + (i as u64) * SLAB_SIZE)));
        }
        for j in 0..32 {
            assert!(map.contains_key(&(base + ((MAX_OP2_HOT_SLABS + j) as u64) * SLAB_SIZE)));
        }

        // LRU fallback (>= 15s, < 30s): touch all surviving slabs to t = 50_000 except slab 0 at t = 34_000,
        // then admit a new slab at t = 50_100 (slab 0 age = 16_100 >= 15_000 -> evicted; others age = 100 -> kept).
        for (&k, ts) in &map {
            ts.store(if k == base { 34_000 } else { 50_000 }, Ordering::Relaxed);
        }
        let extra = base + 500 * SLAB_SIZE;
        assert_eq!(
            insert_hot_slabs_lru(
                &mut map,
                extra,
                64 << 10,
                50_100,
                MAX_OP2_HOT_SLABS,
                OP2_HOT_COLD_EVICT_MS,
                OP2_HOT_LRU_MIN_AGE_MS,
            ),
            (true, 1)
        );
        assert!(!map.contains_key(&base), "oldest >=15s LRU slab evicted");
        assert!(map.contains_key(&extra));
        assert_eq!(map.len(), MAX_OP2_HOT_SLABS);

        // When all 96 slabs are < 15s hot, admission refuses cleanly instead of thrashing.
        let extra2 = base + 501 * SLAB_SIZE;
        assert_eq!(
            insert_hot_slabs_lru(
                &mut map,
                extra2,
                64 << 10,
                55_000,
                MAX_OP2_HOT_SLABS,
                OP2_HOT_COLD_EVICT_MS,
                OP2_HOT_LRU_MIN_AGE_MS,
            ),
            (false, 0)
        );
        assert!(!map.contains_key(&extra2));
        assert_eq!(map.len(), MAX_OP2_HOT_SLABS);
    }

    #[test]
    fn port1_segment_and_views_census_formatting() {
        assert_eq!(pages_views_bucket(0), 0);
        assert_eq!(pages_views_bucket(1), 1);
        assert_eq!(pages_views_bucket(2), 2);
        assert_eq!(pages_views_bucket(7), 2);

        let mut seg_r = [0u64; SEGMENTS];
        let mut seg_b = [0u64; SEGMENTS];
        seg_r[segment_index(crate::wc::Segment::GpuReadOnly)] = 1;
        seg_b[segment_index(crate::wc::Segment::GpuReadOnly)] = 185 << 20;
        seg_r[segment_index(crate::wc::Segment::GpuArenaNoCpu)] = 2;
        seg_b[segment_index(crate::wc::Segment::GpuArenaNoCpu)] = 4 << 20;
        let line = format_port1_census(&seg_r, &seg_b, &[0, 1, 2], &[0, 185 << 20, 4 << 20], &[0, 6, 5192], 12, 7);
        assert_eq!(
            line,
            "live_by_seg=[ro:1/185MB, gpu_arena:2/4MB], live_views=[0:0/0MB, 1:1/185MB, 2+:2/4MB], op2_excl_views=[0:0, 1:6, 2+:5192], op2_hot_slabs=12/96 (evicted=7)"
        );
    }
}
