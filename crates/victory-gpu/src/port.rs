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
use std::sync::{Arc, LazyLock, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Memory as mem;

use crate::inplace::{OwnedView, Placed, cover, section_info, stretch};

const K64: u64 = 64 << 10;

/// Fixed slab granularity for committed file-backed sections: amortizes
/// `MapViewOfFile` + `OpenExistingHeapFromAddress1` across thousands of
/// scattered 64 KiB–512 KiB stretches inside the same physical section while
/// keeping WDDM NON_LOCAL shared-memory over-pinning minimal on 16 GB RAM PCs.
const SLAB_SIZE: u64 = 2 << 20;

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
    owner: Arc<OwnedView>,
}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());

/// Committed section slabs `(section_handle, slab_offset) -> OwnedView`, kept
/// warm across title VA remaps and retired only when the section itself dies.
static SLABS: LazyLock<Mutex<HashMap<(usize, u64), Arc<OwnedView>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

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

/// Whether `[at, at + len)` may be ported: in the title's 32-bit graphics
/// memory.
pub(crate) fn wanted(at: u64, len: u64) -> bool {
    on() && at.checked_add(len).is_some_and(|end| (end <= LOW || all()) && len > 0)
}

/// Title memory `[start, start + len)` in place, if [`wanted`] and the
/// memory is one stretch of a section: a buffer placed in the region's
/// heap. `None` leaves the caller to do what it did before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if !wanted(start, len) {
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

    // Fast path: already covered by an exact-stretch region (e.g. >8 MiB rings).
    let existing = {
        let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        regions
            .iter()
            .find(|r| r.start <= at && end <= r.end)
            .map(|r| (r.owner.clone(), at - r.start))
    };
    if let Some((owner, heap_off)) = existing {
        return place_in_owner(device, owner, heap_off, req_len, start - at);
    }

    let Some((first, bytes, section, offset)) = stretch(at as usize, req_len as usize) else {
        return Err((3, format!("not one stretch of a section: {:?}", cover(at as usize, req_len as usize))));
    };
    let (mut first, mut bytes, mut offset) = (first as u64, bytes as u64, offset);
    if !all() && first < LOW && first + bytes > LOW {
        bytes = LOW.saturating_sub(first);
    }
    if first > at || first + bytes < end || offset % K64 != 0 {
        return Err((3, format!("the stretch {first:#x}+{bytes:#x} does not hold it")));
    }

    // Committed file-backed sections: pool 8 MiB aligned section slabs so
    // thousands of 64 KiB–512 KiB stretches share a few hundred WDDM heaps
    // instead of hammering `MapViewOfFile` + `OpenExistingHeapFromAddress1`.
    let req_off = offset + (at - first);
    if req_len <= SLAB_SIZE
        && let Some((sec_bytes, true)) = section_info(section)
        && req_off / SLAB_SIZE == (req_off + req_len - 1) / SLAB_SIZE
    {
        let slab_off = (req_off / SLAB_SIZE) * SLAB_SIZE;
        let slab_len = SLAB_SIZE.min(sec_bytes.saturating_sub(slab_off));
        if slab_len >= (req_off - slab_off) + req_len {
            let owner = {
                let slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
                slabs.get(&(section, slab_off)).cloned()
            };
            let owner = match owner {
                Some(owner) => owner,
                None => {
                    let fresh = open_view_heap(device, first, section, slab_off, slab_len, true)?;
                    let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
                    match slabs.entry((section, slab_off)) {
                        std::collections::hash_map::Entry::Occupied(e) => {
                            let winner = e.get().clone();
                            drop(slabs);
                            // Duplicate raced open: drop immediately outside lock (unused).
                            drop(fresh);
                            winner
                        }
                        std::collections::hash_map::Entry::Vacant(e) => {
                            STATS[0].fetch_add(1, Ordering::Relaxed);
                            STATS[1].fetch_add(slab_len, Ordering::Relaxed);
                            e.insert(fresh.clone());
                            fresh
                        }
                    }
                }
            };
            expand_bounds(at, end);
            return place_in_owner(device, owner, req_off - slab_off, req_len, start - at);
        }
    }

    // Exact-stretch path (>8 MiB stretches, cross-slab requests, or SEC_RESERVE sections).
    if bytes > MOST {
        offset += at - first;
        (first, bytes) = (at, req_len);
    }
    if bytes > MOST {
        return Err((3, format!("{bytes:#x} bytes, over the most of a region")));
    }
    let fresh = open_view_heap(device, first, section, offset, bytes, false)?;
    let (owner, heap_off) = {
        let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = regions.iter().find(|r| r.start <= at && end <= r.end) {
            let winner = r.owner.clone();
            let off = at - r.start;
            drop(regions);
            drop(fresh);
            (winner, off)
        } else {
            regions.push(Region { start: first, end: first + bytes, owner: fresh.clone() });
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(bytes, Ordering::Relaxed);
            expand_bounds(first, first + bytes);
            (fresh, at - first)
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
    // Guard against over-pinning Shared GPU memory on 16 GB RAM PCs:
    // `OpenExistingHeapFromAddress1` pins `bytes` in WDDM NON_LOCAL shared budget.
    // Keep 64-bit allocations below 55% of shared budget (well under the 70%
    // `ram_tight` threshold) and reclaim idle slabs before refusing.
    let limit_pct: u64 = if first < LOW { 75 } else { 55 };
    if let Some([_, _, s_budget, s_used]) = crate::host::host().and_then(|h| h.video_memory())
        && s_budget > 0
        && s_used.saturating_add(bytes) > s_budget / 100 * limit_pct
    {
        trim_slabs();
        if let Some([_, _, s_budget, s_used]) = crate::host::host().and_then(|h| h.video_memory())
            && s_budget > 0
            && s_used.saturating_add(bytes) > s_budget / 100 * limit_pct
        {
            return Err((5, format!("shared GPU memory budget guard ({} + {} MB > {limit_pct}% of {} MB)", s_used >> 20, bytes >> 20, s_budget >> 20)));
        }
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

/// Drops any cached 2 MiB section slab or non-slab `port 1` region that no live
/// `Shadow` buffer or window currently references (`Arc::strong_count == 1`),
/// retiring its `OwnedView` so WDDM unpins the shared memory and `UnmapViewOfFile`
/// runs cleanly.
pub(crate) fn trim_slabs() {
    let mut retired: Vec<Arc<OwnedView>> = {
        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if slabs.is_empty() {
            Vec::new()
        } else {
            let idle_keys: Vec<(usize, u64)> = slabs
                .iter()
                .filter(|(_, owner)| Arc::strong_count(owner) == 1)
                .map(|(&k, _)| k)
                .collect();
            idle_keys.into_iter().filter_map(|k| slabs.remove(&k)).collect()
        }
    };
    {
        let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        if !regions.is_empty() {
            let before = regions.len();
            let mut kept = Vec::with_capacity(before);
            for r in regions.drain(..) {
                if Arc::strong_count(&r.owner) == 1 {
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

/// The runtime is closing `section`: retire every cached slab heap of it so
/// its views unmap once in-flight GPU work finishes and handle reuse cannot alias.
pub(crate) fn forget_section(section: usize) {
    let retired: Vec<Arc<OwnedView>> = {
        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(usize, u64)> = slabs.keys().copied().filter(|&(sec, _)| sec == section).collect();
        keys.into_iter().filter_map(|k| slabs.remove(&k)).collect()
    };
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
    tracing::info!(
        "renderer port 1 (VICTORY_PORT_CONSTANTS=1): {} regions of the title's graphics memory in place ({} MB), {} title buffers and windows placed in them \
         (no host copy, nothing sent up or fetched back for them); per frame on the CPU: {:.0} fills read out of them ({:.1} KB), {:.1} buffer copies \
         touching them ({:.1} KB); since the start refused: {} not one stretch of a section, {} not committed, {} by the host, {} no buffer; {} regions \
         forgotten (other pages mapped there)",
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
}
