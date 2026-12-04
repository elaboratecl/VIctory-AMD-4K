//! Diagnostics (`VICTORY_WC_STATS=1`): how much of what is copied up to the
//! card and back into title memory lies in memory the title asked for as
//! write-combined or uncached, which the console's CPU writes but does not
//! read back (as PC titles keep their per-frame rings in memory they only
//! write). XMem reports every protection the title asks for
//! ([`title_memory_protection`]); copies are counted by the title address
//! they start at, against the newest protection asked for there.
//!
//! Off, every call returns at once. On, a copy costs a read lock and a
//! map lookup.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// Kinds of title memory, by what the title asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Kind {
    /// No protection was ever noted there (host memory, or memory the
    /// runtime gave the title another way).
    Unknown = 0,
    /// Cached for the CPU (no write-combining or uncached bit).
    Cached = 1,
    /// The console's write-combined bit (0x400).
    WriteCombined = 2,
    /// The console's uncached bit (0x200).
    Uncached = 3,
}

const KINDS: usize = 4;
const NAMES: [&str; KINDS] = ["unknown", "cached", "write-combined", "uncached"];

/// Native UMA segment classification derived from XMem `flags` + `flProtect`.
/// Always recorded (independent of `VICTORY_WC_STATS` / `VICTORY_WC_NO_BACK`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Segment {
    Unknown = 0,
    CpuOnly = 1,
    GpuWriteCombined = 2,
    GpuReadOnly = 3,
    GpuCoherent = 4,
    GpuUncachedMailbox = 5,
    GpuArenaNoCpu = 6,
    GpuTransientPool = 7,
}

/// The console's protection bits for how CPU and GPU reach memory.
const PAGE_NOACCESS_LOW: u32 = 0x1;
const UNCACHED: u32 = 0x200;
const WRITE_COMBINED: u32 = 0x400;
const GPU_ARENA_BIT: u32 = 0x800;
const GRAPHICS_READONLY: u32 = 0x1000;
const GRAPHICS_READWRITE: u32 = 0x2000;
const GRAPHICS_EXECUTE_READ: u32 = 0x8000;
const GRAPHICS_COHERENT: u32 = 0x20000;
const GRAPHICS_NOCACHE: u32 = 0x40000;
/// XMem `flags` bit indicating GPU-visible memory (`MEM_GRAPHICS`).
const XMEM_MEM_GRAPHICS: u64 = 0x2;
/// XMem `flags` bit indicating `<4 GiB` 32-bit address space (`ADDRESS_32BIT`).
const XMEM_ADDRESS_32BIT: u64 = 0x4;
/// Synthetic flag bit set by `xmem` when `XMemVirtualAlloc` reserves or
/// replaces a 64 KiB placeholder (console flags only use bits 0..31).
const XMEM_PLACEHOLDER_BIT: u64 = 1u64 << 63;
/// Minimum reservation size (`1 GiB`) for Pool 2 GPU-only transient placeholders.
const TRANSIENT_POOL_MIN_BYTES: usize = 1usize << 30;

/// Dynamically detected Zone-2 descriptor ring `[start, end)` below 4 GiB
/// (`flProtect == 0x8404` / `PAGE_GRAPHICS_EXECUTE_READ` without `GPU_RW`).
static ZONE2_START: AtomicU64 = AtomicU64::new(0);
static ZONE2_END: AtomicU64 = AtomicU64::new(0);

/// Returns the detected `<4 GiB` Zone-2 transient descriptor ring `[start, end)`
/// if the title registered one via `XMemVirtualAlloc` (`flProtect & 0x8000 != 0`).
pub(crate) fn zone2_range() -> Option<(u64, u64)> {
    let end = ZONE2_END.load(Ordering::Acquire);
    let start = ZONE2_START.load(Ordering::Acquire);
    (start != 0 && end > start).then_some((start, end))
}

/// Whether title memory stats or `no_back` are active.
/// Protection/segment metadata in [`ranges`] is always recorded regardless.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_STATS").is_some_and(|v| v == "1") || no_back())
}

/// `VICTORY_WC_NO_BACK=1` (off by default): what shaders write into title
/// memory the title asked for as write-combined is not copied back into it.
/// The card's side keeps it, as a PC title keeps what its GPU writes: the
/// console's CPU does not read such memory back (belorx_8: all 46 MB a frame
/// of the copy-back went there). Such a range is not declared as written at
/// all (no snapshot, no compare, no copy back); it is noted as the card's
/// ([`crate::shadow::Shadow::card_owns`]) so that a refresh of a copy whose
/// writes are not watched does not put the title's old bytes over it.
/// Where the copy is watched, pages the CPU writes are still sent up: its
/// newer bytes win, as they do today.
///
/// Ranges under `VICTORY_WC_NO_BACK_MIN_KB` (64 by default) are copied back
/// as before: the few results the title's CPU does read (the walls'
/// culling, small read-outs) are small.
pub(crate) fn no_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

fn no_back_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64) << 10
    })
}

/// Whether write-combined sub-ranges inside mixed copies (such as the 47 MiB
/// `0x2404` part of the 32-bit graphics heap inside a 147 MiB GPU read-write
/// copy) are left on the card when [`no_back`] is on
/// (`VICTORY_WC_SUBRANGE_NO_BACK`, on unless `0`).
pub(crate) fn subrange_no_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_SUBRANGE_NO_BACK").is_none_or(|v| v != "0"))
}

/// Declared writes left to the card ([`skip_back`]) and small ones kept,
/// in declared bytes (not bytes shaders changed); then refreshes that left
/// such ranges out because the memory is not watched (what the CPU wrote
/// there does not go up: [`unwatched`]), and their bytes; and bytes left to
/// a copy that is not in the card's memory ([`uncarded`]). Taken by
/// [`take`].
/// Then bytes kept as before because the copy is not known to be
/// write-watched, or is not in the card's memory ([`skip_back`]).
static SKIPPED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Whether copies the card keeps ranges of send up only the dwords the
/// title changed (`VICTORY_WC_KEEP_STORES=1`; off: the parts written
/// since, whole, as for any copy). Whole, a part the CPU wrote in part goes
/// up with title memory's older bytes beside the CPU's, over what shaders
/// wrote there; dword by dword, a value the title writes over the same
/// value is not seen (a counter the CPU sets back to what title memory
/// still holds stays as the shaders left it).
pub(crate) fn keep_stores() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_KEEP_STORES").is_some_and(|v| v == "1"))
}

/// A refresh left out `bytes` the card keeps, the memory not being watched.
pub(crate) fn unwatched(bytes: u64) {
    SKIPPED[4].fetch_add(1, Ordering::Relaxed);
    SKIPPED[5].fetch_add(bytes, Ordering::Relaxed);
}

/// `bytes` were left to a copy in host memory, where a refresh of a part
/// the CPU wrote goes over what shaders wrote beside it.
pub(crate) fn uncarded(bytes: u64) {
    SKIPPED[6].fetch_add(bytes, Ordering::Relaxed);
}

/// Splits a shader-write declaration `[address, address + len)` into
/// write-combined parts that stay on the card (`on_wc`) and the remaining
/// parts that still need copy-back (`on_back`).
///
/// Whole-range write-combined declarations leave the whole range on the card;
/// when [`subrange_no_back`] is on, mixed copies (e.g. a 147 MiB copy spanning
/// a 47 MiB `0x2404` WC region and a 100 MiB `0x2004` cached region) leave the
/// qualifying WC sub-ranges (`>= no_back_min()`) on the card and emit only the
/// non-WC gaps to `on_back`, without hot-path heap allocations.
pub(crate) fn split_for_back(
    address: usize,
    len: usize,
    carded: bool,
    watched: bool,
    on_wc: impl FnMut(usize, usize),
    on_back: impl FnMut(usize, usize),
) {
    split_for_back_inner(
        address,
        len,
        carded,
        watched,
        no_back(),
        subrange_no_back(),
        no_back_min(),
        on_wc,
        on_back,
    );
}

#[allow(clippy::too_many_arguments)]
fn split_for_back_inner(
    address: usize,
    len: usize,
    carded: bool,
    watched: bool,
    enabled: bool,
    subrange: bool,
    min_bytes: usize,
    mut on_wc: impl FnMut(usize, usize),
    mut on_back: impl FnMut(usize, usize),
) {
    if !enabled || len == 0 || !ANY_WC.load(Ordering::Relaxed) {
        if len != 0 {
            on_back(address, len);
        }
        return;
    }
    let end = address.saturating_add(len);
    if address >= end {
        return;
    }
    // Collect qualifying WC intervals clipped to `[address, end)` in one read
    // lock, merging adjacent intervals with the same transient-pool status so
    // split placeholders join cleanly. `Segment::GpuTransientPool` uses
    // `min_bytes = 0` (eliminating `<64 KiB` Pool 2 copy-backs without touching
    // `0x42404` mailboxes or general WC regions).
    let mut inline = [(0usize, 0usize, false); 8];
    let mut inline_len = 0usize;
    let mut overflow: Vec<(usize, usize, bool)> = Vec::new();
    let mut any_transient = false;
    let (whole_wc_any_size, all_transient) = {
        let map = ranges().read().unwrap_or_else(|e| e.into_inner());
        let first = map
            .range(..address)
            .next_back()
            .filter(|(_, (e, _, _))| *e > address);
        let mut covered_to = address;
        let mut transient_covered_to = address;
        for (&s, &(e, k, seg)) in first.into_iter().chain(map.range(address..end)) {
            if k != Kind::WriteCombined
                || seg == Segment::GpuUncachedMailbox
                || seg == Segment::CpuOnly
            {
                continue;
            }
            let cs = s.max(address);
            let ce = e.min(end);
            if cs >= ce {
                continue;
            }
            let is_transient = seg == Segment::GpuTransientPool;
            if cs <= covered_to {
                covered_to = covered_to.max(ce);
            }
            if is_transient && cs <= transient_covered_to {
                transient_covered_to = transient_covered_to.max(ce);
            }
            let seg_min = if is_transient { 0 } else { min_bytes };
            // In sub-range mode require non-transient registered WC regions to
            // be at least `min_bytes` so tiny WC allocations are never skipped.
            if e - s < seg_min && (cs > address || ce < end) {
                continue;
            }
            any_transient |= is_transient;
            let last_mut = if !overflow.is_empty() {
                overflow.last_mut()
            } else if inline_len > 0 {
                Some(&mut inline[inline_len - 1])
            } else {
                None
            };
            if let Some(prev) = last_mut
                && cs <= prev.1
                && prev.2 == is_transient
            {
                prev.1 = prev.1.max(ce);
            } else if overflow.is_empty() && inline_len < inline.len() {
                inline[inline_len] = (cs, ce, is_transient);
                inline_len += 1;
            } else {
                if overflow.is_empty() {
                    overflow.extend_from_slice(&inline[..inline_len]);
                }
                overflow.push((cs, ce, is_transient));
            }
        }
        (covered_to >= end, transient_covered_to >= end)
    };

    if len < min_bytes && !any_transient {
        if whole_wc_any_size {
            SKIPPED[2].fetch_add(1, Ordering::Relaxed);
            SKIPPED[3].fetch_add(len as u64, Ordering::Relaxed);
        }
        on_back(address, len);
        return;
    }

    let wc_slice: &[(usize, usize, bool)] = if !overflow.is_empty() {
        &overflow
    } else {
        &inline[..inline_len]
    };

    if !carded || !watched {
        if whole_wc_any_size {
            SKIPPED[if carded { 7 } else { 8 }].fetch_add(len as u64, Ordering::Relaxed);
        }
        on_back(address, len);
        return;
    }

    if wc_slice.is_empty() {
        on_back(address, len);
        return;
    }

    if !subrange {
        if whole_wc_any_size && (len >= min_bytes || all_transient) {
            SKIPPED[0].fetch_add(1, Ordering::Relaxed);
            SKIPPED[1].fetch_add(len as u64, Ordering::Relaxed);
            on_wc(address, len);
        } else {
            if whole_wc_any_size && len < min_bytes {
                SKIPPED[2].fetch_add(1, Ordering::Relaxed);
                SKIPPED[3].fetch_add(len as u64, Ordering::Relaxed);
            }
            on_back(address, len);
        }
        return;
    }

    let mut cursor = address;
    for &(wf, wt, is_transient) in wc_slice {
        let seg_min = if is_transient { 0 } else { min_bytes };
        // Keep non-transient sub-range clips below `min_bytes` unless the whole
        // declaration is WC and meets `seg_min`.
        if !(whole_wc_any_size && len >= seg_min) && wt - wf < seg_min {
            continue;
        }
        if wf > cursor {
            on_back(cursor, wf - cursor);
        }
        SKIPPED[0].fetch_add(1, Ordering::Relaxed);
        SKIPPED[1].fetch_add((wt - wf) as u64, Ordering::Relaxed);
        on_wc(wf, wt - wf);
        cursor = cursor.max(wt);
    }
    if cursor < end {
        on_back(cursor, end - cursor);
    }
}

/// A set of disjoint `[start, end)` ranges, joined where they touch.
#[derive(Default)]
pub(crate) struct Ranges(BTreeMap<usize, usize>);

impl Ranges {
    pub(crate) fn add(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let (mut from, mut to) = (from, to);
        // One that starts before and reaches `from` is joined.
        if let Some((&s, &e)) = self.0.range(..=from).next_back()
            && e >= from
        {
            if e >= to {
                return;
            }
            from = s;
        }
        let inside: Vec<usize> = self.0.range(from..=to).map(|(&s, _)| s).collect();
        for s in inside {
            if let Some(e) = self.0.remove(&s) {
                to = to.max(e);
            }
        }
        self.0.insert(from, to);
    }

    /// The ranges that overlap `[from, to)`.
    pub(crate) fn overlapping(&self, from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let first = self.0.range(..from).next_back().filter(|(_, e)| **e > from).map(|(&s, &e)| (s, e));
        first.into_iter().chain(self.0.range(from..to).map(|(&s, &e)| (s, e)))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Takes `[from, to)` out, cutting the ranges it overlaps.
    pub(crate) fn remove(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let cut: Vec<(usize, usize)> = self.overlapping(from, to).collect();
        for (s, e) in cut {
            self.0.remove(&s);
            if s < from {
                self.0.insert(s, from);
            }
            if e > to {
                self.0.insert(to, e);
            }
        }
    }

    /// Whether all of `[from, to)` is in the set.
    pub(crate) fn covers(&self, from: usize, to: usize) -> bool {
        from >= to || self.0.range(..=from).next_back().is_some_and(|(_, &e)| e >= to)
    }

    pub(crate) fn contains(&self, at: usize) -> bool {
        self.0.range(..=at).next_back().is_some_and(|(_, &e)| e > at)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.0.iter().map(|(&s, &e)| (s, e))
    }
}

/// Start of a range -> (end, kind, segment); ranges never overlap.
fn ranges() -> &'static RwLock<BTreeMap<usize, (usize, Kind, Segment)>> {
    static RANGES: OnceLock<RwLock<BTreeMap<usize, (usize, Kind, Segment)>>> = OnceLock::new();
    RANGES.get_or_init(|| RwLock::new(BTreeMap::new()))
}

fn kind_of_protection(protect: u32) -> Kind {
    // CRITICAL: check `PAGE_GRAPHICS_NOCACHE` (0x40000, e.g. `0x42404` fence
    // mailbox) BEFORE `WRITE_COMBINED` (0x400) so CPU↔GPU fence mailboxes are
    // never misclassified as write-combined `no_back`.
    if protect & GRAPHICS_NOCACHE != 0 {
        Kind::Uncached
    } else if protect & WRITE_COMBINED != 0 {
        Kind::WriteCombined
    } else if protect & UNCACHED != 0 {
        Kind::Uncached
    } else {
        Kind::Cached
    }
}

fn classify_protection(protect: u32, flags: u64, len: usize) -> (Kind, Segment) {
    // 1. `PAGE_GRAPHICS_NOCACHE` (0x42404 fence / WaitForMemoryValue mailbox): ALWAYS first.
    if protect & GRAPHICS_NOCACHE != 0 {
        return (Kind::Uncached, Segment::GpuUncachedMailbox);
    }
    let raw_flags = flags & !XMEM_PLACEHOLDER_BIT;
    // 2. Pure CPU-only memory (`flags != 0 && flags & MEM_GRAPHICS == 0`, e.g. 0x181/0x21).
    if raw_flags != 0 && (raw_flags & XMEM_MEM_GRAPHICS) == 0 {
        let k = if protect & UNCACHED != 0 { Kind::Uncached } else { Kind::Cached };
        return (k, Segment::CpuOnly);
    }
    // 3. Pure Op-2 `GPU_ARENA` (`0x0801`: `GPU_ARENA_BIT` + CPU `PAGE_NOACCESS`).
    if (protect & GPU_ARENA_BIT) != 0 && (protect & 0xff) == PAGE_NOACCESS_LOW {
        return (kind_of_protection(protect), Segment::GpuArenaNoCpu);
    }
    // 4. Coherent Onion (0x22004).
    if protect & GRAPHICS_COHERENT != 0 {
        return (Kind::Cached, Segment::GpuCoherent);
    }
    // 5. GPU Read-Only / Execute-Read without GPU_RW (`0x1004`/`0x1404`/`0x8404`).
    if (protect & (GRAPHICS_READONLY | GRAPHICS_EXECUTE_READ)) != 0
        && (protect & GRAPHICS_READWRITE) == 0
    {
        return (kind_of_protection(protect), Segment::GpuReadOnly);
    }
    // 6. Pure GPU Write-Combined RW (`0x2404`, `!0x40000`, `!0x20000`).
    // Pool 2 (`protect == 0x2404`, `size >= 1 GiB` 64-bit GPU placeholder, e.g. `flags=0x23`/`0x283`)
    // is tagged `GpuTransientPool` so `split_for_back_inner` uses `min_bytes = 0`.
    if (protect & (GRAPHICS_READWRITE | WRITE_COMBINED)) == (GRAPHICS_READWRITE | WRITE_COMBINED) {
        if (flags & XMEM_PLACEHOLDER_BIT) != 0
            && protect == (GRAPHICS_READWRITE | WRITE_COMBINED | 0x4)
            && len >= TRANSIENT_POOL_MIN_BYTES
            && (raw_flags & XMEM_MEM_GRAPHICS) != 0
            && (raw_flags & XMEM_ADDRESS_32BIT) == 0
        {
            return (Kind::WriteCombined, Segment::GpuTransientPool);
        }
        return (Kind::WriteCombined, Segment::GpuWriteCombined);
    }
    // 7. Cached/Uncached GPU-RW (`0x2004`/`0x2204`).
    if protect & GRAPHICS_READWRITE != 0 {
        return (kind_of_protection(protect), Segment::GpuCoherent);
    }
    (kind_of_protection(protect), Segment::Unknown)
}

/// Whether any `Kind::WriteCombined` entry has been recorded in [`ranges`].
static ANY_WC: AtomicBool = AtomicBool::new(false);
/// Whether any `Segment::GpuArenaNoCpu` (`0x0801`) entry has been recorded in [`ranges`].
static ANY_GPU_ARENA_NO_CPU: AtomicBool = AtomicBool::new(false);

/// The title asked for `[at, at + len)` with console `protect` and XMem `flags`.
/// Always recorded so UMA segment classification works even when `VICTORY_WC_STATS=0`.
pub fn title_memory_protection_tagged(at: usize, len: usize, protect: u32, flags: u64) {
    if at == 0 || len == 0 {
        return;
    }
    let (kind, mut segment) = classify_protection(protect, flags, len);
    let end = at.saturating_add(len);
    {
        let mut map = ranges().write().unwrap_or_else(|e| e.into_inner());
        // Preserve `GpuTransientPool` when the title splits a Pool 2 placeholder
        // with `MEM_REPLACE_PLACEHOLDER` and re-applies `0x2404` on a `<1 GiB` sub-range.
        if (flags & XMEM_PLACEHOLDER_BIT) != 0
            && segment == Segment::GpuWriteCombined
            && map
                .range(..=at)
                .next_back()
                .is_some_and(|(_, &(e, _, seg))| e >= end && seg == Segment::GpuTransientPool)
        {
            segment = Segment::GpuTransientPool;
        }
        insert(&mut map, at, end, kind, segment);
    }
    if kind == Kind::WriteCombined && segment != Segment::GpuUncachedMailbox && segment != Segment::CpuOnly {
        ANY_WC.store(true, Ordering::Relaxed);
    }
    if segment == Segment::GpuArenaNoCpu {
        ANY_GPU_ARENA_NO_CPU.store(true, Ordering::Relaxed);
    }
    // Dynamically capture the `<4 GiB` Zone-2 transient descriptor/CBV ring
    // (`flProtect & 0x8000 != 0 && & 0x2000 == 0`, e.g. `0x8404` at `0x3050000`).
    if (protect & GRAPHICS_EXECUTE_READ) != 0
        && (protect & GRAPHICS_READWRITE) == 0
        && at < (1usize << 32)
        && end <= (1usize << 32)
    {
        ZONE2_START.store(at as u64, Ordering::Relaxed);
        ZONE2_END.store(end as u64, Ordering::Release);
    }
}

/// The title asked for `[at, at + len)` with the console's `protect`
/// (reserved, committed or allocated): the newest word on that range.
pub fn title_memory_protection(at: usize, len: usize, protect: u32) {
    title_memory_protection_tagged(at, len, protect, XMEM_MEM_GRAPHICS);
}

/// Forgets any recorded memory protection overlapping `[at, at + len)` when
/// title virtual memory is freed or decommitted so stale write-combined marks
/// never outlive their allocation.
pub(crate) fn forget(at: usize, len: usize) {
    if at == 0 || len == 0 {
        return;
    }
    remove(&mut ranges().write().unwrap_or_else(|e| e.into_inner()), at, at.saturating_add(len));
}

/// Removes `[from, to)` from `map`, trimming overlapping ranges.
fn remove(map: &mut BTreeMap<usize, (usize, Kind, Segment)>, from: usize, to: usize) {
    if from >= to {
        return;
    }
    if let Some((&start, &(end, k, seg))) = map.range(..from).next_back()
        && end > from
    {
        map.insert(start, (from, k, seg));
        if end > to {
            map.insert(to, (end, k, seg));
        }
    }
    let inside: Vec<usize> = map.range(from..to).map(|(&s, _)| s).collect();
    for start in inside {
        if let Some((end, k, seg)) = map.remove(&start)
            && end > to
        {
            map.insert(to, (end, k, seg));
        }
    }
}

/// Puts `[from, to)` as `(kind, segment)`, cutting what it overlaps.
fn insert(map: &mut BTreeMap<usize, (usize, Kind, Segment)>, from: usize, to: usize, kind: Kind, segment: Segment) {
    remove(map, from, to);
    map.insert(from, (to, kind, segment));
}

pub(crate) fn kind(address: usize) -> Kind {
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    match map.range(..=address).next_back() {
        Some((_, &(end, k, _))) if address < end => k,
        _ => Kind::Unknown,
    }
}

/// Returns the native UMA [`Segment`] recorded at `address`.
#[allow(dead_code)]
pub(crate) fn segment(address: usize) -> Segment {
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    match map.range(..=address).next_back() {
        Some((_, &(end, _, seg))) if address < end => seg,
        _ => Segment::Unknown,
    }
}

/// True iff `[address, address + len)` lies entirely inside pure GPU
/// write-combined RW (`0x2404`, `!0x40000`, `!0x20000`) memory.
pub(crate) fn is_pure_wc_gpu_rw(address: usize, len: usize) -> bool {
    if len == 0 || !ANY_WC.load(Ordering::Relaxed) {
        return false;
    }
    let end = address.saturating_add(len);
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    let mut covered = address;
    let first = map
        .range(..=address)
        .next_back()
        .filter(|(_, (e, _, _))| *e > address);
    for (&s, &(e, _, seg)) in first.into_iter().chain(map.range(address.saturating_add(1)..end)) {
        if !matches!(seg, Segment::GpuWriteCombined | Segment::GpuTransientPool) || s > covered {
            return false;
        }
        covered = covered.max(e);
        if covered >= end {
            return true;
        }
    }
    false
}

/// True iff `[address, address + len)` lies entirely inside pure Op-2
/// `GPU_ARENA` (`0x0801`, CPU `PAGE_NOACCESS` on console).
pub(crate) fn is_gpu_arena_no_cpu(address: usize, len: usize) -> bool {
    if len == 0 || !ANY_GPU_ARENA_NO_CPU.load(Ordering::Relaxed) {
        return false;
    }
    let end = address.saturating_add(len);
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    let mut covered = address;
    let first = map
        .range(..=address)
        .next_back()
        .filter(|(_, (e, _, _))| *e > address);
    for (&s, &(e, _, seg)) in first.into_iter().chain(map.range(address.saturating_add(1)..end)) {
        if seg != Segment::GpuArenaNoCpu || s > covered {
            return false;
        }
        covered = covered.max(e);
        if covered >= end {
            return true;
        }
    }
    false
}

/// Bytes copied up to the card (refreshes, copies, fills), by kind, and
/// what of them were counted.
static UP: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Bytes put back into title memory from what shaders wrote, by kind.
static BACK: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// `bytes` of title memory at `address` were copied up.
pub(crate) fn up(address: usize, bytes: u64) {
    if on() && bytes != 0 {
        UP[kind(address) as usize].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// `bytes` were put back into title memory at `address`.
pub(crate) fn back(address: usize, bytes: u64) {
    if on() && bytes != 0 {
        BACK[kind(address) as usize].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// MB per frame, by kind, copied up and copied back.
pub(crate) type Sample = Option<([f64; KINDS], [f64; KINDS], [f64; 9])>;

/// Takes the counters as the frame-rate line takes its own (every second,
/// over the same frames), so that the line printed beside it matches it.
pub(crate) fn take(frames: f64) -> Sample {
    if !on() {
        return None;
    }
    let take = |a: &[AtomicU64; KINDS]| -> [f64; KINDS] {
        std::array::from_fn(|i| a[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames.max(1.0))
    };
    let per_frame = |v: u64| v as f64 / frames.max(1.0);
    let skipped = std::array::from_fn(|i| per_frame(SKIPPED[i].swap(0, Ordering::Relaxed)));
    Some((take(&UP), take(&BACK), skipped))
}

/// With the frame-rate line: what [`take`] took, and the title memory
/// noted of each kind.
pub(crate) fn log(sample: Sample) {
    let Some((up, back, skipped)) = sample else {
        return;
    };
    let mut noted = [0u64; KINDS];
    for (start, (end, k, _)) in ranges().read().unwrap_or_else(|e| e.into_inner()).iter() {
        noted[*k as usize] += (end - start) as u64;
    }
    let part = |v: &[f64; KINDS]| {
        (0..KINDS).map(|i| format!("{} {:.1}", NAMES[i], v[i])).collect::<Vec<_>>().join(", ")
    };
    tracing::info!(
        "title memory by what the title asked for (VICTORY_WC_STATS), MB per frame: copied up {}; copied back {}; \
         noted so far: {}",
        part(&up),
        part(&back),
        (0..KINDS).skip(1).map(|i| format!("{} {} MB", NAMES[i], noted[i] >> 20)).collect::<Vec<_>>().join(", ")
    );
    if no_back() {
        let [n, bytes, small, small_bytes, unwatched, unwatched_bytes, uncarded, kept_unwatched, kept_uncarded] = skipped;
        tracing::info!(
            "shaders' writes into write-combined title memory left on the card (VICTORY_WC_NO_BACK, under {} KiB kept), \
             per frame: {n:.0} declarations, {:.0} MB declared (a range counted each time it is declared); \
             small ones kept and copied back as before: {small:.0}, {:.1} MB declared; \
             refreshes that left them out, the memory not watched: {unwatched:.1}, {:.2} MB; \
             left to copies not in the card's memory: {:.2} MB; \
             kept as before, the copy not known to be watched: {:.1} MB, not in the card's memory: {:.1} MB declared",
            no_back_min() >> 10,
            bytes / 1e6,
            small_bytes / 1e6,
            unwatched_bytes / 1e6,
            uncarded / 1e6,
            kept_unwatched / 1e6,
            kept_uncarded / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newest_protection_wins_and_cuts_older_ranges() {
        let mut map = BTreeMap::new();
        insert(&mut map, 0x1000, 0x9000, Kind::Cached, Segment::GpuCoherent);
        insert(&mut map, 0x3000, 0x5000, Kind::WriteCombined, Segment::GpuWriteCombined);
        let got: Vec<_> = map.iter().map(|(&s, &(e, k, _))| (s, e, k)).collect();
        assert_eq!(
            got,
            [(0x1000, 0x3000, Kind::Cached), (0x3000, 0x5000, Kind::WriteCombined), (0x5000, 0x9000, Kind::Cached)]
        );
        insert(&mut map, 0x2000, 0x6000, Kind::Uncached, Segment::GpuUncachedMailbox);
        let got: Vec<_> = map.iter().map(|(&s, &(e, k, _))| (s, e, k)).collect();
        assert_eq!(got, [(0x1000, 0x2000, Kind::Cached), (0x2000, 0x6000, Kind::Uncached), (0x6000, 0x9000, Kind::Cached)]);
    }

    #[test]
    fn ranges_remove_cuts_and_cover() {
        let mut r = Ranges::default();
        r.add(0, 100);
        r.add(200, 300);
        r.remove(50, 250);
        assert_eq!(r.iter().collect::<Vec<_>>(), vec![(0, 50), (250, 300)]);
        assert!(r.covers(10, 50) && !r.covers(10, 51) && r.covers(260, 300));
        assert!(r.contains(0) && !r.contains(50) && r.contains(299) && !r.contains(300));
        r.remove(0, 1000);
        assert!(r.is_empty());
    }

    #[test]
    fn ranges_join_and_answer_overlaps() {
        let mut r = Ranges::default();
        r.add(10, 20);
        r.add(30, 40);
        r.add(20, 25);
        r.add(12, 15);
        assert_eq!(r.0.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), [(10, 25), (30, 40)]);
        assert_eq!(r.overlapping(0, 11).collect::<Vec<_>>(), [(10, 25)]);
        assert_eq!(r.overlapping(25, 30).collect::<Vec<_>>(), Vec::<(usize, usize)>::new());
        assert_eq!(r.overlapping(24, 31).collect::<Vec<_>>(), [(10, 25), (30, 40)]);
        r.add(5, 50);
        assert_eq!(r.0.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), [(5, 50)]);
    }

    #[test]
    fn protection_bits_pick_the_kind() {
        assert_eq!(kind_of_protection(0x2404), Kind::WriteCombined);
        assert_eq!(kind_of_protection(0x2204), Kind::Uncached);
        assert_eq!(kind_of_protection(0x22004), Kind::Cached);
        // CRITICAL: 0x42404 (PAGE_GRAPHICS_NOCACHE fence mailbox) MUST NOT be WriteCombined.
        assert_eq!(kind_of_protection(0x42404), Kind::Uncached);
        assert_eq!(classify_protection(0x42404, 0x283, 2 << 30), (Kind::Uncached, Segment::GpuUncachedMailbox));
        assert_eq!(classify_protection(0x42404, 0x283 | XMEM_PLACEHOLDER_BIT, 2 << 30), (Kind::Uncached, Segment::GpuUncachedMailbox));
        assert_eq!(classify_protection(0x2404, 0x283, 211 << 20), (Kind::WriteCombined, Segment::GpuWriteCombined));
        assert_eq!(classify_protection(0x2404, 0x23 | XMEM_PLACEHOLDER_BIT, 1790 << 20), (Kind::WriteCombined, Segment::GpuTransientPool));
        assert_eq!(classify_protection(0x2404, 0x283 | XMEM_PLACEHOLDER_BIT, 1790 << 20), (Kind::WriteCombined, Segment::GpuTransientPool));
        assert_eq!(classify_protection(0x2404, 0x27 | XMEM_PLACEHOLDER_BIT, 1790 << 20), (Kind::WriteCombined, Segment::GpuWriteCombined));
        assert_eq!(classify_protection(0x0801, 0x23 | XMEM_PLACEHOLDER_BIT, 1 << 30), (Kind::Cached, Segment::GpuArenaNoCpu));
        assert_eq!(classify_protection(0x22004, 0x183, 64 << 20), (Kind::Cached, Segment::GpuCoherent));
        assert_eq!(classify_protection(0x8404, 0x27, 27 << 20), (Kind::WriteCombined, Segment::GpuReadOnly));
        assert_eq!(classify_protection(0x0004, 0x181, 64 << 20), (Kind::Cached, Segment::CpuOnly));
        assert_eq!(classify_protection(0x0404, 0x181, 64 << 20), (Kind::Cached, Segment::CpuOnly));
    }

    #[test]
    fn transient_pool_skips_small_writes_without_touching_mailbox() {
        let base = 0x7d00_0000_0000usize;
        let pool_len = 1790 << 20;
        {
            let mut map = ranges().write().unwrap_or_else(|e| e.into_inner());
            insert(&mut map, base, base + pool_len, Kind::WriteCombined, Segment::GpuTransientPool);
            insert(&mut map, base + pool_len, base + pool_len + 65536, Kind::Uncached, Segment::GpuUncachedMailbox);
        }
        ANY_WC.store(true, Ordering::Relaxed);

        let mut wc_parts = Vec::new();
        let mut back_parts = Vec::new();
        // `<64 KiB` write inside Pool 2 `GpuTransientPool` stays on card (`min_bytes = 0`).
        split_for_back_inner(
            base + (4 << 20),
            4096,
            true,
            true,
            true,
            true,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert_eq!(wc_parts, vec![(base + (4 << 20), 4096)]);
        assert!(back_parts.is_empty());

        // `0x42404` mailbox right next door is NEVER skipped.
        wc_parts.clear();
        back_parts.clear();
        split_for_back_inner(
            base + pool_len,
            4096,
            true,
            true,
            true,
            true,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert!(wc_parts.is_empty());
        assert_eq!(back_parts, vec![(base + pool_len, 4096)]);

        remove(&mut ranges().write().unwrap_or_else(|e| e.into_inner()), base, base + pool_len + 65536);
    }

    #[test]
    fn split_for_back_excludes_wc_subranges_inside_mixed_copy_and_forgets_on_free() {
        let base = 0x7c00_0000_0000usize;
        let mib = 1024 * 1024;
        // Model the 5-part 185 MiB 32-bit graphics heap:
        // [0..10M)   0x1004 Cached
        // [10..11M)  0x1404 WC
        // [11..38M)  0x8404 WC
        // [38..85M)  0x2404 WC
        // [85..185M) 0x2004 Cached
        {
            let mut map = ranges().write().unwrap_or_else(|e| e.into_inner());
            insert(&mut map, base, base + 10 * mib, Kind::Cached, Segment::GpuReadOnly);
            insert(&mut map, base + 10 * mib, base + 11 * mib, Kind::WriteCombined, Segment::GpuReadOnly);
            insert(&mut map, base + 11 * mib, base + 38 * mib, Kind::WriteCombined, Segment::GpuReadOnly);
            insert(&mut map, base + 38 * mib, base + 85 * mib, Kind::WriteCombined, Segment::GpuWriteCombined);
            insert(&mut map, base + 85 * mib, base + 185 * mib, Kind::Cached, Segment::GpuCoherent);
        }
        ANY_WC.store(true, Ordering::Relaxed);

        let mut wc_parts = Vec::new();
        let mut back_parts = Vec::new();
        // 147 MiB mixed GPU-RW copy spanning 47 MiB 0x2404 WC + 100 MiB 0x2004 Cached.
        split_for_back_inner(
            base + 38 * mib,
            147 * mib,
            true,
            true,
            true,
            true,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert_eq!(wc_parts, vec![(base + 38 * mib, 47 * mib)]);
        assert_eq!(back_parts, vec![(base + 85 * mib, 100 * mib)]);

        // With sub-range mode disabled, the mixed copy falls back whole.
        wc_parts.clear();
        back_parts.clear();
        split_for_back_inner(
            base + 38 * mib,
            147 * mib,
            true,
            true,
            true,
            false,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert!(wc_parts.is_empty());
        assert_eq!(back_parts, vec![(base + 38 * mib, 147 * mib)]);

        // Small (< 64 KiB) targeted write inside the 47 MiB WC part is still copied back.
        wc_parts.clear();
        back_parts.clear();
        split_for_back_inner(
            base + 40 * mib,
            4096,
            true,
            true,
            true,
            true,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert!(wc_parts.is_empty());
        assert_eq!(back_parts, vec![(base + 40 * mib, 4096)]);

        // Forgetting the allocation clears the stale WC entries.
        remove(&mut ranges().write().unwrap_or_else(|e| e.into_inner()), base, base + 185 * mib);
        wc_parts.clear();
        back_parts.clear();
        split_for_back_inner(
            base + 38 * mib,
            147 * mib,
            true,
            true,
            true,
            true,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert!(wc_parts.is_empty());
        assert_eq!(back_parts, vec![(base + 38 * mib, 147 * mib)]);
    }
}
