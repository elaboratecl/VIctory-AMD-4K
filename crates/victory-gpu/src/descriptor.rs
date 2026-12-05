//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
    /// Slot cap derived dynamically from Zone 2 (`flProtect & 0x8000`, e.g. `0x8404`):
    /// slots `< zone2_slot_limit` are Zone 0+1 (bindless / static), while slots `>=`
    /// belong to the transient per-frame Zone-2 ring that draws copy to dynamic tables.
    #[cfg(windows)]
    zone2_slot_limit: u32,
    /// Per-slot non-zero tag of the last Zone-0+1 view record mirrored directly
    /// by API calls (`mirror()` -> `host.mirror_ensure`), so `sync_heaps`
    /// fallback page scans (`VICTORY_PORT_DESCRIPTORS_CHECK`) recognize
    /// API-mirrored slots without duplicate `port_descriptors::mark` churn.
    #[cfg(windows)]
    api_mirrored: std::sync::OnceLock<Box<[std::sync::atomic::AtomicU64]>>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                let z2_limit = self.mirrored_limit();
                let track_api = !self.samplers() && skip_api_port_mark();
                for i in pending.drain(..) {
                    let handle = self.start + u64::from(i) * step;
                    let tag = (track_api && i < z2_limit).then(|| {
                        // SAFETY: `handle` is a live descriptor slot in this heap.
                        let [w0, w1, w2] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                        api_mirrored_tag(w0, w1, w2)
                    });
                    h.mirror_ensure(i, handle, false);
                    if let Some(tag) = tag {
                        self.note_api_mirrored(i, tag);
                    }
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    #[inline]
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = increment(self.desc.kind)?;
        let at = handle.checked_sub(self.start)?;
        let index = match step {
            32 => at >> 5,
            16 => at >> 4,
            128 => at >> 7,
            _ => at / u64::from(step),
        };
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// Exclusive byte bounds `[start, end)` of this title heap without forcing
    /// lazy `HostHeap` initialization (`draw::State::heap_bounds`).
    #[inline]
    pub(crate) fn byte_bounds(&self) -> (u64, u64) {
        let Some(step) = increment(self.desc.kind) else {
            return (0, 0);
        };
        (
            self.start,
            self.start
                .saturating_add(u64::from(self.desc.count).saturating_mul(u64::from(step))),
        )
    }

    /// Upper bound of slots mirrored into `HostHeap` / watched by `sync_heaps`:
    /// capped at Zone 0+1 when `VICTORY_ZONE2_CAP != 0` and Zone 2 was detected.
    #[cfg(windows)]
    #[inline]
    pub(crate) fn mirrored_limit(&self) -> u32 {
        if zone2_cap_on() {
            if self.zone2_slot_limit < self.desc.count {
                return self.zone2_slot_limit;
            }
            if self.desc.kind == VIEWS_KIND
                && let Some(step) = increment(self.desc.kind).map(u64::from)
                && let Some((z2_start, _)) = crate::wc::zone2_range()
                && z2_start > self.start
            {
                let cap = ((z2_start - self.start) / step) as u32;
                if cap < self.desc.count {
                    return cap;
                }
            }
        }
        self.desc.count
    }

    #[cfg(windows)]
    #[inline]
    fn note_api_mirrored(&self, index: u32, tag: u64) {
        let limit = self.zone2_slot_limit.min(self.desc.count);
        if index >= limit {
            return;
        }
        let slots = self.api_mirrored.get_or_init(|| {
            (0..limit as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect()
        });
        if let Some(slot) = slots.get(index as usize) {
            slot.store(tag, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Sentinel stored in `Heap::api_mirrored` when an API call mirrored a non-view
/// (null/cleared) slot; distinct from `0` (not API-mirrored) and from live
/// `VIEW_TAG` records.
#[cfg(windows)]
const API_MIRRORED_NULL: u64 = 1;

/// Non-zero tag identifying the 12-byte descriptor header `[w0, w1, w2]`
/// mirrored directly by an API call (`mirror()` -> `host.mirror_ensure`).
#[cfg(windows)]
#[inline]
fn api_mirrored_tag(w0: u32, w1: u32, w2: u32) -> u64 {
    if w0 == VIEW_TAG {
        let key = (u64::from(w2) << 32) | u64::from(w1);
        if key == 0 || key == API_MIRRORED_NULL {
            2
        } else {
            key
        }
    } else {
        API_MIRRORED_NULL
    }
}

/// Checks whether Zone-0+1 slot `index` was already mirrored directly by an API
/// call with the exact same header `tag`. If a different record now lives in
/// `index` (e.g. overwritten by a raw CPU store), clears the stale API tag so
/// `sync_heaps` mirrors it and `VICTORY_PORT_DESCRIPTORS_CHECK` reports it.
#[cfg(windows)]
#[inline]
fn check_or_clear_api_mirrored(
    api_mirrored: &std::sync::OnceLock<Box<[std::sync::atomic::AtomicU64]>>,
    index: u32,
    tag: u64,
) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
    let Some(slot) = api_mirrored.get().and_then(|s| s.get(index as usize)) else {
        return false;
    };
    let prev = slot.load(Acquire);
    if prev == 0 {
        return false;
    }
    if prev == tag {
        return true;
    }
    let _ = slot.compare_exchange(prev, 0, AcqRel, Relaxed);
    false
}

/// Whether Zone-0+1 API descriptor writes (`mirror()`) skip redundant
/// `port_descriptors::mark` because `host.mirror_ensure` already mirrored them
/// (`VICTORY_ZONE01_API_ONLY`, on by default unless `"0"`).
#[cfg(windows)]
fn skip_api_port_mark() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ZONE01_API_ONLY").is_none_or(|v| v != "0"))
}

/// Whether `sync_heaps` and write-watching stop at the dynamically detected
/// Zone-2 transient ring (`flProtect == 0x8404`, `VICTORY_ZONE2_CAP`, on unless `0`).
#[cfg(windows)]
pub(crate) fn zone2_cap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ZONE2_CAP").is_none_or(|v| v != "0"))
}

/// Diagnostic probe #2: API descriptor writes (`Create*View`/`CopyDescriptors*`)
/// targeting Zone 2 (`slot >= mirrored_limit()`).
#[cfg(windows)]
static ZONE2_API_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    let z2_limit = heap.mirrored_limit();
    let in_zone01 = index < z2_limit;
    if !in_zone01 {
        ZONE2_API_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else if !skip_api_port_mark() {
        // Rollback path (`VICTORY_ZONE01_API_ONLY=0`): mark Zone 0+1 slots for `sync_heaps`.
        crate::port_descriptors::mark(handle);
    }
    let mirror_into = |host: &host::HostHeap| {
        let tag = (in_zone01 && !heap.samplers() && skip_api_port_mark()).then(|| {
            // SAFETY: `handle` is a live 32-byte view descriptor slot in `heap`.
            let [w0, w1, w2] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            api_mirrored_tag(w0, w1, w2)
        });
        host.mirror_ensure(index, handle, false);
        if let Some(tag) = tag {
            heap.note_api_mirrored(index, tag);
        }
    };
    if let Some(host) = heap.host.get() {
        if let Some(host) = host {
            mirror_into(host);
        }
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                mirror_into(host);
            }
        }
    }
}

/// Mirrors a contiguous range of `count` descriptor slots starting at `dst`
/// (with `step` byte stride) under a single `SHADER_HEAPS` read lock and
/// single heap lookup, avoiding per-slot RwLock contention on `CopyDescriptors*`.
#[cfg(windows)]
fn mirror_range(dst: u64, count: u32, step: u64) {
    if count == 0 {
        return;
    }
    if count == 1 {
        mirror(dst);
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, end, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&dst))
    else {
        return;
    };
    let last_end = dst.saturating_add(u64::from(count).saturating_mul(step));
    if last_end > end {
        drop(heaps);
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
        return;
    }
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(first_index) = heap.index(dst) else {
        return;
    };
    let z2_limit = heap.mirrored_limit();
    let samplers = heap.samplers();
    let skip_port_mark = skip_api_port_mark();
    let mut z2_writes = 0u64;
    for i in 0..count {
        let index = first_index + i;
        if index >= z2_limit {
            z2_writes += 1;
        } else if !skip_port_mark {
            crate::port_descriptors::mark(dst + u64::from(i) * step);
        }
    }
    if z2_writes > 0 {
        ZONE2_API_WRITES.fetch_add(z2_writes, std::sync::atomic::Ordering::Relaxed);
    }
    let mirror_all = |host: &host::HostHeap| {
        let track_api = !samplers && skip_port_mark;
        for i in 0..count {
            let index = first_index + i;
            let handle = dst + u64::from(i) * step;
            let tag = (track_api && index < z2_limit).then(|| {
                // SAFETY: `handle` is a live 32-byte view descriptor slot in `heap`.
                let [w0, w1, w2] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                api_mirrored_tag(w0, w1, w2)
            });
            host.mirror_ensure(index, handle, false);
            if let Some(tag) = tag {
                heap.note_api_mirrored(index, tag);
            }
        }
    };
    if let Some(host) = heap.host.get() {
        if let Some(host) = host {
            mirror_all(host);
        }
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => {
            pending.reserve(count as usize);
            for i in 0..count {
                pending.push(first_index + i);
            }
        }
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                mirror_all(host);
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            // (The submitting thread waits for its rounds.)
            let mut priority = crate::cores::Priority::new();
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                while !asked {
                    let _idle_p2 = crate::phase2_prof::span(crate::phase2_prof::t::HS_IDLE_WAIT);
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        if !crate::port_descriptors::has_any_marks() {
                            continue;
                        }
                        break;
                    }
                }
                drop(r);
                priority.keep();
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                crate::phase2_prof::inc(if asked {
                    crate::phase2_prof::c::HS_SUB_ROUNDS
                } else {
                    crate::phase2_prof::c::HS_EARLY_ROUNDS
                });
                let _ = std::panic::catch_unwind(sync_heaps);
                crate::phase2_prof::flush_tls();
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// Renderer port #7 (`crate::port_journal`, from renderer patch #4): [`begin_sync_heaps`] for a
/// submission that needs round `mark` (one that began after what it waits
/// for was written, `crate::port_journal::round_after`): asked for if it has not
/// been. 0: as [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Renderer port #7: the number of a round of the heaps' records that
/// begins after this call, asked for if none is waiting to begin (at the
/// title's submit: the round runs while the submission waits in the line).
/// 0 if the records are not synced by a thread of their own (or it has not
/// started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Renderer port #7: the number of the first round that begins after this
/// call, not asked for ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(windows)]
#[derive(Default)]
struct SyncJobScratch {
    page_bytes: Vec<u8>,
    changed: Vec<u32>,
    bits: Vec<u64>,
}

#[cfg(windows)]
thread_local! {
    static SYNC_JOB_SCRATCH: std::cell::RefCell<SyncJobScratch> =
        std::cell::RefCell::new(SyncJobScratch::default());
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let _p2_hs = crate::phase2_prof::span(crate::phase2_prof::t::HS_TOTAL);
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut job_ns = [0u64; 3];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_HEAPS_R, &SHADER_HEAPS);
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps and Zone-0+1-capped view heaps have no counterparts
        // for per-draw Zone-2 transient ring slots; raw writes there must not be synced.
        let mirrored_count = heap.desc.count.min(host.count()).min(heap.mirrored_limit());
        let sync_end = end.min(start.saturating_add(u64::from(mirrored_count) * step));
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index. Budget-capped per pass so
        // fast-driving streaming bursts spread smoothly across frames without
        // spiking `desc_making` or dropping bindless discovery.
        let (before, pre_tabled) =
            host.copied_before_budgeted(frame, mirrored_count, copied_before_budget());
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        let (pages_a_job, records_a_job) = sync_jobs();
        let before_began = std::time::Instant::now();
        let phase = crate::timeline::span("the heaps' records: those that waited");
        if !before.is_empty() {
            let before_chunk = before.len().div_ceil(4).clamp(32, records_a_job.max(64));
            crate::land::each_view(true, before.len().div_ceil(before_chunk), &|n| {
                let mut local_tabled = 0u64;
                let mut batch = host::CopyBatch::new();
                for &index in before.chunks(before_chunk).nth(n).unwrap_or_default() {
                    if index >= mirrored_count || host.copied_tabled(index, frame) {
                        local_tabled += 1;
                    } else {
                        host.mirror_ensure_batched(index, start + u64::from(index) * step, &mut batch);
                    }
                }
                host.flush_copy_batch(&mut batch);
                if local_tabled > 0 {
                    of_tables.fetch_add(local_tabled, Relaxed);
                }
            });
            #[cfg(target_arch = "x86_64")]
            // SAFETY: SSE (`sfence`) is baseline on every x86_64 target.
            unsafe {
                std::arch::x86_64::_mm_sfence();
            }
        }
        phase.end();
        spent[2] += since(before_began);
        let of_tables = of_tables.into_inner();
        tabled += pre_tabled + of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let mut taken_in_check: Vec<(u32, u32)> = Vec::new();
        // Ranges of the heap to look at, and whether a range is one the
        // fallback of renderer port #2 looks at whole.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let port = crate::port_descriptors::adopted(start);
        if port {
            // Renderer port #2: the slots the title's patched stores and our
            // calls marked, in place of the changed pages; and a few of the
            // pages the watch says were written, looked at whole.
            let phase = crate::timeline::span("the heaps' records: the marks taken (renderer port 2)");
            let runs = {
                let _p2_dt = crate::phase2_prof::span(crate::phase2_prof::t::HS_DESC_TAKE);
                crate::port_descriptors::take(start).unwrap_or_default()
            };
            phase.end();
            if crate::port_descriptors::ask_due(frame) {
                let _p2_fa = crate::phase2_prof::span(crate::phase2_prof::t::HS_FALLBACK_ASK);
                let began = std::time::Instant::now();
                let phase = crate::timeline::span("the heaps' records: asking (renderer port 2's fallback)");
                let taken = written.take(start as usize, sync_end as usize);
                phase.end();
                spent[0] += since(began);
                crate::port_descriptors::asked(&taken);
            }
            let pages = crate::port_descriptors::to_check(frame);
            (parts, taken_in_check) = crate::port_descriptors::plan_parts(start, sync_end, step, mirrored_count, &runs, &pages, crate::watch::PAGE);
        } else {
            let _p2_fa = crate::phase2_prof::span(crate::phase2_prof::t::HS_FALLBACK_ASK);
            let began = std::time::Instant::now();
            let phase = crate::timeline::span("the heaps' records: asking");
            let taken = written.take(start as usize, sync_end as usize);
            phase.end();
            spent[0] += since(began);
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end), false));
                    page += crate::watch::PAGE;
                }
            }
        }
        let mut parts = parts;
        if port {
            let chunk_bytes = (512 * step as usize).max(step as usize);
            if parts.iter().any(|&(f, t, c)| !c && t.saturating_sub(f) > chunk_bytes) {
                let mut split = Vec::with_capacity(parts.len() + 8);
                for (from, to, check) in parts {
                    if !check && to.saturating_sub(from) > chunk_bytes {
                        let mut cur = from;
                        while cur < to {
                            let next = cur.saturating_add(chunk_bytes).min(to);
                            split.push((cur, next, false));
                            cur = next;
                        }
                    } else {
                        split.push((from, to, check));
                    }
                }
                parts = split;
            }
        }
        let job_ranges: Vec<(usize, usize)> = if parts.is_empty() {
            Vec::new()
        } else if port {
            let step_usize = (step as usize).max(1);
            let total_slots: usize = parts.iter().map(|&(f, t, _)| (t - f).div_ceil(step_usize)).sum();
            if total_slots < 128 || parts.len() <= 1 {
                vec![(0, parts.len())]
            } else {
                let target_jobs = if total_slots >= 256 { 16 } else { 4 }.min(parts.len());
                let budget_slots = total_slots.div_ceil(target_jobs).max(64);
                let mut ranges = Vec::with_capacity(target_jobs);
                let mut start_i = 0usize;
                let mut acc_slots = 0usize;
                for (idx, &(f, t, _)) in parts.iter().enumerate() {
                    acc_slots += (t - f).div_ceil(step_usize);
                    if acc_slots >= budget_slots || idx + 1 == parts.len() {
                        ranges.push((start_i, idx + 1));
                        start_i = idx + 1;
                        acc_slots = 0;
                    }
                }
                ranges
            }
        } else {
            (0..parts.len())
                .step_by(pages_a_job)
                .map(|s| (s, (s + pages_a_job).min(parts.len())))
                .collect()
        };
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let api_mirrored = &heap.api_mirrored;
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let found: Vec<std::sync::Mutex<SyncPart>> = job_ranges.iter().map(|_| Default::default()).collect();
        let phase = crate::timeline::span("the heaps' records: pages read and compared");
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            SYNC_JOB_SCRATCH.with_borrow_mut(|scratch| {
                let page_bytes = &mut scratch.page_bytes;
                let changed = &mut scratch.changed;
                let bits = &mut scratch.bits;
                let (j0, j1) = job_ranges[n];
                let chunk = &parts[j0..j1];
                let in_place_began = in_place.then(std::time::Instant::now);
                for &(from, to, check) in chunk {
                    let checking = check.then(std::time::Instant::now);
                    let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                    // A record that straddles the range's ends is left
                    // to the range that holds its first byte.
                    let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                    let lead = (start + first * step) as usize;
                    let records: &[u8] = if in_place {
                        // Read where they are, each record once, and compared
                        // as it is read (`host::Copied::changes_in_place`).
                        let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                        changed.clear();
                        // SAFETY: as below; title memory is read by a copy that
                        // fails where a page is not there.
                        let whole = unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, bits, changed) };
                        // (A run of marked slots is no page; nor does it ask the guards.)
                        if !port || check {
                            out.pages += 1;
                            out.views += u64::from(crate::watch::guarded(from, to));
                        }
                        out.bytes += (to - from) as u64;
                        out.looked += count;
                        out.short += u64::from(!whole);
                        // What was read of the changed records is in the records
                        // last seen now.
                        // SAFETY: this part's records alone, which nothing else
                        // writes meanwhile.
                        unsafe { copied.seen(first as u32, count as usize) }
                    } else {
                        // The page's records are read through the kernel, into a
                        // copy: a page the title unmaps meanwhile fails the read
                        // where 2,048 reads in place would fault.
                        let at = std::time::Instant::now();
                        page_bytes.resize(to - from, 0);
                        if !crate::host::read_into(from as *const u8, page_bytes) {
                            continue;
                        }
                        out.ns[0] += since(at);
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                        out.bytes += (to - from) as u64;
                        let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                            continue;
                        };
                        let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                        out.looked += count;
                        // Only the records that are not the ones last seen
                        // there (`host::Copied::changes`).
                        changed.clear();
                        let at = std::time::Instant::now();
                        // SAFETY: the parts are ranges of the heap apart from one
                        // another, and only records that lie whole in one are its.
                        unsafe { copied.changes(first as u32, &records[..(count * step) as usize], changed) };
                        out.ns[1] += since(at);
                        records
                    };
                    let sort_at = (!in_place || !changed.is_empty()).then(std::time::Instant::now);
                    for &index in changed.iter() {
                        let at = (u64::from(index) - first) as usize * step as usize;
                        let word = |n: usize| {
                            records
                                .get(at + 4 * n..at + 4 * n + 4)
                                .and_then(|b| b.try_into().ok())
                                .map_or(0, u32::from_le_bytes)
                        };
                        let w0 = word(0);
                        if !samplers
                            && check_or_clear_api_mirrored(
                                api_mirrored,
                                index,
                                api_mirrored_tag(w0, word(1), word(2)),
                            )
                        {
                            // Already mirrored directly by `mirror()` (`Create*View` / `CopyDescriptors*`).
                            // `copied` now holds these bytes so later scans skip this slot;
                            // avoid false-positive fallback `missed()` and redundant `copied_wait`/`make`.
                            out.nothing += 1;
                            continue;
                        }
                        if check && !crate::port_descriptors::was_taken_in_check(&taken_in_check, index) {
                            // Renderer port #2's fallback: what no mark told of.
                            crate::port_descriptors::missed(index, start + u64::from(index) * step, !samplers && w0 == VIEW_TAG, host.copied_tabled(index, frame));
                        }
                        if !samplers && w0 == VIEW_TAG {
                            // A draw's own table: the draw makes what it
                            // reads of it (`draw.rs` `tables`).
                            if host.copied_tabled(index, frame) {
                                out.tabled += 1;
                                continue;
                            }
                            // Buffer views and placed textures get no host
                            // slot from this anyway, they wait for a draw
                            // or a pass: noted some frames on, unless a
                            // draw's table turns out to hold them.
                            if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                                out.wait.push(index);
                                continue;
                            }
                        }
                        // No view, in a slot that shows none: nothing to make or
                        // unmake (32,000 of 41,000 a frame on the water, run
                        // b2-water).
                        if w0 != VIEW_TAG && host.shows_none(index) {
                            out.nothing += 1;
                            continue;
                        }
                        out.make.push(index);
                        out.kinds[if samplers {
                            3
                        } else if w0 != VIEW_TAG {
                            0
                        } else if word(2) >> KIND_SHIFT == 0 {
                            1
                        } else {
                            2
                        }] += 1;
                    }
                    if let Some(at) = sort_at {
                        out.ns[2] += since(at);
                    }
                    if let Some(began) = checking {
                        crate::port_descriptors::CHECKED[4].fetch_add(since(began), Relaxed);
                    }
                }
                if let Some(began) = in_place_began {
                    out.ns[1] += since(began).saturating_sub(out.ns[2]);
                }
            });
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        phase.end();
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
            for (ns, n) in job_ns.iter_mut().zip(part.ns) {
                *ns += n;
            }
        }
        spent[1] += since(began);
        crate::phase2_prof::record_time(crate::phase2_prof::t::HS_SCAN, began.elapsed().as_micros() as u64);
        let began = std::time::Instant::now();
        let phase = crate::timeline::span("the heaps' records: made");
        {
            let _p2_mir = crate::phase2_prof::span(crate::phase2_prof::t::HS_MIRROR);
            if !make.is_empty() {
                let make_chunk = make.len().div_ceil(8).clamp(32, records_a_job.min(64).max(32));
                crate::land::each_view(true, make.len().div_ceil(make_chunk), &|n| {
                    let mut batch = host::CopyBatch::new();
                    for &index in make.chunks(make_chunk).nth(n).unwrap_or_default() {
                        host.mirror_ensure_batched(index, start + u64::from(index) * step, &mut batch);
                    }
                    host.flush_copy_batch(&mut batch);
                });
                #[cfg(target_arch = "x86_64")]
                // SAFETY: SSE (`sfence`) is baseline on every x86_64 target; ensures
                // non-temporal WC stores from worker chunks are visible before submit.
                unsafe {
                    std::arch::x86_64::_mm_sfence();
                }
            }
        }
        phase.end();
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    crate::phase2_prof::inc_by(crate::phase2_prof::c::HS_PAGES_SCANNED, pages);
    crate::phase2_prof::inc_by(crate::phase2_prof::c::HS_SLOTS_MIRRORED, mirrored);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNC_JOBS_NS.iter().zip(job_ns) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=0`: into a copy of the page first, then
/// compared, as before).
///
/// The copy and the compare were each a pass over all of the page: 7.4 and
/// 5.3 ms a frame of the six threads for 35 MB (run heapsync-ab1, in the
/// street). A page the title unmaps meanwhile fails where the copy failed;
/// the records before the place are taken as they were read.
///
/// On by default since run heapsync-ab2 (A/B in the street: the pass 12.7 ms
/// a frame against 15.7-16.2, the copy and compare 7.4 ms of its threads
/// against 13.3, the submitting thread's wait for it 2.0 ms against 2.2-2.6;
/// the picture the same).
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_IN_PLACE").is_none_or(|v| v != "0"))
}

/// Of [`sync_heaps`]'s page jobs since the last frame line, on all threads:
/// nanoseconds reading pages, comparing them with what was last seen, and
/// sorting out the records that changed.
#[cfg(windows)]
static SYNC_JOBS_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// otherwise [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// A round for a submission finds a dozen pages or so: by eight a job that
/// was two jobs, on two of the six threads, while the submission waited
/// for the round (2 to 3.4 ms at a time, run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let default_fine = || *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    let fine = crate::ab::pick("VICTORY_SYNC_FINE").unwrap_or_else(default_fine);
    #[cfg(not(feature = "diagnostics"))]
    let fine = default_fine();
    if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) }
}

#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;

#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Max expired `copied_wait` slots mirrored per `sync_heaps` pass by default so
/// fast-driving streaming bursts spread smoothly across frames (`VICTORY_COPIED_BEFORE_BUDGET`,
/// `0` = unlimited).
#[cfg(windows)]
const COPIED_BEFORE_BUDGET: usize = 128;

#[cfg(windows)]
fn copied_before_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("VICTORY_COPIED_BEFORE_BUDGET")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(COPIED_BEFORE_BUDGET)
    })
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Nanoseconds reading, comparing, sorting out ([`SYNC_JOBS_NS`]).
    ns: [u64; 3],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::port_descriptors::line(frames);
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [amd_moved, amd_refused] = [0, 1].map(|i| host::AMD_MOVES[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if amd_moved + amd_refused > 0 {
        tracing::info!(
            "raw twins moved in AMD's descriptor record (VICTORY_RAW_MOVE_AMD) per frame: {:.1} moved, {:.1} refused by guard",
            amd_moved as f64 / frames,
            amd_refused as f64 / frames
        );
    }
    let [lv_hits, lv_misses, lv_clears, lv_content, lv_eph_wraps] =
        [0, 1, 2, 3, 4].map(|i| host::LIST_VIEWS_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let [cbv_h, cbv_m, pl_h, pl_m] =
        [0, 1, 2, 3].map(|i| host::EPHEMERAL_MRU_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if lv_hits + lv_misses + cbv_h + cbv_m + pl_h + pl_m > 0 {
        let cbv_tot = cbv_h + cbv_m;
        let pl_tot = pl_h + pl_m;
        let cbv_pct = if cbv_tot > 0 { cbv_h as f64 * 100.0 / cbv_tot as f64 } else { 0.0 };
        let pl_pct = if pl_tot > 0 { pl_h as f64 * 100.0 / pl_tot as f64 } else { 0.0 };
        tracing::info!(
            "ListViews per-frame cache (VICTORY_LIST_VIEWS_FRAME): {:.0} hits, {:.0} misses ({:.0} tex content hits), {:.1} clears/frame ({:.1} ephemeral wraps/frame); eph_mru: cbv {:.0}/{:.0} ({:.1}%), placed {:.0}/{:.0} ({:.1}%)",
            lv_hits as f64 / frames,
            lv_misses as f64 / frames,
            lv_content as f64 / frames,
            lv_clears as f64 / frames,
            lv_eph_wraps as f64 / frames,
            cbv_h as f64 / frames,
            cbv_tot as f64 / frames,
            cbv_pct,
            pl_h as f64 / frames,
            pl_tot as f64 / frames,
            pl_pct,
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let jobs = [0, 1, 2].map(|i| SYNC_JOBS_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / frames);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let z2_api = ZONE2_API_WRITES.swap(0, std::sync::atomic::Ordering::Relaxed);
    if z2_api > 0 {
        tracing::info!(
            "probe[zone2]: {z2_api} API descriptor writes targeted slot >= zone2_limit ({:.1}/frame)",
            z2_api as f64 / frames
        );
    }
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "the heaps' records' jobs per frame (VICTORY_SYNC_FINE={}, VICTORY_SYNC_IN_PLACE={}): on all threads {:.2} ms reading pages, \
         {:.2} comparing (in place: reading too), {:.2} sorting out; writes of slots {:.0} leaving the spans alone (VICTORY_SPANS_QUICK), \
         {:.0} under their lock; {} pages read in place not all there",
        u8::from(sync_jobs().0 == SYNC_PAGES_FINE),
        u8::from(sync_in_place()),
        jobs[0],
        jobs[1],
        jobs[2],
        quick[0],
        quick[1],
        short
    );
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Gives back a whole list's dynamic slot allocations under a single
/// `SHADER_HEAPS` read lock and one `HostHeap::next` lock per heap.
#[cfg(windows)]
pub(crate) fn release_dynamic_batch(items: &[(usize, u32, u32)]) {
    if items.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // Fast path: nearly every list touches a single view heap.
    let first_heap = items[0].0;
    if items.iter().all(|&(h, _, _)| h == first_heap) {
        if heaps.iter().any(|&(_, _, h)| h == first_heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(first_heap as *const Heap) }.host.get()
        {
            let mut ranges = [(0u32, 0u32); 64];
            let mut idx = 0;
            while idx < items.len() {
                let take = (items.len() - idx).min(ranges.len());
                for (dst, &(_, first, n)) in ranges[..take].iter_mut().zip(&items[idx..idx + take]) {
                    *dst = (first, n);
                }
                host.release_batch(&ranges[..take]);
                idx += take;
            }
        }
        return;
    }
    let mut grouped: Vec<(usize, Vec<(u32, u32)>)> = Vec::new();
    for &(heap, first, n) in items {
        if let Some((_, list)) = grouped.iter_mut().find(|(h, _)| *h == heap) {
            list.push((first, n));
        } else {
            grouped.push((heap, vec![(first, n)]));
        }
    }
    for (heap, ranges) in grouped {
        if heaps.iter().any(|&(_, _, h)| h == heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
        {
            host.release_batch(&ranges);
        }
    }
}

/// Unmakes and unpins any title descriptor slot across all shader-visible view
/// heaps that currently pins one of the raw `ID3D12Resource` pointers in `targets`.
#[cfg(windows)]
pub(crate) fn unpin_host_resources(
    targets: &std::collections::HashSet<usize, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
) -> usize {
    if targets.is_empty() {
        return 0;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut total = 0usize;
    for &(_, _, ptr) in heaps.iter() {
        // SAFETY: registered heaps stay live while `SHADER_HEAPS` is read-locked.
        if let Some(Some(host)) = unsafe { &*(ptr as *const Heap) }.host.get() {
            total += host.unpin_resources(targets);
        }
    }
    total
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

/// Runs `f` with a lookup closure under a single `SHADER_HEAPS` read lock,
/// avoiding thousands of per-slot `RwLock` acquisitions during `card_steps`.
#[cfg(windows)]
pub(crate) fn constant_slots_batch(
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    base_gpu: u64,
    mut visit: impl FnMut(&mut dyn FnMut(usize, u32, u64, u32)),
) {
    let heaps = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_HEAPS_R, &SHADER_HEAPS);
    let mut last_heap: (usize, Option<&host::HostHeap>) = (0, None);
    let mut set_slot = |heap: usize, index: u32, offset: u64, size: u32| {
        let host = if heap == last_heap.0 {
            last_heap.1
        } else {
            let found = if heaps.iter().any(|&(_, _, h)| h == heap) {
                // SAFETY: registered heaps are live while `SHADER_HEAPS` is locked.
                unsafe { &*(heap as *const Heap) }.host.get().and_then(|h| h.as_ref())
            } else {
                None
            };
            last_heap = (heap, found);
            found
        };
        if let Some(host) = host {
            host.constant_at_known(index, buffer, base_gpu + offset, offset, size);
        }
    };
    visit(&mut set_slot);
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let host_key = self
            .host
            .get()
            .and_then(|h| h.as_ref())
            .map(|h| std::ptr::from_ref(h) as usize);
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        // `memory::release_heap` locks `MEMORY`, never `SHADER_HEAPS`; drop
        // the heaps lock first to preserve lock ordering.
        drop(heaps);
        if let Some(key) = host_key {
            crate::memory::release_heap(key);
        }
        crate::port_descriptors::let_go(self.start);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Defer buffers to their refresh pass and placed SRVs to texture streaming.
    /// A directly indexed texture UAV needs its descriptor on the first write.
    #[cfg(windows)]
    fn defer_until_use(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(false, ..) => true,
            View::Placed(true, resource, _) => resource[0] == 1,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
type FastViewMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: FastViewMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// Entries of views without a resource, oldest first ([`ownerless_cap`]).
    ownerless: std::collections::VecDeque<(u32, u32)>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: FastViewMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::LazyLock<std::sync::RwLock<Views>> = std::sync::LazyLock::new(|| {
    std::sync::RwLock::new(Views {
        list: Vec::new(),
        index: FastViewMap::default(),
        by_resource: std::collections::BTreeMap::new(),
        free: Vec::new(),
        ownerless: std::collections::VecDeque::new(),
        shapes: Vec::new(),
        shape_index: FastViewMap::default(),
    })
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
pub(crate) const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
pub(crate) const CONSTANT: u32 = 1;
pub(crate) const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's 4-byte-aligned address stored in its record:
/// 42 stored bits shifted by `PLACED_ADDR_SHIFT = 2` cover 44 bits (16 TiB,
/// well above observed Windows x64 addresses like `0x175_838f_a160`) while
/// leaving 20 bits (1,048,576 distinct shapes) so `Views::shapes` never
/// overflows into `Views::list`.
const PLACED_ADDR_SHIFT: u32 = 2;
const PLACED_ADDRESS_BITS: u32 = 42;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);
const PLACED_BUF_CHUNK_WORDS: usize = 1024;
const PLACED_BUF_CHUNKS: usize = SHAPES / (PLACED_BUF_CHUNK_WORDS * 64);
static PLACED_BUFFER_SHAPES: [std::sync::OnceLock<Box<[std::sync::atomic::AtomicU64; PLACED_BUF_CHUNK_WORDS]>>;
    PLACED_BUF_CHUNKS] = [const { std::sync::OnceLock::new() }; PLACED_BUF_CHUNKS];

#[inline]
fn is_placed_buffer_srv_shape(shape: &Shape) -> bool {
    let (unordered, resource, _) = shape;
    !*unordered && resource[0] == 1 && (u64::from(resource[4]) | (u64::from(resource[5]) << 32)) != 0
}

fn mark_placed_buffer_shape(shape_id: u32) {
    let id = shape_id as usize;
    let Some(slot) = PLACED_BUFFER_SHAPES.get(id >> 16) else {
        return;
    };
    let words = slot.get_or_init(|| {
        (0..PLACED_BUF_CHUNK_WORDS)
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .ok()
            .unwrap()
    });
    let word = (id >> 6) & (PLACED_BUF_CHUNK_WORDS - 1);
    words[word].fetch_or(1u64 << (id & 63), std::sync::atomic::Ordering::Release);
}

/// Lock-free O(1) check whether inline record `words` names a non-empty
/// `View::Placed` buffer SRV (`!unordered && resource[0] == 1 && len > 0`),
/// letting callers skip `ephemeral_mru` and `TLS_VIEWS` for `View::Placed`
/// textures and UAVs.
#[inline]
pub(crate) fn is_placed_buffer_srv_words(words: [u32; 3]) -> bool {
    if words[0] != VIEW_TAG || (words[2] >> KIND_SHIFT) != PLACED {
        return false;
    }
    let p = payload(words[1], words[2]);
    let shape_id = (p >> PLACED_ADDRESS_BITS) as usize;
    let Some(words_box) = PLACED_BUFFER_SHAPES.get(shape_id >> 16).and_then(|c| c.get()) else {
        return false;
    };
    let word = (shape_id >> 6) & (PLACED_BUF_CHUNK_WORDS - 1);
    (words_box[word].load(std::sync::atomic::Ordering::Acquire) & (1u64 << (shape_id & 63))) != 0
}

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape` (`address` must be aligned to `1 << PLACED_ADDR_SHIFT`).
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | (address >> PLACED_ADDR_SHIFT))
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    #[allow(dead_code)]
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = (payload & ((1 << PLACED_ADDRESS_BITS) - 1)) << PLACED_ADDR_SHIFT;
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let ownerless = view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let fresh = ownerless && !self.index.contains_key(&view);
        let words = self.entry_made(view);
        if fresh {
            let cap = ownerless_cap();
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                let Some((i, generation)) = self.ownerless.pop_front() else { break };
                self.free_ownerless(i, generation);
            }
        }
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`.
    fn free_ownerless(&mut self, i: u32, generation: u32) {
        let Some((view, current)) = self.list.get(i as usize).cloned() else {
            return;
        };
        if current != generation || self.index.get(&view) != Some(&i) {
            return;
        }
        self.index.remove(&view);
        let next_gen = ((generation + 1) & GENERATIONS).max(1);
        self.list[i as usize].1 = next_gen;
        entry_gen_store(i, next_gen);
        FORGET_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.free.push(i);
    }

    fn entry_made(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        let len = self.list.len();
                        VIEWS_LEN.store(len as u64, std::sync::atomic::Ordering::Relaxed);
                        len as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        let gen_val = self.list[i as usize].1;
        entry_gen_store(i, gen_val);
        [i, gen_val]
    }
}

static VIEWS_LEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Current `Views::list` length (lock-free, for `TEX_HEALTH` telemetry).
pub(crate) fn views_len() -> u64 {
    VIEWS_LEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Lock-free segmented per-slot generation table for [`Views::list`].
/// `forget()` updates ONLY the freed slot's atomic generation so unrelated
/// entries in every thread's TLS cache remain valid indefinitely.
const GEN_CHUNK_SHIFT: usize = 12;
const GEN_CHUNK_SIZE: usize = 1 << GEN_CHUNK_SHIFT;
const GEN_CHUNKS: usize = 4096; // up to 16,777,216 table slots (lazily allocated)
pub(crate) const VIEWS_GEN_CAP: u64 = (GEN_CHUNKS * GEN_CHUNK_SIZE) as u64;

static ENTRY_GENS: [std::sync::OnceLock<Box<[std::sync::atomic::AtomicU32; GEN_CHUNK_SIZE]>>; GEN_CHUNKS] =
    [const { std::sync::OnceLock::new() }; GEN_CHUNKS];

#[inline]
fn entry_gen_store(i: u32, gen_val: u32) {
    let chunk = (i as usize) >> GEN_CHUNK_SHIFT;
    if let Some(slot) = ENTRY_GENS.get(chunk) {
        let table = slot.get_or_init(|| {
            (0..GEN_CHUNK_SIZE)
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .ok()
                .unwrap()
        });
        table[(i as usize) & (GEN_CHUNK_SIZE - 1)].store(gen_val, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
fn entry_gen_load(i: u32) -> u32 {
    let chunk = (i as usize) >> GEN_CHUNK_SHIFT;
    let Some(slot) = ENTRY_GENS.get(chunk) else { return 0 };
    let Some(table) = slot.get() else { return 0 };
    table[(i as usize) & (GEN_CHUNK_SIZE - 1)].load(std::sync::atomic::Ordering::Acquire)
}

const TLS_SHAPE_SLOTS: usize = 4096;
const TLS_ENTRY_SLOTS: usize = 8192;
const TLS_VIEW_WORDS_BUCKETS: usize = 4096;

#[derive(Clone, Default)]
struct TlsViewEntry {
    i: u32,
    generation: u32,
    view: Option<View>,
}

/// Pre-decoded metadata for an inline `View::Placed` buffer SRV shape eligible
/// for zero-COM AMD direct raw descriptor writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlacedBufMeta {
    pub buf_len: u64,
    pub start_off: u64,
    pub view_len: u64,
    pub stride: u32,
    pub elem_bytes: u32,
    pub is_raw: bool,
}

impl PlacedBufMeta {
    fn from_shape(shape: &Shape) -> Option<Self> {
        let (unordered, resource, rest) = shape;
        if *unordered || resource[0] != 1 {
            return None;
        }
        let buf_len = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
        let words10: [u32; 10] = rest[..10].try_into().ok()?;
        host::placed_buf_meta_from_words(buf_len, &words10)
    }
}

/// Pre-decoded metadata for an inline `View::Placed` texture SRV shape
/// (`!unordered && resource[0] != 1`), avoiding 120-byte `View` allocation and
/// `view_at` lookup during `heap_textures` mapped-byte pruning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlacedTexMeta {
    pub first_mip: u32,
    pub bytes_from_first: u64,
}

impl PlacedTexMeta {
    fn from_shape(shape: &Shape) -> Option<Self> {
        let (unordered, resource, rest) = shape;
        if *unordered || resource[0] == 1 {
            return None;
        }
        let first_mip = crate::resource::first_mip(rest);
        let bytes_from_first = crate::resource::placed_bytes_from(resource, first_mip).unwrap_or(1);
        Some(Self { first_mip, bytes_from_first })
    }
}

struct TlsViewsCache {
    /// Append-only `Views::shapes` cache (`shape_id -> Shape`). Never invalidated.
    shapes: Box<[Option<(u32, Shape)>; TLS_SHAPE_SLOTS]>,
    /// Pre-decoded `PlacedBufMeta` cache (`shape_id -> Option<PlacedBufMeta>`).
    placed_meta: Box<[Option<(u32, Option<PlacedBufMeta>)>; TLS_SHAPE_SLOTS]>,
    /// Pre-decoded `PlacedTexMeta` cache (`shape_id -> Option<PlacedTexMeta>`).
    placed_tex_meta: Box<[Option<(u32, Option<PlacedTexMeta>)>; TLS_SHAPE_SLOTS]>,
    /// Reverse `Shape -> shape_id` map for `words_for(View::Placed(..))`.
    /// Append-only and never invalidated, eliminating conflict thrashing on `VIEWS_R`.
    shape_ids: FastViewMap<Shape, u32>,
    /// Per-slot generation-validated table entry cache (`(i, generation) -> View`).
    entries: Box<[TlsViewEntry; TLS_ENTRY_SLOTS]>,
    /// 2-way set-associative reverse `View -> (i, generation)` cache for `words_for()`,
    /// validated lock-free via `entry_gen_load(i) == generation`.
    view_words: Box<[[Option<(View, u32, u32)>; 2]; TLS_VIEW_WORDS_BUCKETS]>,
}

impl TlsViewsCache {
    fn new() -> Self {
        Self {
            shapes: vec![None; TLS_SHAPE_SLOTS].into_boxed_slice().try_into().ok().unwrap(),
            placed_meta: vec![None; TLS_SHAPE_SLOTS].into_boxed_slice().try_into().ok().unwrap(),
            placed_tex_meta: vec![None; TLS_SHAPE_SLOTS].into_boxed_slice().try_into().ok().unwrap(),
            shape_ids: FastViewMap::default(),
            entries: vec![TlsViewEntry::default(); TLS_ENTRY_SLOTS].into_boxed_slice().try_into().ok().unwrap(),
            view_words: vec![[None, None]; TLS_VIEW_WORDS_BUCKETS].into_boxed_slice().try_into().ok().unwrap(),
        }
    }
}

/// Fast lock-free decode for inline constant buffer view records, avoiding
/// `LIST_VIEWS` HashMap probes and `view_at()` dispatch when `PORT_CBV=0`.
#[inline]
pub(crate) fn inline_constant(words: [u32; 3]) -> Option<(u64, u32)> {
    if words[0] == VIEW_TAG
        && (words[2] >> KIND_SHIFT) == CONSTANT
        && let View::Constant(address, size) = constant_of(words[1], words[2])
    {
        return Some((address, size));
    }
    None
}

/// Fast zero-copy, zero-`srv_desc` decode for inline `View::Placed` buffer SRV
/// records (`!unordered && resource[0] == 1`) using pre-decoded `PlacedBufMeta`.
#[inline]
pub(crate) fn inline_placed_buffer_meta(words: [u32; 3]) -> Option<(u64, PlacedBufMeta)> {
    if words[0] != VIEW_TAG || (words[2] >> KIND_SHIFT) != PLACED {
        return None;
    }
    let p = payload(words[1], words[2]);
    let address = (p & ((1 << PLACED_ADDRESS_BITS) - 1)) << PLACED_ADDR_SHIFT;
    let shape_id = (p >> PLACED_ADDRESS_BITS) as u32;
    let slot_idx = (shape_id as usize) & (TLS_SHAPE_SLOTS - 1);
    let hit = TLS_VIEWS.with(|c| {
        let c = c.borrow();
        c.placed_meta[slot_idx]
            .as_ref()
            .filter(|(id, _)| *id == shape_id)
            .map(|(_, m)| *m)
    });
    if let Some(meta) = hit {
        return meta.map(|m| (address, m));
    }
    let cached_shape = TLS_VIEWS.with(|c| {
        let c = c.borrow();
        c.shapes[slot_idx]
            .as_ref()
            .filter(|(id, _)| *id == shape_id)
            .map(|(_, s)| *s)
    });
    let shape = match cached_shape {
        Some(s) => s,
        None => {
            let views = views_read();
            *views.shapes.get(shape_id as usize)?
        }
    };
    let meta = PlacedBufMeta::from_shape(&shape);
    TLS_VIEWS.with(|c| {
        let mut c = c.borrow_mut();
        if cached_shape.is_none() {
            c.shapes[slot_idx] = Some((shape_id, shape));
        }
        c.placed_meta[slot_idx] = Some((shape_id, meta));
    });
    meta.map(|m| (address, m))
}

/// Fast lock-free decode for inline `View::Placed` texture SRVs
/// (`!unordered && resource[0] != 1`), returning `(address, first_mip, bytes_from_first)`.
#[inline]
pub(crate) fn inline_placed_texture_meta(handle: u64) -> Option<(u64, u32, u64)> {
    if handle == 0 {
        return None;
    }
    // SAFETY: `handle` is a descriptor slot in title memory.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if words[0] != VIEW_TAG || (words[2] >> KIND_SHIFT) != PLACED {
        return None;
    }
    let p = payload(words[1], words[2]);
    let address = (p & ((1 << PLACED_ADDRESS_BITS) - 1)) << PLACED_ADDR_SHIFT;
    let shape_id = (p >> PLACED_ADDRESS_BITS) as u32;
    let slot_idx = (shape_id as usize) & (TLS_SHAPE_SLOTS - 1);
    let hit = TLS_VIEWS.with(|c| {
        let c = c.borrow();
        c.placed_tex_meta[slot_idx]
            .as_ref()
            .filter(|(id, _)| *id == shape_id)
            .map(|(_, m)| *m)
    });
    if let Some(meta) = hit {
        return meta.map(|m| (address, m.first_mip, m.bytes_from_first));
    }
    let cached_shape = TLS_VIEWS.with(|c| {
        let c = c.borrow();
        c.shapes[slot_idx]
            .as_ref()
            .filter(|(id, _)| *id == shape_id)
            .map(|(_, s)| *s)
    });
    let shape = match cached_shape {
        Some(s) => s,
        None => {
            let views = views_read();
            *views.shapes.get(shape_id as usize)?
        }
    };
    let meta = PlacedTexMeta::from_shape(&shape);
    TLS_VIEWS.with(|c| {
        let mut c = c.borrow_mut();
        if cached_shape.is_none() {
            c.shapes[slot_idx] = Some((shape_id, shape));
        }
        c.placed_tex_meta[slot_idx] = Some((shape_id, meta));
    });
    meta.map(|m| (address, m.first_mip, m.bytes_from_first))
}

/// Lock-free check whether record words `(i, generation)` still name a live view.
#[inline]
pub(crate) fn is_record_live(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => entry_gen_load(i) == generation,
        CONSTANT | PLACED => true,
        _ => false,
    }
}

/// Reads the packed `(generation << 32 | i)` record key at `handle`, or `0` if not a view record.
#[inline]
pub(crate) fn record_key(handle: u64) -> u64 {
    if handle == 0 {
        return 0;
    }
    // SAFETY: `handle` is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG {
        u64::from(generation) << 32 | u64::from(i)
    } else {
        0
    }
}

#[inline]
fn hash_view(view: &View) -> usize {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    let mix = |h: &mut u64, v: u64| {
        *h = (h.rotate_left(5) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    };
    match view {
        View::Constant(a, s) => {
            mix(&mut h, 1);
            mix(&mut h, *a);
            mix(&mut h, u64::from(*s));
        }
        View::Shader(r, d) => {
            mix(&mut h, 2);
            mix(&mut h, *r as u64);
            if let Some(w) = d {
                for &x in w {
                    mix(&mut h, u64::from(x));
                }
            }
        }
        View::Unordered(r, c, d) => {
            mix(&mut h, 3);
            mix(&mut h, *r as u64);
            mix(&mut h, *c as u64);
            if let Some(w) = d {
                for &x in w {
                    mix(&mut h, u64::from(x));
                }
            }
        }
        View::Sampler(w) => {
            mix(&mut h, 4);
            for &x in w {
                mix(&mut h, u64::from(x));
            }
        }
        View::ConsoleSampler(w) => {
            mix(&mut h, 5);
            for &x in w {
                mix(&mut h, u64::from(x));
            }
        }
        View::Placed(u, r, d) => {
            mix(&mut h, 6 + u64::from(*u));
            for &x in r {
                mix(&mut h, u64::from(x));
            }
            for &x in d {
                mix(&mut h, u64::from(x));
            }
        }
    }
    (h ^ (h >> 32)) as usize
}

thread_local! {
    static TLS_VIEWS: std::cell::RefCell<TlsViewsCache> = std::cell::RefCell::new(TlsViewsCache::new());
}

#[inline]
fn build_placed_view(shape: &Shape, address: u64) -> View {
    let (unordered, resource, rest) = *shape;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, Relaxed) {
                    tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        "inline constant view overflowed record bits; spilling to Views::list"
                    );
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                let align_mask = (1u64 << PLACED_ADDR_SHIFT) - 1;
                if address & align_mask == 0 && address >> (PLACED_ADDRESS_BITS + PLACED_ADDR_SHIFT) == 0 {
                    let cached = TLS_VIEWS.with(|c| c.borrow().shape_ids.get(&shape).copied());
                    let shape_id = match cached {
                        Some(id) => Some(id),
                        None => {
                            let known = views_read().shape_index.get(&shape).copied();
                            let resolved = known.or_else(|| {
                                let mut views = views_write();
                                let id = views.shape(shape)?;
                                if is_placed_buffer_srv_shape(&shape) {
                                    mark_placed_buffer_shape(id);
                                }
                                Some(id)
                            });
                            if let Some(id) = resolved {
                                TLS_VIEWS.with(|c| {
                                    let mut c = c.borrow_mut();
                                    c.shape_ids.insert(shape, id);
                                    c.shapes[(id as usize) & (TLS_SHAPE_SLOTS - 1)] = Some((id, shape));
                                });
                            }
                            resolved
                        }
                    };
                    if let Some(shape) = shape_id {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                    static WARNED_SHAPES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED_SHAPES.swap(true, Relaxed) {
                        tracing::warn!(
                            max_shapes = SHAPES,
                            "inline placed view shape table full; spilling to Views::list"
                        );
                    }
                } else {
                    static WARNED_ADDR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED_ADDR.swap(true, Relaxed) {
                        tracing::warn!(
                            address = format_args!("{address:#x}"),
                            bits = PLACED_ADDRESS_BITS + PLACED_ADDR_SHIFT,
                            "inline placed view address exceeded inline range/alignment; spilling to Views::list"
                        );
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation: check lock-free 2-way TLS first.
    let vh = hash_view(&view) & (TLS_VIEW_WORDS_BUCKETS - 1);
    let cached_words = TLS_VIEWS.with(|c| {
        let c = c.borrow();
        for way in &c.view_words[vh] {
            if let Some((v, i, g)) = way.as_ref()
                && *v == view
                && entry_gen_load(*i) == *g
            {
                return Some([*i, *g]);
            }
        }
        None
    });
    if let Some(words) = cached_words {
        return words;
    }
    let words = if let Some(words) = views_read().entry_of(&view) {
        words
    } else {
        views_write().entry(view.clone())
    };
    let [i, g] = words;
    if entry_gen_load(i) == g {
        TLS_VIEWS.with(|c| {
            let mut c = c.borrow_mut();
            let bucket = &mut c.view_words[vh];
            bucket[1] = bucket[0].take();
            bucket[0] = Some((view.clone(), i, g));
            let slot_idx = (i as usize ^ (g as usize).wrapping_mul(0x9E37_79B9)) & (TLS_ENTRY_SLOTS - 1);
            c.entries[slot_idx] = TlsViewEntry { i, generation: g, view: Some(view) };
        });
    }
    words
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_VIEWS_R, &VIEWS)
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_VIEWS_W, &VIEWS)
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
#[cfg(windows)]
static HAS_MADE_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
    HAS_MADE_LATE.store(true, std::sync::atomic::Ordering::Release);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    if !HAS_MADE_LATE.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror_ensure(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        let next_gen = ((generation + 1) & GENERATIONS).max(1);
        views.list[i as usize].1 = next_gen;
        entry_gen_store(i, next_gen);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
    FORGET_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

static FORGET_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Monotonic generation bumped whenever `forget` or `free_ownerless` invalidates
/// a table view entry.
#[inline]
pub(crate) fn forget_gen() -> u64 {
    FORGET_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// Lock-free liveness check for a descriptor record `(i, generation)`.
/// Inline views (`CONSTANT` / `PLACED`) never die on `forget`; table entries
/// remain live iff `ENTRY_GENS[i] == generation`.
#[inline]
pub(crate) fn is_view_live(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => {
            let live_gen = entry_gen_load(i);
            live_gen != 0 && live_gen == generation
        }
        CONSTANT | PLACED => true,
        _ => false,
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let live_gen = entry_gen_load(i);
            if live_gen != 0 && live_gen != generation {
                // Slot was forgotten or reused under a newer generation: stale, zero locks!
                crate::phase2_prof::inc(crate::phase2_prof::c::VIEWS_STALE_FAST);
                return None;
            }
            let slot_idx = (i as usize ^ (generation as usize).wrapping_mul(0x9E37_79B9)) & (TLS_ENTRY_SLOTS - 1);
            if live_gen == generation {
                let hit = TLS_VIEWS.with(|c| {
                    let c = c.borrow();
                    let entry = &c.entries[slot_idx];
                    if entry.i == i && entry.generation == generation {
                        entry.view.clone()
                    } else {
                        None
                    }
                });
                if hit.is_some() {
                    crate::phase2_prof::inc(crate::phase2_prof::c::VIEWS_TLS_HIT);
                    return hit;
                }
            }
            crate::phase2_prof::inc(crate::phase2_prof::c::VIEWS_TLS_MISS);
            let found = {
                let views = views_read();
                let (view, current) = views.list.get(i as usize)?;
                (*current == generation).then(|| view.clone())
            };
            if let Some(ref view) = found
                && live_gen == generation
            {
                TLS_VIEWS.with(|c| {
                    let mut c = c.borrow_mut();
                    c.entries[slot_idx] = TlsViewEntry {
                        i,
                        generation,
                        view: Some(view.clone()),
                    };
                });
            }
            found
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => {
            let p = payload(i, generation);
            let address = (p & ((1 << PLACED_ADDRESS_BITS) - 1)) << PLACED_ADDR_SHIFT;
            let shape_id = (p >> PLACED_ADDRESS_BITS) as u32;
            let slot_idx = (shape_id as usize) & (TLS_SHAPE_SLOTS - 1);
            let cached = TLS_VIEWS.with(|c| {
                let c = c.borrow();
                c.shapes[slot_idx].as_ref().and_then(|(id, s)| (*id == shape_id).then(|| build_placed_view(s, address)))
            });
            if cached.is_some() {
                return cached;
            }
            let shape = {
                let views = views_read();
                *views.shapes.get(shape_id as usize)?
            };
            TLS_VIEWS.with(|c| {
                c.borrow_mut().shapes[slot_idx] = Some((shape_id, shape));
            });
            Some(build_placed_view(&shape, address))
        }
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
#[allow(dead_code)]
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view for pre-read record words `words`, if they are a valid view record.
pub(crate) fn view_from_words(words: [u32; 3]) -> Option<View> {
    (words[0] == VIEW_TAG).then(|| view_at(words[1], words[2])).flatten()
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view_words(words: [u32; 3]) -> Option<View> {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    view_words(words)
}

/// A description of `N` words, if the title passes one.
/// Entries of views with no resource (constant buffers, placed memory) kept at most: such a view
/// is never released, so the table only grew (to millions of entries over a long session, the
/// frame rate halving). The oldest is long out of use. `VICTORY_OWNERLESS_VIEWS=<n>` (0: all).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_OWNERLESS_VIEWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1 << 20))
}

fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        if address != 0 && size != 0 {
            record(handle, View::Constant(address, size));
            return;
        }
    }
    if handle != 0 {
        // Null CBV descriptor (null ptr or `{0, 0}`, e.g. `g_NullCbvHandle`)
        // clears any previous record in this slot instead of recording `View::Constant(0, 0)`.
        // SAFETY: the handle is a descriptor slot in a live title heap.
        unsafe { (handle as *mut [u32; 3]).write_unaligned([0; 3]) };
        mirror(handle);
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Zeroes unused D3D12_RESOURCE_DESC alignment padding (`resource[1]`, `resource[13]`),
/// D3D12XBOX SRV/UAV trailing format/memory & LOD-hint words (`desc[12..16]`),
/// D3D12_SHADER_RESOURCE_VIEW_DESC 4-byte union alignment padding (`desc[3]`), and
/// uninitialized union tail words per `ViewDimension` (verified against Scarlett
/// `d3d12_xs.h`). None of these words are read on host, and stack garbage in them
/// otherwise explodes `Views::shapes` past 1,048,576 and leaks millions of entries
/// into `Views::list`.
#[inline]
fn canonical_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    resource[1] = 0;
    resource[13] = 0;
    if !unordered {
        // D3D12_SHADER_RESOURCE_VIEW_DESC: Format(0), ViewDimension(1), Mapping(2),
        // 4-byte padding(3), union starting at desc[4..10].
        desc[3] = 0;
        let tail = match desc[1] {
            1 | 3 | 10 => 9,     // Buffer, Tex1DArray, TexCubeArray
            2 | 8 | 9 => 7,      // Tex1D, Tex3D, TexCube
            4 => 8,              // Tex2D
            5 => 10,             // Tex2DArray (all 6 dwords used)
            6 => 4,              // Tex2DMS (UnusedField only)
            7 | 11 => 6,         // Tex2DMSArray, RaytracingAS
            _ => 10,
        };
        desc[tail..10].fill(0);
    } else {
        // D3D12_UNORDERED_ACCESS_VIEW_DESC: Format(0), ViewDimension(1),
        // union starting at desc[2..10].
        let tail = match desc[1] {
            1 => 9,      // Buffer
            2 => 3,      // Tex1D
            3 | 8 => 5,  // Tex1DArray, Tex3D
            4 => 4,      // Tex2D
            5 => 6,      // Tex2DArray
            _ => 10,
        };
        desc[tail..10].fill(0);
    }
    desc[12] = 0;
    desc[13] = 0;
    desc[14] = 0;
    desc[15] = 0;
    (resource, desc)
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = canonical_placed(false, resource, desc);
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = canonical_placed(true, resource, desc);
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        mirror_range(dst, count, step);
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    if dst_starts.is_null() || src_starts.is_null() || dst_ranges == 0 || src_ranges == 0 {
        return;
    }
    let step_u64 = u64::from(step);
    let mut di = 0usize;
    let dst_n = dst_ranges as usize;
    // SAFETY: `dst_ranges > 0` and `dst_starts` is non-null; `dst_sizes` is either null or has `dst_ranges` entries.
    let (mut to, mut room) = unsafe {
        (
            *dst_starts,
            if dst_sizes.is_null() { 1 } else { *dst_sizes },
        )
    };
    di += 1;
    for si in 0..src_ranges as usize {
        // SAFETY: `si < src_ranges` and `src_starts` is non-null; `src_sizes` is either null or has `src_ranges` entries.
        let (mut from, mut left) = unsafe {
            (
                *src_starts.add(si),
                if src_sizes.is_null() { 1 } else { *src_sizes.add(si) },
            )
        };
        while left > 0 {
            while room == 0 {
                if di >= dst_n {
                    return;
                }
                // SAFETY: `di < dst_ranges`.
                (to, room) = unsafe {
                    (
                        *dst_starts.add(di),
                        if dst_sizes.is_null() { 1 } else { *dst_sizes.add(di) },
                    )
                };
                di += 1;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * step_u64;
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    #[cfg(windows)]
    let (zone2_slot_limit, watch_bytes) = if placed && visible && desc.kind == VIEWS_KIND && zone2_cap_on() {
        let step = u64::from(increment(desc.kind).unwrap_or(32));
        if let Some((z2_start, z2_end)) = crate::wc::zone2_range()
            && z2_start > start
            && z2_start < start.saturating_add(size)
        {
            let cap = ((z2_start - start) / step) as u32;
            tracing::info!(
                start = format_args!("{start:#x}"),
                zone2 = format_args!("{z2_start:#x}..{z2_end:#x}"),
                zone01_slots = cap,
                total_slots = desc.count,
                "descriptor heap Zone 0+1 cap active (VICTORY_ZONE2_CAP=1)"
            );
            (cap, u64::from(cap) * step)
        } else {
            (desc.count, size)
        }
    } else {
        (desc.count, size)
    };
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, watch_bytes as usize, true))
            .flatten(),
        #[cfg(windows)]
        zone2_slot_limit,
        #[cfg(windows)]
        api_mirrored: std::sync::OnceLock::new(),
    });
    // Renderer port #2: only watch/mark Zone 0+1 slots (transient Zone 2 ring is copied per-draw).
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND {
        crate::port_descriptors::adopt(start, zone2_slot_limit);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_released_view_heap_drops_its_memory_binding() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 1000,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let heap_ref = heap(h);
        let Some(host_heap) = heap_ref.host() else {
            let _ = slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
            return;
        };
        let key = std::ptr::from_ref(host_heap) as usize;
        let list = host.new_list().unwrap();
        let _ = crate::memory::ready(&list, host_heap, &[], &[], &[], crate::memory::Use::Reads, None);
        assert!(crate::memory::has_heap(key));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
        assert!(!crate::memory::has_heap(key), "released with its heap");
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let (canon_res, mut canon_srv) = canonical_placed(false, resource, desc);
        let (_, mut canon_uav) = canonical_placed(true, resource, desc);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == canon_res,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == canon_res).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            (canon_srv[10], canon_srv[11]) = (placed as u32, (placed >> 32) as u32);
            (canon_uav[10], canon_uav[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, canon_res, canon_srv)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, canon_res, canon_uav)));
        assert_eq!(shapes(), 2);
        // Placed memory past 16 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x1000);
        (canon_srv[10], canon_srv[11]) = (0, 0x1000);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, canon_res, canon_srv)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement { address, size: 64 * 32 };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // Remove the placed heap from the registry before its memory can
        // be reused by another heap.
        release(h);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        release(h);

        #[cfg(windows)]
        {
            // Reuse the address without relying on the allocator to give it
            // to another test. The descriptor write must reach the new heap.
            assert_eq!(create(desc, placement, &mut h), S_OK);
            create_srv(std::ptr::null(), std::ptr::null(), std::ptr::null(), address);
            let reused = heap(h);
            let queued = reused.pending.lock().unwrap().as_slice() == [0];
            release(h);
            assert!(queued, "the descriptor write reached the heap at the reused address");
        }
    }

    #[test]
    fn tls_view_cache_invalidates_on_forget() {
        let res_a = 0xDEAD_BEEF_1000usize;
        let res_b = 0xDEAD_BEEF_2000usize;
        let res_c = 0xDEAD_BEEF_3000usize;
        let va = View::Shader(res_a, Some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
        let vc = View::Shader(res_c, Some([3, 3, 3, 3, 3, 3, 3, 3, 3, 3]));
        let [ia, ga] = words_for(va.clone());
        let [ic, gc] = words_for(vc.clone());
        // First lookup populates TLS cache; second hits TLS cache.
        assert_eq!(view_at(ia, ga), Some(va.clone()));
        assert_eq!(view_at(ia, ga), Some(va.clone()));
        assert_eq!(view_at(ic, gc), Some(vc.clone()));

        // Forgetting res_a invalidates ONLY slot ia (via ENTRY_GENS[ia]), leaving ic valid.
        forget(res_a);
        assert_eq!(view_at(ia, ga), None);
        assert_eq!(view_at(ic, gc), Some(vc.clone()));

        // Reusing freed slot with new generation returns the new view.
        let vb = View::Shader(res_b, Some([10, 9, 8, 7, 6, 5, 4, 3, 2, 1]));
        let [ib, gb] = words_for(vb.clone());
        assert_eq!(view_at(ib, gb), Some(vb.clone()));
        assert_eq!(view_at(ib, gb), Some(vb));
        assert_eq!(view_at(ia, ga), None);
        forget(res_b);
        forget(res_c);
        assert_eq!(view_at(ib, gb), None);
        assert_eq!(view_at(ic, gc), None);
    }

    #[test]
    fn placed_views_above_one_tib_stay_inline() {
        let addr: u64 = 0x175_838f_a160; // > 1 TiB (40 bits), within 64 TiB (46 bits)
        let resource = [3u32, 0, 0, 0, 512, 0, 512, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        desc[0] = 98;
        desc[1] = 4;
        desc[10] = addr as u32;
        desc[11] = (addr >> 32) as u32;
        let view = View::Placed(false, resource, desc);
        let before = views_len();
        let [i, g] = words_for(view.clone());
        assert_eq!(g >> KIND_SHIFT, PLACED, "placed view above 1 TiB must stay inline");
        assert_eq!(views_len(), before, "inline placed view must not spill into Views::list");
        assert_eq!(view_at(i, g), Some(view));
    }

    #[test]
    fn placed_views_with_varying_lod_hints_share_one_shape() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        let mut resource = [3u32, 0, 0, 0, 1024, 0, 1024, 0x9_0001, 98, 1, 0, 0x105, 0x7777_0001, 0];
        let mut desc = [0u32; 16];
        desc[0] = 98;
        desc[1] = 4;
        desc[2] = 0x1688;
        desc[3] = 0;
        desc[4] = 0;
        desc[5] = 9;
        let (canon_res, _) = canonical_placed(false, resource, desc);
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == canon_res).count();
        let before_entries = views_len();
        for n in 0..1_000u32 {
            // Varying padding (resource[1], resource[13], SRV desc[3], Tex2D union tail desc[8..10])
            // + ImageFormat + MemoryType + float TextureWarnLevelOfDetail + TexturePerfModulation
            resource[1] = n.wrapping_mul(0x9e37_79b9);
            resource[13] = n ^ 0xa5a5_5a5a;
            let addr = 0xd_5000_0000u64 + u64::from(n) * 0x1_0000;
            desc[3] = n.wrapping_mul(0x1337_cafe);
            desc[8] = n ^ 0xdead_0000;
            desc[9] = n.rotate_left(13);
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            desc[12] = n & 0xff;
            desc[13] = (n >> 8) & 0xff;
            desc[14] = (n as f32 * 0.013).to_bits();
            desc[15] = n;
            create_placed_srv(null, &resource, &desc, at);
        }
        assert_eq!(shapes(), 1, "varying LOD hints, SRV padding, and union tail must collapse to 1 shape");
        assert_eq!(views_len(), before_entries, "no entries leaked to Views::list");
    }

    #[test]
    fn placed_buffer_srv_shape_bitset_filters_non_buffer_srvs() {
        if !inline() {
            return;
        }
        let addr: u64 = 0x5_1234_0000;
        let mut desc = [0u32; 16];
        desc[10] = addr as u32;
        desc[11] = (addr >> 32) as u32;

        // 1. Non-empty Placed buffer SRV -> true.
        let mut buf_res = [0u32; 14];
        buf_res[0] = 1;
        buf_res[4] = 256;
        let w_srv = words_for(View::Placed(false, buf_res, desc));
        assert!(is_placed_buffer_srv_words([VIEW_TAG, w_srv[0], w_srv[1]]));

        // 2. Placed texture SRV (dim = 3) -> false.
        let mut tex_res = [0u32; 14];
        tex_res[0] = 3;
        tex_res[4] = 512;
        let w_tex = words_for(View::Placed(false, tex_res, desc));
        assert!(!is_placed_buffer_srv_words([VIEW_TAG, w_tex[0], w_tex[1]]));

        // 3. Placed buffer UAV (unordered = true) -> false.
        let w_uav = words_for(View::Placed(true, buf_res, desc));
        assert!(!is_placed_buffer_srv_words([VIEW_TAG, w_uav[0], w_uav[1]]));

        // 4. Empty Placed buffer SRV (len == 0) -> false.
        let mut empty_res = [0u32; 14];
        empty_res[0] = 1;
        let w_empty = words_for(View::Placed(false, empty_res, desc));
        assert!(!is_placed_buffer_srv_words([VIEW_TAG, w_empty[0], w_empty[1]]));

        // 5. Inline View::Constant -> false.
        let w_cbv = words_for(View::Constant(addr, 256));
        assert!(!is_placed_buffer_srv_words([VIEW_TAG, w_cbv[0], w_cbv[1]]));
    }

    #[cfg(windows)]
    #[test]
    fn api_mirrored_tag_matches_exact_api_writes_and_catches_raw_overwrites() {
        let slots: std::sync::OnceLock<Box<[std::sync::atomic::AtomicU64]>> =
            std::sync::OnceLock::new();
        let t1 = api_mirrored_tag(VIEW_TAG, 7, 1);
        let t2 = api_mirrored_tag(VIEW_TAG, 7, 2);
        let t_null = api_mirrored_tag(0, 0, 0);
        assert!(t1 > API_MIRRORED_NULL);
        assert_ne!(t1, t2);
        assert_eq!(t_null, API_MIRRORED_NULL);

        // Uninitialized map -> always false.
        assert!(!check_or_clear_api_mirrored(&slots, 0, t1));

        let backing = slots.get_or_init(|| {
            (0..8)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect()
        });
        backing[3].store(t1, std::sync::atomic::Ordering::Release);

        // Exact API-mirrored record hits (no false positive on fallback check).
        assert!(check_or_clear_api_mirrored(&slots, 3, t1));
        assert!(check_or_clear_api_mirrored(&slots, 3, t1));

        // Raw CPU overwrite with a different view misses AND clears the stale tag
        // so an ABA write back to `t1` is never mistakenly treated as mirrored.
        assert!(!check_or_clear_api_mirrored(&slots, 3, t2));
        assert!(!check_or_clear_api_mirrored(&slots, 3, t1));

        // API null clear matches null overwrite, misses if overwritten by a raw view.
        backing[4].store(t_null, std::sync::atomic::Ordering::Release);
        assert!(check_or_clear_api_mirrored(&slots, 4, t_null));
        assert!(!check_or_clear_api_mirrored(&slots, 4, t1));
        assert!(!check_or_clear_api_mirrored(&slots, 4, t_null));

        // Out-of-bounds index safely returns false.
        assert!(!check_or_clear_api_mirrored(&slots, 99, t1));
    }
}
