//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod direct;
#[cfg(windows)]
pub(crate) mod thin;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// With `VICTORY_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
    /// With `VICTORY_DIRECT_COM=1` on eligible list kinds: uncontended per-list
    /// Direct-to-COM state (zero `Mutex` and zero `Front::words`).
    #[cfg(windows)]
    direct: direct::DirectState,
}

#[cfg(windows)]
impl List {
    #[inline]
    fn with_state_mut<R>(&self, f: impl FnOnce(&mut crate::draw::State) -> R) -> R {
        if self.direct.is_active() {
            // SAFETY: Direct-to-COM lists enforce single-writer ownership between
            // `Reset` and `Close` and exclusive submit-thread access after `Close`.
            return unsafe { self.direct.with_state_unchecked(f) };
        }
        f(&mut self.state.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let obj = unsafe { &*this.cast::<List>() };
    obj.with_state_mut(|state| f(list, state));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Acquires `(HostList, MutexGuard<draw::State>)` once for a contiguous run of
/// state/draw ops in `list::thin::translate`, avoiding 45k-71k per-call Mutex locks/frame.
#[cfg(windows)]
#[inline]
pub(super) fn lock_state<'a>(
    this: This,
) -> Option<(&'a crate::host::HostList, std::sync::MutexGuard<'a, crate::draw::State>)> {
    let list = host_list(this)?;
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    Some((list, state.lock().unwrap_or_else(|e| e.into_inner())))
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.with_state_mut(|s| s.tables_done());
        }
    }
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _tables: crate::draw::DetachedTables,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` (64 submissions)
    /// allocator delay: preventing dynamic slot exhaustion at ~10k draws/frame.
    pub(crate) fn release_tables(&mut self) {
        self._tables.tables_done();
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
#[cfg(windows)]
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<Pool> = std::sync::Mutex::new(Pool {
    lists: Vec::new(),
    bytes: 0,
    low: 0,
    since_ms: 0,
});

/// The idle host lists, the upload memory they keep between them, and the
/// fewest there were since `since_ms`: as many as none took in that time,
/// which [`recycle`] may let go.
#[cfg(windows)]
struct Pool {
    lists: Vec<Idle>,
    bytes: u64,
    low: usize,
    since_ms: u64,
}

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1). `VICTORY_LIST_IDLE_MOST=N`: N instead of 512, from 16 to
/// 4096.
#[cfg(windows)]
fn idle_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let set = std::env::var("VICTORY_LIST_IDLE_MOST")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        set.map_or(256, |n: usize| n.clamp(16, 4096))
    })
}

/// The most upload memory idle host lists may keep between them (a list
/// keeps scratch chunks over a reset only while lists do not share them,
/// `VICTORY_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_BYTES: u64 = 512 << 20;

/// How long idle host lists none took may stay before some are let go, in
/// milliseconds (0, by default: they stay, as before;
/// `VICTORY_LIST_IDLE_TRIM_S=N`, N seconds, 10 to try). A D3D12 allocator
/// keeps its memory over a reset, so an idle list keeps the most its
/// commands ever took.
#[cfg(windows)]
fn trim_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let set = std::env::var("VICTORY_LIST_IDLE_TRIM_S")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        set.map_or(0, |s: u64| s.saturating_mul(1000))
    })
}

/// Idle host lists a trim always leaves.
#[cfg(any(windows, test))]
const TRIM_FLOOR: usize = 16;
/// The most idle host lists one trim lets go.
#[cfg(any(windows, test))]
const TRIM_PER_TICK: usize = 32;

/// How many idle host lists a trim lets go when `low` of them were never
/// taken in its window: those above `floor`, `per_tick` at most.
#[cfg(any(windows, test))]
fn trim_count(low: usize, floor: usize, per_tick: usize) -> usize {
    low.saturating_sub(floor).min(per_tick)
}

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.lists.pop();
        if let Some(Idle(_, bytes)) = &taken {
            idle.bytes -= bytes;
        }
        idle.low = idle.low.min(idle.lists.len());
        taken
    };
    match idle {
        Some(Idle(list, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// Drops every idle host list immediately to reclaim command-allocator and
/// shared GPU memory after an `E_OUTOFMEMORY` allocation failure.
#[cfg(windows)]
pub(crate) fn drain_idle() -> usize {
    let gone: Vec<Idle> = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        idle.bytes = 0;
        idle.low = 0;
        std::mem::take(&mut idle.lists)
    };
    let n = gone.len();
    drop(gone);
    n
}

#[cfg(windows)]
pub(crate) fn trim_idle(keep: usize) {
    let mut dropped = Vec::new();
    {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        while idle.lists.len() > keep {
            if let Some(item) = idle.lists.pop() {
                idle.bytes -= item.1;
                dropped.push(item);
            }
        }
        idle.low = idle.low.min(idle.lists.len());
    }
    drop(dropped);
}

/// Periodically trims unused idle `HostList` allocators from `IDLE` even when
/// no new submissions recycle lists.
#[cfg(windows)]
pub(crate) fn trim_idle_periodic() {
    let window = trim_ms().max(20_000);
    let floor = idle_most().min(64).max(TRIM_FLOOR);
    let gone: Vec<Idle> = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let now = crate::host::now_ms();
        if idle.since_ms == 0 {
            idle.since_ms = now;
            idle.low = idle.lists.len();
            return;
        }
        if now.saturating_sub(idle.since_ms) < window {
            return;
        }
        let n = trim_count(idle.low, floor, TRIM_PER_TICK);
        let gone: Vec<Idle> = idle.lists.drain(..n).collect();
        idle.bytes -= gone.iter().map(|Idle(_, b)| b).sum::<u64>();
        idle.low = idle.lists.len();
        idle.since_ms = now;
        gone
    };
    drop(gone);
}

/// Strips any retained `HostList`, uploads, earlier parts, and `draw::State`
/// from a thin back-list before it rests in `thin::BACKS`, returning an unused
/// `HostList` to the bounded `IDLE` pool (or dropping it if full).
#[cfg(windows)]
fn strip_back_host(this: This) {
    if this.is_null() {
        return;
    }
    // SAFETY: `this` is an exclusively owned `List` leaving a `thin::Recording`.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    list.earlier.clear();
    list.gate.clear();
    {
        let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
        if crate::host::emergency_pressure() {
            state.reset_cold(std::ptr::null());
        } else {
            state.reset(std::ptr::null());
        }
    }
    if let Some(host) = list.host.take() {
        let limit = if crate::host::emergency_pressure() {
            idle_most().min(8)
        } else {
            idle_most()
        };
        if !host.should_retire() && pools() {
            let can_keep = IDLE.lock().unwrap_or_else(|e| e.into_inner()).lists.len() < limit;
            if can_keep {
                host.reset();
                let bytes = host.scratch_kept();
                let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
                if idle.lists.len() < limit && idle.bytes + bytes <= IDLE_BYTES {
                    idle.lists.push(Idle(host, bytes));
                    idle.bytes += bytes;
                    return;
                }
            }
        }
        drop(host);
    }
}

/// A non-thin shell `List` with `host: None` for `thin::back_list`; its first
/// `RESET` op populates `host` via `fresh_list()`.
#[cfg(windows)]
fn boxed_no_host(kind: u32) -> Box<List> {
    Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        host: None,
        state: std::sync::Mutex::new(crate::draw::State::default()),
        earlier: Vec::new(),
        gate: Vec::new(),
        thin: Default::default(),
        direct: direct::DirectState::inactive(),
    })
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    keep_idle(
        lists.into_iter().map(|Detached { host, _uploads, _tables }| {
            // The descriptor slots and the upload memory its commands named.
            drop(_tables);
            drop(_uploads);
            host
        }),
        ran,
    );
}

/// [`recycle`] for lists sent ahead whose flight has landed: what their
/// commands held waits `bury_lag` more submissions via `retire`, while the
/// host lists and their allocators/preludes are reset and returned to the
/// pool immediately so command-allocator memory does not accumulate.
#[cfg(windows)]
pub(crate) fn recycle_landed(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        crate::host::retire(lists);
        return;
    }
    keep_idle(
        lists.into_iter().map(|Detached { host, _uploads, _tables }| {
            let held = host.take_held();
            crate::host::retire((held, _uploads, _tables));
            host
        }),
        ran,
    );
}

#[cfg(windows)]
fn keep_idle(lists: impl Iterator<Item = crate::host::HostList>, ran: &[usize]) {
    let limit = if crate::host::emergency_pressure() {
        idle_most().min(8)
    } else {
        idle_most()
    };
    for (i, host) in lists.enumerate() {
        if !ran.contains(&i)
            || host.should_retire()
            || IDLE.lock().unwrap_or_else(|e| e.into_inner()).lists.len() >= limit
        {
            // Route rejected/retired HostLists through `bury_lag` so D3D12
            // command allocators and `indirect_args` never free ahead of GPU lag.
            crate::host::retire(host);
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.lists.len() < limit && idle.bytes + bytes <= IDLE_BYTES {
            idle.lists.push(Idle(host, bytes));
            idle.bytes += bytes;
        } else {
            drop(idle);
            crate::host::retire(host);
        }
    }
    let window = trim_ms();
    if window == 0 {
        return;
    }
    // What none took in the window goes, the longest idle first (the bottom
    // of the stack), dropped out of the lock as a full pool drops a list.
    let gone: Vec<Idle> = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let now = crate::host::now_ms();
        if now.saturating_sub(idle.since_ms) < window {
            return;
        }
        let n = trim_count(idle.low, TRIM_FLOOR, TRIM_PER_TICK);
        let gone: Vec<Idle> = idle.lists.drain(..n).collect();
        idle.bytes -= gone.iter().map(|Idle(_, b)| b).sum::<u64>();
        idle.low = idle.lists.len();
        idle.since_ms = now;
        gone
    };
    drop(gone);
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.with_state_mut(|s| s.replay(host));
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.take() else {
            continue;
        };
        if list.direct.is_active() && list.direct.force_close_on_detach() {
            host.close();
        }
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = {
            let mut u = list.uploads.lock().unwrap_or_else(|e| e.into_inner());
            if u.is_empty() { Vec::new() } else { std::mem::take(&mut *u) }
        };
        let tables = list.with_state_mut(|s| s.take_detached_tables());
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _tables: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _tables: tables,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<Detached> = Vec::with_capacity(lists.len());
    let mut order = Vec::with_capacity(lists.len());
    let mut seen_stack: [This; 16] = [std::ptr::null(); 16];
    let mut seen_heap: Vec<This> = if lists.len() > seen_stack.len() {
        Vec::with_capacity(lists.len())
    } else {
        Vec::new()
    };
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if lists.len() > 1 {
            let seen = if lists.len() <= seen_stack.len() {
                &seen_stack[..taken.len()]
            } else {
                &seen_heap[..]
            };
            if let Some(i) = seen.iter().position(|&t| t == this) {
                order.push(i);
                continue;
            }
        }
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, tables) = unsafe {
            let Some(host) = (*list).host.take() else {
                continue;
            };
            if (*list).direct.is_active() && (*list).direct.force_close_on_detach() {
                host.close();
            }
            let uploads = {
                let mut u = (*list).uploads.lock().unwrap_or_else(|e| e.into_inner());
                if u.is_empty() { Vec::new() } else { std::mem::take(&mut *u) }
            };
            let tables = (*list).with_state_mut(|s| s.take_detached_tables());
            (host, uploads, tables)
        };
        let idx = taken.len();
        order.push(idx);
        if lists.len() > 1 {
            if lists.len() <= seen_stack.len() {
                seen_stack[idx] = this;
            } else {
                seen_heap.push(this);
            }
        }
        taken.push(Detached {
            host,
            _uploads: uploads,
            _tables: tables,
        });
    }
    (taken, order)
}

/// Whether `this` is a Stage 4A Direct-to-COM command list (`VICTORY_DIRECT_COM=1`).
#[cfg(windows)]
#[inline]
pub(crate) fn is_direct_com(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).direct.is_active() }
}

/// Hands the already-closed [`crate::host::HostList`] (along with its uploads and
/// detached dynamic descriptor tables) directly from a Direct-to-COM [`List`] to
/// `queue.rs` at `ExecuteCommandLists` with zero `Recording::wait()` and zero
/// `thin` worker synchronization.
#[cfg(windows)]
pub(crate) fn take_direct_host(this: This) -> Option<Detached> {
    if this.is_null() {
        return None;
    }
    // SAFETY: one of our Direct-to-COM lists, closed and submitted: nothing
    // records into it until the title resets it.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.direct.is_active() {
        return None;
    }
    let host = list.host.take()?;
    if list.direct.force_close_on_detach() {
        host.close();
    }
    let uploads = {
        let mut u = list.uploads.lock().unwrap_or_else(|e| e.into_inner());
        if u.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut *u)
        }
    };
    // SAFETY: list is closed and exclusively owned during submission detach.
    let tables = unsafe { list.direct.with_state_unchecked(|s| s.take_detached_tables()) };
    Some(Detached {
        host,
        _uploads: uploads,
        _tables: tables,
    })
}

/// Takes the already-closed host sides of a batch of Direct-to-COM lists via
/// [`take_direct_host`], deduplicating repeated list pointers in exact submission order.
#[cfg(windows)]
pub(crate) fn detach_direct(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<Detached> = Vec::with_capacity(lists.len());
    let mut order = Vec::with_capacity(lists.len());
    let mut seen_stack: [This; 16] = [std::ptr::null(); 16];
    let mut seen_heap: Vec<This> = if lists.len() > seen_stack.len() {
        Vec::with_capacity(lists.len())
    } else {
        Vec::new()
    };
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if lists.len() > 1 {
            let seen = if lists.len() <= seen_stack.len() {
                &seen_stack[..taken.len()]
            } else {
                &seen_heap[..]
            };
            if let Some(i) = seen.iter().position(|&t| t == this) {
                order.push(i);
                continue;
            }
        }
        let Some(detached) = take_direct_host(this) else {
            continue;
        };
        let idx = taken.len();
        order.push(idx);
        if lists.len() > 1 {
            if lists.len() <= seen_stack.len() {
                seen_stack[idx] = this;
            } else {
                seen_heap.push(this);
            }
        }
        taken.push(detached);
    }
    (taken, order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    if direct::enabled() && direct::eligible_kind(kind) {
        return object::hand_out(LIST, boxed_direct(kind, pipeline), iid, &LIST_IIDS, out);
    }
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out)
}

/// A Stage 4A Direct-to-COM command list (`VICTORY_DIRECT_COM=1`): records directly
/// onto its per-list `HostList` and uncontended `DirectState` on the title thread.
#[cfg(windows)]
fn boxed_direct(kind: u32, pipeline: This) -> Box<List> {
    Box::new(List {
        object: if crate::device::newer() {
            Object::new(&direct::NEWER_DIRECT_COM_FUNCTIONS)
        } else {
            Object::new(&direct::DIRECT_COM_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        host: fresh_list(),
        state: std::sync::Mutex::new(crate::draw::State::default()),
        earlier: Vec::new(),
        gate: Vec::new(),
        thin: Default::default(),
        direct: direct::DirectState::new_active(pipeline),
    })
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: if !thin {
            fresh_list()
        } else {
            None
        },
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
        #[cfg(windows)]
        direct: direct::DirectState::inactive(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    // A wait recorded and never submitted goes with the recording.
    // When `queue::cuts()` is active on Windows, `wait_for` cuts lists directly
    // and never pushes to `VALUE_WAITS`, avoiding the global lock on every reset.
    #[cfg(windows)]
    let clear_value_waits = !crate::queue::cuts();
    #[cfg(not(windows))]
    let clear_value_waits = true;
    if clear_value_waits {
        VALUE_WAITS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&(list, _)| list != this as usize);
    }
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let had_host = {
            let list = unsafe { &mut *this.cast_mut().cast::<List>() };
            list.earlier.clear();
            list.gate.clear();
            let had = list.host.is_some();
            if !had {
                list.host = fresh_list();
            }
            had
        };
        with_state(this, |host, state| {
            if had_host {
                host.reset();
            }
            state.reset(pipeline);
        });
    }
    crate::pipeline::bound(pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            let before_legal = crate::host::legal_state(texture, before);
            let after_legal = crate::host::legal_state(texture, wanted);
            if before_legal == after_legal {
                return None;
            }
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before_legal) << 32),
                last: u64::from(after_legal),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        if count > 0 {
            with_state(this, |_, state| state.synced());
        }
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut host: crate::draw::Few<Barrier, 16> = crate::draw::Few::new_with(UAV_BARRIER);
        let mut needs_uav = false;
        for b in barriers {
            if let Some(hb) = host_barrier(list, b) {
                host.push(hb);
            } else if !needs_uav
                && b.kind != 1
                && !b.first.is_null()
                && crate::resource::buffer_bytes(b.first).is_some()
            {
                needs_uav = true;
            }
        }
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if needs_uav {
            with_state(this, |_, state| {
                state.clear_stage_dirty(
                    crate::draw::STAGE_DIRTY_CS
                        | crate::draw::STAGE_DIRTY_GFX
                        | crate::draw::STAGE_READ_CS
                        | crate::draw::STAGE_READ_GFX,
                );
                state.uav_clear_all();
            });
            host.push(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::*;
            if crate::host::rec::enhanced_tex_barriers() && list.list.raw7().is_some() {
                const _: () = assert!(
                    size_of::<This>()
                        == size_of::<std::mem::ManuallyDrop<Option<ID3D12Resource>>>()
                );
                for hb in host.iter() {
                    match hb.kind {
                        0 => {
                            let before_legal = (hb.second >> 32) as u32;
                            let after_legal = hb.last as u32;
                            // SAFETY: borrowed COM pointer kept alive by `list.states`.
                            let res: std::mem::ManuallyDrop<Option<ID3D12Resource>> =
                                unsafe { std::mem::transmute_copy(&hb.first) };
                            if let Some(tex) = res.as_ref() {
                                // SAFETY: open list7 and live texture.
                                unsafe {
                                    list.list.texture_transition(tex, before_legal, after_legal);
                                }
                            }
                        }
                        1 => {
                            let gb = D3D12_GLOBAL_BARRIER {
                                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                            };
                            // SAFETY: open list7 and valid global barrier.
                            unsafe { list.list.enhanced_global_barriers(&[gb]) };
                        }
                        2 => {
                            if hb.first.is_null() {
                                let gb = D3D12_GLOBAL_BARRIER {
                                    SyncBefore: D3D12_BARRIER_SYNC_ALL_SHADING,
                                    SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
                                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                    AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                };
                                // SAFETY: open list7 and valid global UAV barrier.
                                unsafe { list.list.enhanced_global_barriers(&[gb]) };
                            } else {
                                // SAFETY: borrowed COM pointer kept alive by title/list.
                                let res: std::mem::ManuallyDrop<Option<ID3D12Resource>> =
                                    unsafe { std::mem::transmute_copy(&hb.first) };
                                if res.is_some() {
                                    let tb = D3D12_TEXTURE_BARRIER {
                                        SyncBefore: D3D12_BARRIER_SYNC_ALL_SHADING,
                                        SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
                                        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                        LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                                        LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                                        pResource: res,
                                        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                                            IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                            NumMipLevels: 0,
                                            FirstArraySlice: 0,
                                            NumArraySlices: 0,
                                            FirstPlane: 0,
                                            NumPlanes: 0,
                                        },
                                        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
                                    };
                                    // SAFETY: open list7 and live borrowed texture.
                                    unsafe { list.list.enhanced_texture_barriers(&[tb]) };
                                }
                            }
                        }
                        _ => {}
                    }
                }
            } else {
                const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
                // SAFETY: the same layout; borrowed resource pointers, never
                // released through this slice.
                let host = unsafe {
                    std::slice::from_raw_parts(
                        host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                        host.len(),
                    )
                };
                // SAFETY: an open list and live resources.
                unsafe { list.list.barriers(host) };
            }
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
/// Routes 100% of transitions through [`crate::host::rec::Rec::texture_transition`]
/// (All-or-Nothing Enhanced Texture Barriers when enabled, legacy otherwise).
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(texture, state);
        // SAFETY: an open list and a live texture (the list's states hold it).
        unsafe { list.list.texture_transition(texture, before, state) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let placed = list.place_copy(to as usize, from as usize, len);
    // `VICTORY_BVH_SIZE_COPY`: a small copy out of the builder's sizes goes
    // behind the list.
    let late = !placed && crate::host::HostList::late_size_copy(to as usize, from as usize, len);
    if late {
        list.defer_write(to, crate::queue::Written::From(from as u64), len);
    } else if placed {
        with_state(this, |_, state| state.copied());
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        buffer_copy(this, list, to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    with_state(this, |_, state| state.mark_copy());
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(from) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::host_written(dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.mark_copy());
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        // The source texture of a texture to texture copy, for [`bc_across`].
        let mut source_texture: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> = None;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let buffer = match list.place_source(data as usize, bytes as usize) {
                // What shaders wrote to it, at this place of the list.
                Some(buffer) => buffer,
                None => {
                    let Some((buffer, staging)) = list.upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can
                    // report its address as MEM_FREE, so use the host-upload
                    // path.
                    list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                    buffer
                }
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            source_texture = Some(texture.clone());
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(texture) {
                crate::texture::upload(list, src.resource, texture);
            }
            if !same {
                ensure_state(list, src.resource, COPY_SOURCE);
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`VICTORY_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("VICTORY_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if over != 0 && crate::texture::title_written(to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    ensure_state(list, dst.resource, COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, to);
                }
            } else {
                crate::texture::upload(list, dst.resource, to);
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state(list, dst.resource, COPY_SOURCE);
            }
        }
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst.footprint.offset as u32));
        crate::texture::host_written(dst.resource);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // Block-compressed formats of two families (BC3 into BC7): through a buffer of ours.
        let across = source_texture
            .as_ref()
            .and_then(|source| bc_across(list, source, &from, to, host_box));
        if let Some((buffer, region)) = &across {
            bc_from_buffer(list, buffer, region, to, &to_location, x, y, z);
        } else {
            // SAFETY: an open list; both locations in the host's layout, naming
            // live resources; the box is the title's (same layout).
            unsafe {
                list.list.CopyTextureRegion(
                    (&raw const to_location).cast(),
                    x,
                    y,
                    z,
                    (&raw const from).cast(),
                    host_box,
                )
            };
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// A block-compressed format's family and the bytes of its 4x4 block (DXGI's numbers):
/// BC1 to BC7, each with its typeless, UNORM (or SNORM, UF16, SF16) and sRGB forms.
#[cfg(windows)]
fn bc_family(format: u32) -> Option<(u32, u64)> {
    Some(match format {
        70..=72 => (1, 8),
        73..=75 => (2, 16),
        76..=78 => (3, 16),
        79..=81 => (4, 8),
        82..=84 => (5, 16),
        94..=96 => (6, 16),
        97..=99 => (7, 16),
        _ => return None,
    })
}

/// A texture to texture copy between block-compressed formats of two families with blocks
/// of one size (e.g. BC3_TYPELESS into BC7_TYPELESS atlas bakes): the console copies raw
/// block bytes, whereas D3D12 refuses a direct `CopyTextureRegion` and fails to close the
/// command list (device lost). Copies the source region into a scratch buffer laid out in
/// the source's format so [`bc_from_buffer`] can copy it into the destination in theirs.
#[cfg(windows)]
fn bc_across(
    list: &crate::host::HostList,
    source: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    from: &CopyLocation,
    to: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    host_box: Option<*const windows::Win32::Graphics::Direct3D12::D3D12_BOX>,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, [u32; 6])> {
    use windows::Win32::Graphics::Direct3D12::*;
    // SAFETY: live resources.
    let (s, d) = unsafe { (source.GetDesc(), to.GetDesc()) };
    let ((sf, block), (df, dblock)) = (bc_family(s.Format.0 as u32)?, bc_family(d.Format.0 as u32)?);
    if sf == df || block != dblock {
        return None;
    }
    let region = match host_box {
        Some(b) => {
            // SAFETY: the title's box, in the host's layout.
            let b = unsafe { *b };
            [b.left, b.top, b.front, b.right, b.bottom, b.back]
        }
        None => {
            let levels = u32::from(s.MipLevels.max(1));
            let level = (from.footprint.offset as u32) % levels;
            let depth = if s.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                (u32::from(s.DepthOrArraySize) >> level).max(1)
            } else {
                1
            };
            [0, 0, 0, ((s.Width >> level) as u32).max(1), (s.Height >> level).max(1), depth]
        }
    };
    let width = region[3].checked_sub(region[0])?;
    let height = region[4].checked_sub(region[1])?;
    let depth = region[5].checked_sub(region[2])?;
    if width == 0 || height == 0 || depth == 0 {
        return None;
    }
    let (blocks_w, blocks_h) = (width.div_ceil(4), height.div_ceil(4));
    let row_pitch = (u64::from(blocks_w) * block).next_multiple_of(256) as u32;
    let bytes = u64::from(row_pitch) * u64::from(blocks_h) * u64::from(depth);
    let host = crate::host::host()?;
    let buffer = list.between(host, bytes)?;
    let into = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer; the location never releases it.
        pResource: unsafe { std::mem::transmute_copy(&buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: s.Format,
                    Width: blocks_w * 4,
                    Height: blocks_h * 4,
                    Depth: depth,
                    RowPitch: row_pitch,
                },
            },
        },
    };
    let area = D3D12_BOX {
        left: region[0],
        top: region[1],
        front: region[2],
        right: region[3],
        bottom: region[4],
        back: region[5],
    };
    // SAFETY: an open list; source is in COPY_SOURCE, `buffer` starts in COMMON
    // (promoted to COPY_DEST) and is kept alive by the list until reset.
    unsafe {
        list.list.CopyTextureRegion(&into, 0, 0, 0, (&raw const *from).cast(), Some(&area));
        list.list.ResourceBarrier(&[crate::host::transition(
            &buffer,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(
            from = s.Format.0,
            to = d.Format.0,
            width,
            height,
            "a copy between block-compressed formats of two families goes through a buffer (the card refuses it direct)"
        );
    }
    Some((buffer, [width, height, depth, blocks_w * 4, blocks_h * 4, row_pitch]))
}

/// [`bc_across`]'s buffer into `target` at `location` (`x`, `y`, `z`), laid out in the
/// target's own format: the region's blocks as the source held them.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn bc_from_buffer(
    list: &crate::host::HostList,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    region: &[u32; 6],
    target: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    location: &CopyLocation,
    x: u32,
    y: u32,
    z: u32,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let [width, height, depth, foot_w, foot_h, row_pitch] = *region;
    // SAFETY: a live resource.
    let format = unsafe { target.GetDesc() }.Format;
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer; the location never releases it.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: foot_w,
                    Height: foot_h,
                    Depth: depth,
                    RowPitch: row_pitch,
                },
            },
        },
    };
    let area = D3D12_BOX { left: 0, top: 0, front: 0, right: width, bottom: height, back: depth };
    // SAFETY: an open list; buffer is COPY_SOURCE, target is COPY_DEST.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const *location).cast(), x, y, z, &from, Some(&area))
    };
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let buffer = host.read_back_buffer(size).ok_or("no read-back buffer")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(texture) {
        crate::texture::upload(list, src.resource, texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.mark_copy());
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, to, Some(dst_sub));
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let Some(rtv) = host.rtv(Some(texture), record.desc().as_ref()) else {
            return;
        };
        ensure_state(list, record.resource, RENDER_TARGET);
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list.ClearRenderTargetView(rtv.handle, color, rects);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let Some(dsv) = host.dsv(texture, record.depth_desc().as_ref()) else {
            return;
        };
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv.handle, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        if list.place_copy(dst as usize, src as usize, len) {
            with_state(this, |_, state| state.copied());
            return;
        }
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    {
        with_state(this, |_, state| state.synced());
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::*;
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            with_state(this, |_, state| {
                state.clear_stage_dirty(
                    crate::draw::STAGE_DIRTY_CS
                        | crate::draw::STAGE_DIRTY_GFX
                        | crate::draw::STAGE_READ_CS
                        | crate::draw::STAGE_READ_GFX,
                );
                state.uav_clear_all();
            });
            if crate::host::enhanced_barriers() && list.list.raw7().is_some() {
                let gb = D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_ALL_SHADING,
                    SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                };
                // SAFETY: an open list7 and valid global UAV barrier.
                unsafe { list.list.enhanced_global_barriers(&[gb]) };
            } else {
                // SAFETY: the same layout; no resource named.
                let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                // SAFETY: an open list.
                unsafe { list.list.barriers(&[barrier]) };
            }
        }
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && count > 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    by
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

#[cfg(windows)]
fn barrier_parse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BARRIER_PARSE").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
fn barrier_track_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BARRIER_TRACK").is_none_or(|v| v != "0"))
}

/// Whether intra-list disjoint UAV barrier elision is enabled
/// (`VICTORY_UAV_ELIDE=1`, opt-in; default OFF because deferring CS-only UAV
/// flushes can keep `STAGE_DIRTY_CS` armed into later cross-stage barriers).
#[cfg(windows)]
pub(super) fn uav_elide_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UAV_ELIDE").is_some_and(|v| v == "1"))
}

/// `[skipped_no_uav, synced_only, global_uav]` counts for parsed `+0x490` barriers.
#[cfg(windows)]
static BARRIER_PARSE_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `[enh_skip_clean, enh_cs_before, enh_gfx_before, enh_war_only, enh_all_cross]`
/// counts for `+0x490` GPU barriers.
#[cfg(windows)]
static BARRIER_ENH_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// `[disjoint_elided, intersecting_dirty, opaque_fallback]` counts for
/// intra-list disjoint UAV elision (`VICTORY_UAV_ELIDE`).
#[cfg(windows)]
static BARRIER_UAV_ELIDE_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(windows)]
pub(crate) fn take_barrier_parse_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| BARRIER_PARSE_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

#[cfg(windows)]
pub(crate) fn take_barrier_enh_stats() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| BARRIER_ENH_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn take_barrier_uav_elide_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| BARRIER_UAV_ELIDE_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Result of narrowing a `+0x490` barrier against the list's tracked dirty/read stages.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NarrowedBarrier {
    pub(crate) barrier: Option<windows::Win32::Graphics::Direct3D12::D3D12_GLOBAL_BARRIER>,
    pub(crate) full_fence: bool,
    pub(crate) clear_mask: u8,
    pub(crate) bucket: usize, // 0=skip_clean, 1=cs_before, 2=gfx_before, 3=war_only, 4=all_cross
}

/// Sanitizes Xbox Scarlett `D3D12_BARRIER_SYNC` + `D3D12_BARRIER_ACCESS` pairs
/// into a strictly PC-valid `D3D12_GLOBAL_BARRIER`. Returns `(barrier, full_compute_fence)`.
#[cfg(windows)]
pub(crate) fn sanitize_global_barrier(
    raw_sb: u32,
    raw_sa: u32,
    raw_ab: u32,
    raw_aa: u32,
) -> (windows::Win32::Graphics::Direct3D12::D3D12_GLOBAL_BARRIER, bool) {
    use windows::Win32::Graphics::Direct3D12::*;
    const S_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const S_DRAW: u32 = D3D12_BARRIER_SYNC_DRAW.0 as u32;
    const S_IDX: u32 = D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32;
    const S_VS: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
    const S_PS: u32 = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    const S_DS: u32 = D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32;
    const S_RT: u32 = D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32;
    const S_CS: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    const S_COPY: u32 = D3D12_BARRIER_SYNC_COPY.0 as u32;
    const S_RES: u32 = D3D12_BARRIER_SYNC_RESOLVE.0 as u32;
    const S_IND: u32 = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32;
    const S_PRED: u32 = D3D12_BARRIER_SYNC_PREDICATION.0 as u32;
    const S_ALL_SH: u32 = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    const S_NON_PS: u32 = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
    const S_CLR_UAV: u32 = D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32;
    const VALID_SYNC: u32 = S_ALL
        | S_DRAW
        | S_IDX
        | S_VS
        | S_PS
        | S_DS
        | S_RT
        | S_CS
        | S_COPY
        | S_RES
        | S_IND
        | S_PRED
        | S_ALL_SH
        | S_NON_PS
        | S_CLR_UAV;

    const A_VB: u32 = D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32;
    const A_CBV: u32 = D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32;
    const A_IB: u32 = D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32;
    const A_RT: u32 = D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32;
    const A_UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    const A_DSW: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
    const A_DSR: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32;
    const A_SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const A_IND: u32 = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32;
    const A_PRED: u32 = D3D12_BARRIER_ACCESS_PREDICATION.0 as u32;
    const A_CP_D: u32 = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
    const A_CP_S: u32 = D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
    const A_RES_D: u32 = D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32;
    const A_RES_S: u32 = D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32;
    const A_VRS: u32 = D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32;
    const A_NONE: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    const A_EXCL_WRITE: u32 = A_RT | A_DSW | A_CP_D | A_RES_D;

    let sync_supports = |bit: u32| -> u32 {
        match bit {
            S_DRAW => A_VB | A_CBV | A_IB | A_RT | A_UAV | A_DSW | A_DSR | A_SRV | A_IND | A_VRS,
            S_IDX => A_IB,
            S_VS | S_NON_PS => A_VB | A_CBV | A_SRV | A_UAV,
            S_PS => A_CBV | A_SRV | A_UAV | A_VRS,
            S_CS => A_CBV | A_SRV | A_UAV,
            // D3D12 Enhanced Barriers: VRS is PIXEL_SHADING/DRAW/ALL only, not ALL_SHADING.
            S_ALL_SH => A_VB | A_CBV | A_SRV | A_UAV,
            S_DS => A_DSW | A_DSR,
            S_RT => A_RT,
            S_COPY => A_CP_D | A_CP_S,
            S_RES => A_RES_D | A_RES_S,
            S_IND => A_IND | A_PRED,
            S_CLR_UAV => A_UAV,
            _ => 0,
        }
    };

    let sanitize_pair = |raw_s: u32, raw_a: u32, allow_narrow_strip: bool, is_before: bool| -> (u32, u32) {
        let mut s = if raw_s == 0 || (raw_s & !VALID_SYNC) != 0 || (raw_s & S_ALL) != 0 {
            S_ALL
        } else {
            raw_s
        };
        let a_clean = raw_a & !A_NONE;
        if a_clean == 0 {
            return (s, 0);
        }
        // D3D12_GLOBAL_BARRIER forbids DEPTH_STENCIL_WRITE in AccessBefore (AMD/DX12 runtime
        // rejects list.Close() with E_INVALIDARG); widen cleanly to ALL + COMMON.
        if is_before && (a_clean & A_DSW) != 0 {
            return (S_ALL, 0);
        }
        let mut allowed = 0u32;
        if s == S_ALL {
            allowed = A_VB | A_CBV | A_IB | A_RT | A_UAV | A_DSW | A_DSR | A_SRV
                | A_IND | A_PRED | A_CP_D | A_CP_S | A_RES_D | A_RES_S | A_VRS;
        } else {
            let mut rem = s;
            while rem != 0 {
                let bit = rem & rem.wrapping_neg();
                allowed |= sync_supports(bit);
                rem ^= bit;
            }
        }
        let filtered = a_clean & allowed;
        // Exclusive write accesses cannot be combined with any other access bit
        // in D3D12 Enhanced Barriers; collapse multi-bit combinations to COMMON.
        if (filtered & A_EXCL_WRITE) != 0 && filtered.count_ones() > 1 {
            return (s, 0);
        }
        if filtered != a_clean && !(allow_narrow_strip && filtered != 0) {
            return (S_ALL, 0);
        }
        // Every individual sync bit in a non-ALL Sync mask must support at least
        // one bit present in the paired Access mask (DX12 Enhanced Barrier spec).
        if s != S_ALL {
            let mut kept_s = 0u32;
            let mut rem = s;
            while rem != 0 {
                let bit = rem & rem.wrapping_neg();
                if (sync_supports(bit) & filtered) != 0 {
                    kept_s |= bit;
                }
                rem ^= bit;
            }
            if kept_s != s {
                if allow_narrow_strip && kept_s != 0 {
                    s = kept_s;
                } else {
                    return (S_ALL, 0);
                }
            }
        }
        (s, filtered)
    };

    let (mut sb, mut ab) = sanitize_pair(raw_sb, raw_ab, true, true);
    let (mut sa, mut aa) = sanitize_pair(raw_sa, raw_aa, false, false);
    let expand_common = |s: u32| -> Option<u32> {
        let non_shading = s & !(S_CS | S_PS | S_VS | S_ALL_SH | S_NON_PS);
        if s != 0 && non_shading == 0 {
            Some(A_UAV | A_SRV | A_CBV)
        } else if s == S_COPY {
            Some(A_CP_S)
        } else if s == S_IND {
            Some(A_IND)
        } else {
            None
        }
    };
    if ab == 0 && aa != 0 {
        if let Some(exp) = expand_common(sb) {
            ab = exp;
        } else {
            sb = S_ALL;
            sa = S_ALL;
            aa = 0;
        }
    } else if aa == 0 && ab != 0 {
        if let Some(exp) = expand_common(sa) {
            aa = exp;
        } else {
            sb = S_ALL;
            sa = S_ALL;
            ab = 0;
        }
    } else if ab == 0 && aa == 0 && (sb != S_ALL || sa != S_ALL) {
        if let (Some(eb), Some(ea)) = (expand_common(sb), expand_common(sa)) {
            ab = eb;
            aa = ea;
        } else {
            sb = S_ALL;
            sa = S_ALL;
        }
    }
    let covers_cs_before = (sb & (S_ALL | S_ALL_SH | S_CS | S_NON_PS)) != 0;
    let covers_cs_after = (sa & (S_ALL | S_ALL_SH | S_CS | S_NON_PS)) != 0;
    let covers_uav_before = ab == 0 || (ab & A_UAV) != 0;
    let full_compute_fence = covers_cs_before && covers_cs_after && covers_uav_before;
    (
        D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
            SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(ab as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
        },
        full_compute_fence,
    )
}

/// Narrows a `+0x490` barrier's `SyncBefore` using the command list's actual
/// tracked dirty/read stages (`stage_dirty`).
///
/// GTA VI's Scarlett state table (`0x144e3a780`) always puts `ALL_SHADING (0x1000)`
/// on UAV (`st=5`) and SRV (`st=1`). Narrowing `SyncBefore` to ONLY the stages
/// that actually wrote since the previous barrier avoids draining `GS+PS` on
/// compute-only chains, avoids `CS_PARTIAL_FLUSH` on graphics-only chains,
/// converts read-only -> UAV into a zero-L2-flush WAR sync, and skips redundant
/// back-to-back barriers with zero dirty work in between.
#[cfg(windows)]
pub(crate) fn narrow_global_barrier(
    stage_dirty: u8,
    raw_sb: u32,
    raw_sa: u32,
    raw_ab: u32,
    raw_aa: u32,
) -> NarrowedBarrier {
    use crate::draw::{STAGE_DIRTY_COPY, STAGE_DIRTY_CS, STAGE_DIRTY_GFX, STAGE_READ_CS, STAGE_READ_GFX};
    use windows::Win32::Graphics::Direct3D12::*;

    const S_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const S_DRAW: u32 = D3D12_BARRIER_SYNC_DRAW.0 as u32;
    const S_VS: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
    const S_PS: u32 = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    const S_CS: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    const S_COPY: u32 = D3D12_BARRIER_SYNC_COPY.0 as u32;
    const S_ALL_SH: u32 = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    const S_NON_PS: u32 = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
    const S_RT_MASK: u32 = (D3D12_BARRIER_SYNC_RAYTRACING.0
        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;
    const A_SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const A_WRITES: u32 = (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0) as u32;

    // Strip RT sync bits when software RT builder is off (0 RT work runs on GPU).
    let rt_strip = if crate::pipeline::builder_runs() { 0 } else { S_RT_MASK };
    let sb_in = if raw_sb == 0 { S_ALL } else { raw_sb & !rt_strip };
    let sa_in = if raw_sa == 0 { S_ALL } else { raw_sa & !rt_strip };

    // Build exact dirty SyncBefore subset covered by `sb_in`.
    let want_cs = (sb_in & (S_ALL | S_ALL_SH | S_CS | S_NON_PS)) != 0;
    let want_vs = (sb_in & (S_ALL | S_ALL_SH | S_NON_PS | S_DRAW | S_VS)) != 0;
    let want_ps = (sb_in & (S_ALL | S_ALL_SH | S_DRAW | S_PS)) != 0;
    let want_copy = (sb_in & (S_ALL | S_COPY)) != 0;
    // Keep any non-shading/non-copy explicit bits (e.g. EXECUTE_INDIRECT, RESOLVE, RT, DS).
    let explicit_other = sb_in & !(S_ALL | S_ALL_SH | S_NON_PS | S_DRAW | S_CS | S_PS | S_VS | S_COPY);

    let mut narrow_sb = explicit_other;
    if want_cs && (stage_dirty & STAGE_DIRTY_CS) != 0 {
        narrow_sb |= S_CS;
    }
    if (stage_dirty & STAGE_DIRTY_GFX) != 0 {
        if want_vs { narrow_sb |= S_VS; }
        if want_ps { narrow_sb |= S_PS; }
    }
    if want_copy && (stage_dirty & STAGE_DIRTY_COPY) != 0 {
        narrow_sb |= S_COPY;
    }

    // Zero dirty writers in any requested stage!
    if narrow_sb == 0 {
        let writes_after = raw_aa == 0 || (raw_aa & A_WRITES) != 0;
        let mut war_sb = 0u32;
        if writes_after {
            if want_cs && (stage_dirty & STAGE_READ_CS) != 0 {
                war_sb |= S_CS;
            }
            if (stage_dirty & STAGE_READ_GFX) != 0 {
                if want_vs { war_sb |= S_VS; }
                if want_ps { war_sb |= S_PS; }
            }
        }
        if war_sb == 0 {
            // Completely redundant barrier (no dirty writes and no pending WAR reads)!
            return NarrowedBarrier {
                barrier: None,
                full_fence: false,
                clear_mask: 0,
                bucket: 0,
            };
        }
        // Pure WAR (SRV -> writer): wait for read-only shaders without L2 cache flush!
        let (gb, _) = sanitize_global_barrier(war_sb, sa_in, A_SRV, raw_aa);
        let mut clr = 0u8;
        if (war_sb & S_CS) != 0 { clr |= STAGE_READ_CS; }
        if (war_sb & (S_VS | S_PS)) != 0 { clr |= STAGE_READ_GFX; }
        return NarrowedBarrier {
            barrier: Some(gb),
            full_fence: false,
            clear_mask: clr,
            bucket: 3,
        };
    }

    let (gb, full_fence) = sanitize_global_barrier(narrow_sb, sa_in, raw_ab, raw_aa);
    let gsb = gb.SyncBefore.0 as u32;
    let mut clr = 0u8;
    if (gsb & (S_ALL | S_ALL_SH | S_CS | S_NON_PS)) != 0 {
        clr |= STAGE_DIRTY_CS | STAGE_READ_CS;
    }
    if (gsb & (S_ALL | S_ALL_SH | S_PS | S_VS | S_DRAW)) != 0 {
        clr |= STAGE_DIRTY_GFX | STAGE_READ_GFX;
    }
    if (gsb & (S_ALL | S_COPY)) != 0 {
        clr |= STAGE_DIRTY_COPY;
    }
    let bucket = if gsb == S_CS {
        1 // CS-only before (zero PS/VS/DB/CB drain!)
    } else if (gsb & (S_ALL | S_ALL_SH | S_CS | S_NON_PS)) == 0 {
        2 // GFX/COPY-only before (zero CS_PARTIAL_FLUSH!)
    } else {
        4 // multi-stage / ALL
    };
    NarrowedBarrier {
        barrier: Some(gb),
        full_fence,
        clear_mask: clr,
        bucket,
    }
}

/// Combined result of narrowing a split-group `+0x490` [`thin::BarrierSummary`]
/// against `draw::State`'s stage-dirty bits and fail-closed per-list UAV tracker.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitNarrowResult {
    pub(crate) barriers: [windows::Win32::Graphics::Direct3D12::D3D12_GLOBAL_BARRIER; 4],
    pub(crate) len: usize,
    pub(crate) full_fence: bool,
    pub(crate) bucket: usize,
    pub(crate) elide_stat: Option<usize>,
}

/// Narrows each active homogeneous bucket of `effective` independently and
/// applies fail-closed intra-list disjoint UAV elision on `BUCKET_UAV_SHADING`.
#[cfg(windows)]
pub(crate) fn narrow_split_barrier_summary(
    state: &mut crate::draw::State,
    effective: &thin::BarrierSummary,
    track_on: bool,
    elide_on: bool,
) -> SplitNarrowResult {
    use crate::draw::{STAGE_DIRTY_CS, STAGE_DIRTY_GFX};
    use windows::Win32::Graphics::Direct3D12::*;

    const A_UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    let empty_gb = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_NONE,
        SyncAfter: D3D12_BARRIER_SYNC_NONE,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    };
    let mut out = SplitNarrowResult {
        barriers: [empty_gb; 4],
        len: 0,
        full_fence: false,
        bucket: 0,
        elide_stat: None,
    };

    let bucket_rank = |b: usize| -> u8 {
        match b {
            0 => 0, // skip_clean
            3 => 1, // war_only
            1 => 2, // cs_before
            2 => 3, // gfx_before
            _ => 4, // all_cross
        }
    };

    let dirty = if track_on { state.stage_dirty_bits() } else { 0 };
    let mut total_clear = 0u8;
    let mut flushed_uav = false;
    let mut any_active = false;

    for (idx, b) in effective.buckets.iter().enumerate() {
        if !b.active {
            continue;
        }
        any_active = true;
        let nb = if track_on {
            let dirty_for_bucket = if idx == thin::BUCKET_UAV_SHADING && elide_on {
                let opaque = (effective.flags & thin::BG_RES_OPAQUE) != 0;
                if !opaque && (effective.tex_len > 0 || effective.buf_len > 0) {
                    if state.uav_disjoint_check(effective.tex_slice(), effective.buf_slice()) {
                        out.elide_stat = Some(0);
                        // Provably disjoint from all dirty UAV writes in this list:
                        // mask out shader UAV write-dirty bits while preserving
                        // `STAGE_READ_*` so WAR (`SRV -> UAV`) stays protected.
                        dirty & !(STAGE_DIRTY_CS | STAGE_DIRTY_GFX)
                    } else {
                        out.elide_stat = Some(1);
                        dirty
                    }
                } else {
                    out.elide_stat = Some(2);
                    dirty
                }
            } else {
                dirty
            };
            narrow_global_barrier(
                dirty_for_bucket,
                b.sync_before,
                b.sync_after,
                b.acc_before,
                b.acc_after,
            )
        } else {
            let (gb, full_fence) = sanitize_global_barrier(
                b.sync_before,
                b.sync_after,
                b.acc_before,
                b.acc_after,
            );
            NarrowedBarrier {
                barrier: Some(gb),
                full_fence,
                clear_mask: 0,
                bucket: 4,
            }
        };

        total_clear |= nb.clear_mask;
        out.full_fence |= nb.full_fence;
        if bucket_rank(nb.bucket) > bucket_rank(out.bucket) {
            out.bucket = nb.bucket;
        }
        if let Some(gb) = nb.barrier {
            let ab = gb.AccessBefore.0 as u32;
            if ab == 0 || (ab & A_UAV) != 0 {
                flushed_uav = true;
            }
            let dup = out.barriers[..out.len].iter().any(|h| {
                h.SyncBefore == gb.SyncBefore
                    && h.SyncAfter == gb.SyncAfter
                    && h.AccessBefore == gb.AccessBefore
                    && h.AccessAfter == gb.AccessAfter
            });
            if !dup && out.len < out.barriers.len() {
                out.barriers[out.len] = gb;
                out.len += 1;
            }
        }
    }

    // Fail-safe: if BG_NEED_GLOBAL_UAV was set without any active bucket, widen safely.
    if !any_active && (effective.flags & thin::BG_NEED_GLOBAL_UAV) != 0 {
        let (gb, full_fence) = sanitize_global_barrier(0, 0, 0, 0);
        out.barriers[0] = gb;
        out.len = 1;
        out.full_fence = full_fence;
        out.bucket = 4;
        flushed_uav = true;
        total_clear |= STAGE_DIRTY_CS | STAGE_DIRTY_GFX;
    }

    if total_clear != 0 {
        state.clear_stage_dirty(total_clear);
    }
    if flushed_uav {
        let remaining_uav_dirty = state.stage_dirty_bits() & (STAGE_DIRTY_CS | STAGE_DIRTY_GFX);
        if remaining_uav_dirty == 0 {
            // Every dirty shader UAV write in this list (and prior cross-list
            // work on a fresh list) has been globally flushed.
            state.uav_clear_all();
        } else if (effective.flags & thin::BG_RES_OPAQUE) == 0 {
            state.uav_clear_matched(effective.tex_slice(), effective.buf_slice());
        }
    }
    if out.full_fence {
        state.fence();
    } else {
        state.synced();
    }
    out
}

#[cfg(windows)]
pub(super) fn barrier_groups_parsed(this: This, count: u32, summary: thin::BarrierSummary) {
    // Diagnostics: counted, and left out under `VICTORY_BARRIER_TEST=groups`.
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    if count == 0 {
        return;
    }
    let Some(list) = host_list(this) else { return };
    let effective = if barrier_parse_on() {
        summary
    } else {
        thin::BarrierSummary::conservative()
    };
    if (effective.flags & thin::BG_NEED_GLOBAL_UAV) != 0 {
        use windows::Win32::Graphics::Direct3D12::*;
        BARRIER_PARSE_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if crate::host::enhanced_barriers() && list.list.raw7().is_some() {
            let track = barrier_track_on();
            let elide = uav_elide_on();
            let mut res = SplitNarrowResult {
                barriers: [D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_NONE,
                    SyncAfter: D3D12_BARRIER_SYNC_NONE,
                    AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                    AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                }; 4],
                len: 0,
                full_fence: false,
                bucket: 0,
                elide_stat: None,
            };
            with_state(this, |_, state| {
                res = narrow_split_barrier_summary(state, &effective, track, elide);
            });
            BARRIER_ENH_STATS[res.bucket].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some(stat_idx) = res.elide_stat {
                BARRIER_UAV_ELIDE_STATS[stat_idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if res.len > 0 {
                // Queue into `Rec` so split `+0x490` global barriers coalesce
                // with adjacent Enhanced Texture Barriers in ONE `l7.Barrier` call.
                // SAFETY: open list7 and strictly RX 6800-legal global barriers.
                unsafe { list.list.enhanced_global_barriers(&res.barriers[..res.len]) };
            }
            return;
        }
        BARRIER_ENH_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        with_state(this, |_, state| {
            state.clear_stage_dirty(
                crate::draw::STAGE_DIRTY_CS
                    | crate::draw::STAGE_DIRTY_GFX
                    | crate::draw::STAGE_READ_CS
                    | crate::draw::STAGE_READ_GFX,
            );
            state.uav_clear_all();
            state.fence();
        });
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.barriers(&[barrier]) };
    } else if (effective.flags & thin::BG_NEED_SYNCED) != 0 {
        BARRIER_PARSE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        with_state(this, |_, state| state.synced());
    } else {
        BARRIER_PARSE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only UAV / global / indirect-sync ordering needs barriers here.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    #[cfg(windows)]
    {
        let summary = thin::classify_barrier_groups_with(count, groups, uav_elide_on());
        barrier_groups_parsed(this, count, summary);
    }
    #[cfg(not(windows))]
    let _ = (this, count, groups);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        current.close();
        if let Some(done) = list.host.replace(fresh) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done });
        }
        if let Some(host) = list.host.as_ref() {
            list.with_state_mut(|s| s.replay(host));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn trim_count_keeps_the_floor_and_the_step() {
        assert_eq!(trim_count(0, TRIM_FLOOR, TRIM_PER_TICK), 0);
        assert_eq!(trim_count(TRIM_FLOOR, TRIM_FLOOR, TRIM_PER_TICK), 0);
        assert_eq!(trim_count(TRIM_FLOOR + 5, TRIM_FLOOR, TRIM_PER_TICK), 5);
        assert_eq!(trim_count(4096, TRIM_FLOOR, TRIM_PER_TICK), TRIM_PER_TICK);
    }

    /// The low-water mark as `fresh_list` and `recycle` keep it, on plain
    /// numbers: the bytes of each idle list, their total, and the fewest
    /// there were since the last trim.
    #[test]
    fn a_trim_lets_go_what_none_took() {
        let mut lists: Vec<u64> = (0..100).collect();
        let mut bytes: u64 = lists.iter().sum();
        let mut low = lists.len();
        // A push never raises it.
        lists.push(7);
        bytes += 7;
        assert_eq!(low, 100);
        // A window with no pops: all but the floor were idle, a step at most.
        let n = trim_count(low, TRIM_FLOOR, TRIM_PER_TICK);
        assert_eq!(n, (100 - TRIM_FLOOR).min(TRIM_PER_TICK));
        let gone: Vec<u64> = lists.drain(..n).collect();
        bytes -= gone.iter().sum::<u64>();
        low = lists.len();
        // The longest idle went, and the total is what is left.
        assert_eq!(gone[0], 0);
        assert_eq!(bytes, lists.iter().sum::<u64>());
        // A pop lowers it.
        lists.pop();
        low = low.min(lists.len());
        assert_eq!(low, lists.len());
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_copy_between_bc_families_closes() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();
        let make = |format: DXGI_FORMAT| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut texture: Option<ID3D12Resource> = None;
            // SAFETY: plain descriptions; the result is ours.
            unsafe {
                host.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut texture,
                )
            }
            .expect("a texture");
            texture.expect("a texture")
        };
        let (src, dst) = (make(DXGI_FORMAT_BC3_UNORM), make(DXGI_FORMAT_BC7_UNORM));
        let list = host.new_list().expect("a list");
        // SAFETY: an open list; both textures are ours and in the common state.
        unsafe {
            list.list.ResourceBarrier(&[
                crate::host::transition(&src, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
        }
        let location = |texture: &ID3D12Resource| {
            // SAFETY: plain data; a subresource index (0) in place of the footprint.
            let mut footprint: crate::resource::PlacedFootprint = unsafe { std::mem::zeroed() };
            footprint.offset = 0;
            CopyLocation { resource: texture.as_raw().cast_const().cast(), kind: 0, footprint }
        };
        let (from, to) = (location(&src), location(&dst));
        assert!(bc_across(&list, &dst, &from, &dst, None).is_none(), "one family: no buffer");
        let (buffer, region) =
            bc_across(&list, &src, &from, &dst, None).expect("BC3 into BC7 goes through a buffer");
        assert_eq!(region, [64, 64, 1, 64, 64, 256]);
        bc_from_buffer(&list, &buffer, &region, &dst, &to, 0, 0, 0);
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None, "the debug layer says nothing of it");
    }

    #[cfg(windows)]
    #[test]
    fn enhanced_global_barrier_sanitization_and_gpu_exec() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;

        // Pure CS -> CS UAV barrier: preserves CS-only scope and marks full_fence=true.
        let (gb_cs, f_cs) = sanitize_global_barrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
        );
        assert_eq!(gb_cs.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(gb_cs.SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(gb_cs.AccessBefore, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert_eq!(gb_cs.AccessAfter, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert!(f_cs);

        // WAR (SRV -> UAV) does NOT set full_fence (did not flush prior UAV writes).
        let (gb_war, f_war) = sanitize_global_barrier(
            D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
        );
        assert_eq!(gb_war.SyncBefore, D3D12_BARRIER_SYNC_PIXEL_SHADING);
        assert_eq!(gb_war.SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert!(!f_war);

        // Unknown/Xbox high sync bits safely widen to ALL + COMMON.
        let (gb_unk, f_unk) = sanitize_global_barrier(0x4000_0000, 0x2000_0000, 0, 0);
        assert_eq!(gb_unk.SyncBefore, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(gb_unk.SyncAfter, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(gb_unk.AccessBefore, D3D12_BARRIER_ACCESS_COMMON);
        assert!(f_unk);

        // Mismatched sync/access (RENDER_TARGET access under COMPUTE sync) widens safely to ALL+COMMON.
        let (gb_mis, _) = sanitize_global_barrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
        );
        assert_eq!(gb_mis.SyncBefore, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(gb_mis.AccessBefore, D3D12_BARRIER_ACCESS_COMMON);

        // Shading COMMON -> specific SRV expands to explicit shading accesses (never ALL).
        let (gb_cs_com, f_cs_com) = sanitize_global_barrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32,
            0,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
        );
        assert_eq!(gb_cs_com.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(gb_cs_com.SyncAfter, D3D12_BARRIER_SYNC_PIXEL_SHADING);
        assert!(!f_cs_com);

        // Wave 23.1: per-list dirty-stage narrowing tests (exact GTA VI st=5/st=1 ALL_SHADING inputs).
        let s_all_sh = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
        let a_uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        let a_srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
        // 1) Only compute wrote since last barrier -> narrows SyncBefore to COMPUTE_SHADING only.
        let nb_cs = narrow_global_barrier(crate::draw::STAGE_INITED | crate::draw::STAGE_DIRTY_CS | crate::draw::STAGE_READ_CS, s_all_sh, s_all_sh, a_uav, a_uav);
        assert_eq!(nb_cs.bucket, 1);
        assert!(nb_cs.full_fence);
        assert_eq!(nb_cs.barrier.unwrap().SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        // 2) Only graphics UAV wrote -> narrows SyncBefore to VS|PS (ZERO CS_PARTIAL_FLUSH!).
        let nb_gfx = narrow_global_barrier(crate::draw::STAGE_INITED | crate::draw::STAGE_DIRTY_GFX | crate::draw::STAGE_READ_GFX, s_all_sh, s_all_sh, a_uav, a_srv);
        assert_eq!(nb_gfx.bucket, 2);
        assert!(!nb_gfx.full_fence);
        assert_eq!(nb_gfx.barrier.unwrap().SyncBefore, D3D12_BARRIER_SYNC_VERTEX_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING);
        // 3) Read-only graphics draws -> UAV barrier becomes pure WAR (SRV->UAV, zero L2 flush!).
        let nb_war = narrow_global_barrier(crate::draw::STAGE_INITED | crate::draw::STAGE_READ_GFX, s_all_sh, s_all_sh, a_srv, a_uav);
        assert_eq!(nb_war.bucket, 3);
        assert_eq!(nb_war.barrier.unwrap().AccessBefore, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        assert_eq!(nb_war.barrier.unwrap().AccessAfter, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        // 4) Back-to-back barrier with zero dirty/read work -> completely skipped!
        let nb_skip = narrow_global_barrier(crate::draw::STAGE_INITED, s_all_sh, s_all_sh, a_uav, a_srv);
        assert_eq!(nb_skip.bucket, 0);
        assert!(nb_skip.barrier.is_none());

        // Live GPU execution smoke test on RX 6800 (verifies driver accepts and executes all Enhanced Barriers).
        let Some(host) = crate::host::host() else { return };
        if !crate::host::enhanced_barriers() { return; }
        let buf = host.uav_buffer(4096).expect("uav buffer");
        let check_case = |label: &str, f: &dyn Fn(&crate::host::HostList)| {
            let list = host.new_list().expect("a list");
            f(&list);
            let hr = unsafe { list.list.raw().Close() };
            assert!(hr.is_ok(), "case {label} failed Close: {hr:?}");
            host.execute(&[&list]);
        };
        check_case("uav_to_compute", &|list| unsafe { crate::host::uav_to_compute_barriers(&list.list, &[&buf]) });
        check_case("uav_to_copy", &|list| unsafe { crate::host::uav_to_copy_barriers(&list.list, &[&buf]) });
        for (label, gb) in [
            ("gb_cs", gb_cs),
            ("gb_war", gb_war),
            ("gb_unk", gb_unk),
            ("gb_mis", gb_mis),
            ("gb_cs_com", gb_cs_com),
            ("nb_cs", nb_cs.barrier.unwrap()),
            ("nb_gfx", nb_gfx.barrier.unwrap()),
            ("nb_war", nb_war.barrier.unwrap()),
        ] {
            check_case(label, &|list| unsafe {
                if let Ok(l7) = list.list.raw().cast::<ID3D12GraphicsCommandList7>() {
                    l7.Barrier(&[D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_GLOBAL,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb },
                    }]);
                }
            });
        }
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok(), "enhanced barriers must not remove device");
    }

    #[cfg(windows)]
    #[test]
    fn enhanced_global_barrier_exhaustive_gta6_matrix() {
        use std::collections::HashMap;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;

        let Some(host) = crate::host::host() else { return };
        if !crate::host::enhanced_barriers() { return; }

        // Exact GTA VI Scarlett barrier states (from game_scarlett_master.exe 0x144e3a780/820)
        // plus RT sync bits that may appear in Barrier() calls.
        let base_states: &[(u32, u32)] = &[
            (0x1000, 0x80),        // st=1: ALL_SHADING, SRV
            (0x80, 0x80),          // st=2a: CS, SRV
            (0x88, 0x80),          // st=2b: CS|VS, SRV
            (0x1, 0x0),            // st=3: ALL, COMMON
            (0x1000, 0x10),        // st=5: ALL_SHADING, UAV
            (0x800, 0x200),        // st=6: IND, IND
            (0x1000, 0x2),         // st=7: ALL_SHADING, CBV
            (0x4, 0x4),            // st=8: IDX, IB
            (0x8, 0x1),            // st=9: VS, VB
            (0x1004, 0x84),        // st=10: ALL_SHADING|IDX, SRV|IB
            (0x1000, 0x81),        // st=11: ALL_SHADING, SRV|VB
            (0x40, 0x8),           // st=14: RT, RT
            (0x20, 0x20),          // st=15: DS, DSW
            (0x20, 0x40),          // st=16: DS, DSR
            (0x1020, 0xc0),        // st=19: ALL_SHADING|DS, SRV|DSR
            (0x0, 0x8000_0000),    // st=22: NONE, NO_ACCESS
            (0x10, 0x1_0000),      // st=23: PS, VRS
            (0x200, 0x800),        // st=24: COPY, COPY_SRC
            (0x200, 0x400),        // st=25: COPY, COPY_DST
            (0x400, 0x2000),       // st=32: RESOLVE, RES_SRC
            (0x400, 0x1000),       // st=33: RESOLVE, RES_DST
            (0x10_0000, 0x10),     // RAYTRACING, UAV
            (0x80_0000, 0x10),     // BUILD_RTAS, UAV
        ];
        // Include single states + merged states (OR with UAV / COMMON / COPY_DST / SRV as in classify_barrier_groups).
        let mut states: Vec<(u32, u32)> = base_states.to_vec();
        let merge_with: &[(u32, u32)] = &[
            (0x1000, 0x10),
            (0x1, 0x0),
            (0x200, 0x400),
            (0x1000, 0x80),
        ];
        for &(s1, a1) in base_states {
            for &(s2, a2) in merge_with {
                let s = s1 | s2;
                let a = if a1 == 0 || a2 == 0 { 0 } else { a1 | a2 };
                if !states.contains(&(s, a)) {
                    states.push((s, a));
                }
            }
        }

        let mut unique: HashMap<(u32, u32, u32, u32), (u8, u32, u32, u32, u32)> = HashMap::new();
        for &(sb, ab) in &states {
            for &(sa, aa) in &states {
                let (gb_raw, _) = sanitize_global_barrier(sb, sa, ab, aa);
                unique.entry((
                    gb_raw.SyncBefore.0 as u32,
                    gb_raw.SyncAfter.0 as u32,
                    gb_raw.AccessBefore.0 as u32,
                    gb_raw.AccessAfter.0 as u32,
                )).or_insert((0, sb, sa, ab, aa));
                for dirty_lo in 0u8..32u8 {
                    let dirty = crate::draw::STAGE_INITED | dirty_lo;
                    let nb = narrow_global_barrier(dirty, sb, sa, ab, aa);
                    if let Some(gb) = nb.barrier {
                        let key = (
                            gb.SyncBefore.0 as u32,
                            gb.SyncAfter.0 as u32,
                            gb.AccessBefore.0 as u32,
                            gb.AccessAfter.0 as u32,
                        );
                        unique.entry(key).or_insert((dirty, sb, sa, ab, aa));
                    }
                }
            }
        }
        eprintln!("testing {} unique D3D12_GLOBAL_BARRIER outputs on RX 6800", unique.len());
        let mut failures = Vec::new();
        for (&(sb, sa, ab, aa), &(dirty, rsb, rsa, rab, raa)) in &unique {
            // Live-proven RX 6800 static legality invariants (zero exceptions!):
            if (sb & 0x1) != 0 {
                assert_eq!(sb, 0x1, "S_ALL must never be OR'd with other SyncBefore bits: {sb:#x}");
            }
            if (sa & 0x1) != 0 {
                assert_eq!(sa, 0x1, "S_ALL must never be OR'd with other SyncAfter bits: {sa:#x}");
            }
            assert_eq!(
                ab & 0x20,
                0,
                "D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE (0x20) must never appear in global AccessBefore: {ab:#x}"
            );
            let list = host.new_list().expect("a list");
            let gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
                SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
                AccessBefore: D3D12_BARRIER_ACCESS(ab as i32),
                AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
            };
            unsafe {
                let l7 = list.list.raw().cast::<ID3D12GraphicsCommandList7>().expect("l7");
                l7.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb },
                }]);
                let hr = list.list.raw().Close();
                if let Err(e) = hr {
                    failures.push((sb, sa, ab, aa, dirty, rsb, rsa, rab, raa, e));
                }
            }
        }
        for (i, (sb, sa, ab, aa, dirty, rsb, rsa, rab, raa, e)) in failures.iter().take(40).enumerate() {
            eprintln!(
                "FAIL[{i}]: out=(sb={sb:#x}, sa={sa:#x}, ab={ab:#x}, aa={aa:#x}) from (dirty={dirty:#x}, rsb={rsb:#x}, rsa={rsa:#x}, rab={rab:#x}, raa={raa:#x}) err={e:?}"
            );
        }
        assert!(
            failures.is_empty(),
            "{} / {} global barriers failed Close() on RX 6800",
            failures.len(),
            unique.len()
        );
        // Also execute all unique barriers on the live RX 6800 in one command list to verify zero TDR / DEVICE_REMOVED.
        let batch_list = host.new_list().expect("batch list");
        let all_gbs: Vec<D3D12_GLOBAL_BARRIER> = unique
            .keys()
            .map(|&(sb, sa, ab, aa)| D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
                SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
                AccessBefore: D3D12_BARRIER_ACCESS(ab as i32),
                AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
            })
            .collect();
        unsafe {
            let l7 = batch_list.list.raw().cast::<ID3D12GraphicsCommandList7>().expect("l7");
            for chunk in all_gbs.chunks(64) {
                l7.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: chunk.len() as u32,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: chunk.as_ptr() },
                }]);
            }
            assert!(batch_list.list.raw().Close().is_ok(), "batch Close() failed");
        }
        host.execute(&[&batch_list]);
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok(), "batch execute must not remove device");
    }

    #[cfg(windows)]
    #[test]
    fn enhanced_texture_barrier_exhaustive_rx6800_matrix() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        // 1) Static RX 6800 legality checks for `legacy_state_to_enhanced`.
        let all_tex_states: &[u32] = &[
            0x0,              // COMMON
            0x4,              // RENDER_TARGET
            0x8,              // UNORDERED_ACCESS
            0x10,             // DEPTH_WRITE
            0x20,             // DEPTH_READ
            0x40,             // NON_PIXEL_SRV
            0x80,             // PIXEL_SRV
            0x40 | 0x80,      // ALL_SRV
            0x20 | 0x40 | 0x80, // DEPTH_READ | ALL_SRV -> GENERIC_READ
            0x40 | 0x80 | 0x800, // ALL_SRV | COPY_SOURCE -> GENERIC_READ
            0x400,            // COPY_DEST
            0x800,            // COPY_SOURCE
            0x1000,           // RESOLVE_DEST
            0x2000,           // RESOLVE_SOURCE
        ];
        for &st in all_tex_states {
            let (sync, acc, _layout) = crate::host::rec::legacy_state_to_enhanced(st);
            let s = sync.0 as u32;
            let a = acc.0 as u32;
            if (s & 0x1) != 0 {
                assert_eq!(s, 0x1, "S_ALL must never be OR'd for state {st:#x}: sync={s:#x}");
            } else {
                assert_ne!(s, 0, "non-ALL texture state {st:#x} must have non-zero sync");
                assert_ne!(a, 0, "non-ALL texture state {st:#x} must have compatible access bits");
            }
        }
        // DEPTH_READ | SHADER_RESOURCE must map to LAYOUT_DIRECT_QUEUE_GENERIC_READ with DS|ALL_SHADING.
        let (ds_srv_s, ds_srv_a, ds_srv_l) =
            crate::host::rec::legacy_state_to_enhanced(0x20 | 0x40 | 0x80);
        assert_eq!(ds_srv_l, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ);
        assert_eq!(ds_srv_s, D3D12_BARRIER_SYNC_DEPTH_STENCIL | D3D12_BARRIER_SYNC_ALL_SHADING);
        assert_eq!(
            ds_srv_a,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
        );

        // 2) Live RX 6800 GPU execution across colour RT+UAV, depth-stencil, and BC7 textures,
        //    plus coalesced multi-group `Rec::enhanced_barriers` (GLOBAL + TEXTURE + BUFFER)
        //    and zero legacy/Enhanced mixing on the same CL.
        let Some(host) = crate::host::host() else { return };
        if !crate::host::enhanced_barriers() { return; }

        let make_tex = |format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut texture: Option<ID3D12Resource> = None;
            unsafe {
                host.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut texture,
                )
            }
            .expect("test texture");
            texture.expect("test texture")
        };

        let color_tex = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let depth_tex = make_tex(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        );
        let bc_tex = make_tex(DXGI_FORMAT_BC7_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let buf = host.uav_buffer(4096).expect("uav buffer");

        // Same-layout pure read-only transition (PS_SRV -> ALL_SRV) must elide cleanly.
        assert!(
            crate::host::rec::enhanced_texture_barrier(
                &color_tex,
                0x80,
                0x40 | 0x80,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            )
            .is_none(),
            "same-layout pure SRV read transition must return None"
        );

        let color_states: &[u32] = &[0x0, 0x4, 0x8, 0x40, 0x80, 0xc0, 0x400, 0x800, 0x1000, 0x2000, 0x8c0];
        let depth_states: &[u32] = &[0x0, 0x10, 0x20, 0x40, 0x80, 0xc0, 0x20 | 0xc0, 0x400, 0x800];
        let bc_states: &[u32] = &[0x0, 0x40, 0x80, 0xc0, 0x400, 0x800, 0x8c0];

        let mut failures: Vec<String> = Vec::new();
        let mut check_pair = |kind: &str, tex: &ID3D12Resource, a: u32, b: u32| {
            let l = host.new_list().expect("pair list");
            unsafe {
                if a != 0 {
                    if let Some(tb0) = crate::host::rec::enhanced_texture_barrier(
                        tex,
                        0,
                        a,
                        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    ) {
                        l.list.enhanced_texture_barriers(&[tb0]);
                        l.list.flush_barriers();
                    }
                }
                if let Some(tb1) = crate::host::rec::enhanced_texture_barrier(
                    tex,
                    a,
                    b,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ) {
                    l.list.enhanced_texture_barriers(&[tb1]);
                    l.list.flush_barriers();
                }
                if b != 0 {
                    if let Some(tb2) = crate::host::rec::enhanced_texture_barrier(
                        tex,
                        b,
                        0,
                        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    ) {
                        l.list.enhanced_texture_barriers(&[tb2]);
                        l.list.flush_barriers();
                    }
                }
                if let Err(e) = l.list.raw().Close() {
                    let (sb, ab, lb) = crate::host::rec::legacy_state_to_enhanced(a);
                    let (sa, aa, la) = crate::host::rec::legacy_state_to_enhanced(b);
                    failures.push(format!(
                        "{kind} {a:#x}->{b:#x} (sb={:#x} ab={:#x} lb={} -> sa={:#x} aa={:#x} la={}) err={e:?}",
                        sb.0, ab.0, lb.0, sa.0, aa.0, la.0
                    ));
                }
            }
        };
        for &(kind, tex, states) in &[
            ("color", &color_tex, color_states),
            ("depth", &depth_tex, depth_states),
            ("bc7", &bc_tex, bc_states),
        ] {
            for &a in states {
                for &b in states {
                    check_pair(kind, tex, a, b);
                }
            }
        }
        for f in failures.iter().take(40) {
            eprintln!("TEX_FAIL: {f}");
        }
        assert!(failures.is_empty(), "{} texture transition pairs failed Close() on RX 6800", failures.len());

        let list = host.new_list().expect("a list");
        let run_chain = |tex: &ID3D12Resource, states: &[u32]| {
            let mut cur = 0u32;
            for &a in states {
                for &b in states {
                    if cur != a {
                        if let Some(tb) = crate::host::rec::enhanced_texture_barrier(
                            tex,
                            cur,
                            a,
                            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        ) {
                            unsafe { list.list.enhanced_texture_barriers(&[tb]) };
                        }
                        cur = a;
                    }
                    if cur != b {
                        if let Some(tb) = crate::host::rec::enhanced_texture_barrier(
                            tex,
                            cur,
                            b,
                            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        ) {
                            unsafe { list.list.enhanced_texture_barriers(&[tb]) };
                        }
                        cur = b;
                    }
                }
            }
            if cur != 0 {
                if let Some(tb) = crate::host::rec::enhanced_texture_barrier(
                    tex,
                    cur,
                    0,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ) {
                    unsafe { list.list.enhanced_texture_barriers(&[tb]) };
                }
            }
        };

        run_chain(&color_tex, color_states);
        run_chain(&depth_tex, depth_states);
        run_chain(&bc_tex, bc_states);

        // Coalesced multi-group batch (GLOBAL + TEXTURE + BUFFER in one `l7.Barrier`).
        let gb = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        };
        let tb_c = crate::host::rec::enhanced_texture_barrier(
            &color_tex,
            0x0,
            0x4,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        )
        .expect("common -> rt");
        let tb_d = crate::host::rec::enhanced_texture_barrier(
            &depth_tex,
            0x0,
            0x10,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        )
        .expect("common -> dsw");
        let bb = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            pResource: unsafe { std::mem::transmute_copy(&buf) },
            Offset: 0,
            Size: u64::MAX,
        };
        unsafe {
            list.list.enhanced_barriers(&[gb], &[tb_c, tb_d], &[bb]);
            // Second transition on same `color_tex` before flush must auto-flush first (zero collision).
            let tb_c2 = crate::host::rec::enhanced_texture_barrier(
                &color_tex,
                0x4,
                0x0,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            )
            .expect("rt -> common");
            let tb_d2 = crate::host::rec::enhanced_texture_barrier(
                &depth_tex,
                0x10,
                0x0,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            )
            .expect("dsw -> common");
            list.list.enhanced_texture_barriers(&[tb_c2, tb_d2]);
            list.list.flush_barriers();
            assert!(list.list.raw().Close().is_ok(), "enhanced texture barrier matrix Close() failed");
        }
        host.execute(&[&list]);
        assert!(
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "enhanced texture barrier matrix must not remove device"
        );
    }

    #[cfg(windows)]
    #[test]
    fn split_group_490_prevents_dsw_rt_copy_poisoning_and_elides_disjoint_uav() {
        use windows::Win32::Graphics::Direct3D12::*;

        let buf_a = crate::resource::test_buffer(4096);
        let buf_b = crate::resource::test_buffer(4096);
        let (base_a, _) = crate::resource::buffer_bytes(buf_a).expect("buf_a bytes");
        let (base_b, _) = crate::resource::buffer_bytes(buf_b).expect("buf_b bytes");

        // Build raw D3D12_BARRIER_GROUP array mixing RT->UAV tex + CS UAV->SRV buf + COPY_DEST->SRV buf.
        // Note: `pResource` holds title `This` pointer (never host `ID3D12Resource*`).
        #[repr(C)]
        struct RawGroup {
            ty: u32,
            num: u32,
            ptr: *const u8,
        }
        let mut tex_rt = [0u8; size_of::<D3D12_TEXTURE_BARRIER>()];
        unsafe {
            (tex_rt.as_mut_ptr() as *mut u32).write_unaligned(D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32);
            (tex_rt.as_mut_ptr().add(4) as *mut u32).write_unaligned(D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32);
            (tex_rt.as_mut_ptr().add(8) as *mut u32).write_unaligned(D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32);
            (tex_rt.as_mut_ptr().add(12) as *mut u32).write_unaligned(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32);
        }
        let make_raw_buf = |res: This, sb: u32, sa: u32, ab: u32, aa: u32, off: u64, sz: u64| {
            let mut b = [0u8; size_of::<D3D12_BUFFER_BARRIER>()];
            unsafe {
                (b.as_mut_ptr() as *mut u32).write_unaligned(sb);
                (b.as_mut_ptr().add(4) as *mut u32).write_unaligned(sa);
                (b.as_mut_ptr().add(8) as *mut u32).write_unaligned(ab);
                (b.as_mut_ptr().add(12) as *mut u32).write_unaligned(aa);
                (b.as_mut_ptr().add(16) as *mut This).write_unaligned(res);
                (b.as_mut_ptr().add(24) as *mut u64).write_unaligned(off);
                (b.as_mut_ptr().add(32) as *mut u64).write_unaligned(sz);
            }
            b
        };
        let buf_uav = make_raw_buf(
            buf_a,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            256,
            512,
        );
        let buf_copy = make_raw_buf(
            buf_b,
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            0,
            u64::MAX,
        );
        let raw_bufs = [buf_uav, buf_copy];
        let groups = [
            RawGroup { ty: 1, num: 1, ptr: tex_rt.as_ptr() },
            RawGroup { ty: 2, num: 2, ptr: raw_bufs.as_ptr().cast() },
        ];
        let summary = thin::classify_barrier_groups(2, groups.as_ptr().cast());
        // 1) Split-group isolation: RT, UAV, and COPY_DEST land in 3 distinct buckets!
        assert!(summary.buckets[thin::BUCKET_RENDER_TARGET].active);
        assert!(summary.buckets[thin::BUCKET_UAV_SHADING].active);
        assert!(summary.buckets[thin::BUCKET_COPY_DEST].active);
        assert!(!summary.buckets[thin::BUCKET_OTHER].active);
        // 2) Capture-time VA interval resolution (NEVER raw title `This` pointer!).
        assert_eq!(summary.flags & thin::BG_RES_OPAQUE, 0);
        assert_eq!(summary.buf_slice(), &[(base_a as u64 + 256, base_a as u64 + 768)]);
        assert_ne!(summary.buf_slice()[0].0, buf_a as u64);

        // 3) Narrowing split summary emits ZERO `S_ALL` barriers (RT/COPY_DEST do not poison UAV!).
        let mut st = crate::draw::State::default();
        st.uav_clear_all();
        st.clear_stage_dirty(
            crate::draw::STAGE_DIRTY_GFX
                | crate::draw::STAGE_READ_GFX
                | crate::draw::STAGE_DIRTY_CS
                | crate::draw::STAGE_READ_CS
                | crate::draw::STAGE_DIRTY_COPY,
        );
        st.mark_compute_write();
        st.mark_copy();
        st.record_uav_buf(base_a as u64 + 256, base_a as u64 + 768);
        let split_res = narrow_split_barrier_summary(&mut st, &summary, true, true);
        assert_eq!(split_res.len, 3, "RT, CS UAV, and COPY_DEST emit 3 scoped barriers");
        for gb in &split_res.barriers[..split_res.len] {
            assert_eq!(gb.SyncBefore.0 & D3D12_BARRIER_SYNC_ALL.0, 0, "split barrier must not widen to S_ALL");
            assert_eq!(gb.SyncAfter.0 & D3D12_BARRIER_SYNC_ALL.0, 0, "split barrier must not widen to S_ALL");
        }

        // 4) Intra-list disjoint UAV elision + fail-closed fresh-list & `stores_by_address` (`uav_mark_opaque`).
        let buf_b_uav = make_raw_buf(
            buf_b,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            0,
            1024,
        );
        let g_b = [RawGroup { ty: 2, num: 1, ptr: buf_b_uav.as_ptr() }];
        let sum_b = thin::classify_barrier_groups(1, g_b.as_ptr().cast());
        assert_eq!(sum_b.flags & thin::BG_RES_OPAQUE, 0);
        assert_eq!(sum_b.buf_slice(), &[(base_b as u64, base_b as u64 + 1024)]);

        // 4a) Fresh list MUST fail closed (never elide prior cross-list work!).
        let mut fresh_st = crate::draw::State::default();
        let fresh_res = narrow_split_barrier_summary(&mut fresh_st, &sum_b, true, true);
        assert_eq!(fresh_res.len, 1, "fresh list must fail closed and emit barrier");

        // 4b) After full flush cleared `dirty_uav_tracked = true`, write to `buf_a`, then barrier on disjoint `buf_b`: ELIDES!
        fresh_st.mark_compute_write();
        fresh_st.record_uav_buf(base_a as u64, base_a as u64 + 1024);
        let disjoint_res = narrow_split_barrier_summary(&mut fresh_st, &sum_b, true, true);
        assert_eq!(disjoint_res.len, 0, "disjoint UAV->SRV barrier must elide");
        assert_eq!(disjoint_res.elide_stat, Some(0));
        // `buf_a` must STILL be dirty after eliding `buf_b`!
        let g_a = [RawGroup { ty: 2, num: 1, ptr: buf_uav.as_ptr() }];
        let sum_a = thin::classify_barrier_groups(1, g_a.as_ptr().cast());
        let hit_res = narrow_split_barrier_summary(&mut fresh_st, &sum_a, true, true);
        assert_eq!(hit_res.len, 1, "overlapping UAV->SRV barrier on buf_a must emit");
        assert_eq!(hit_res.barriers[0].SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);

        // 4c) Fail-closed on `stores_by_address || picks != 0` (`uav_mark_opaque`).
        fresh_st.mark_compute_write();
        fresh_st.record_uav_buf(base_a as u64, base_a as u64 + 1024);
        fresh_st.uav_mark_opaque();
        let opaque_res = narrow_split_barrier_summary(&mut fresh_st, &sum_b, true, true);
        assert_eq!(opaque_res.len, 1, "uav_mark_opaque must fail closed and emit barrier");

        // 4d) WAR safety: disjoint `UAV -> UAV` while `STAGE_READ_CS` is dirty downgrades to zero-L2-flush WAR (`SRV -> UAV`).
        let buf_b_waw = make_raw_buf(
            buf_b,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            0,
            1024,
        );
        let g_b_waw = [RawGroup { ty: 2, num: 1, ptr: buf_b_waw.as_ptr() }];
        let sum_b_waw = thin::classify_barrier_groups(1, g_b_waw.as_ptr().cast());
        fresh_st.mark_compute_write();
        fresh_st.record_uav_buf(base_a as u64, base_a as u64 + 1024);
        let war_res = narrow_split_barrier_summary(&mut fresh_st, &sum_b_waw, true, true);
        assert_eq!(war_res.len, 1, "disjoint UAV->UAV with pending CS reads must keep WAR barrier");
        assert_eq!(war_res.bucket, 3);
        assert_eq!(war_res.barriers[0].AccessBefore, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        assert_eq!(war_res.barriers[0].AccessAfter, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        // 4e) Global barrier (`ty == 0`) sets `BG_RES_OPAQUE` (fail-closed).
        let raw_gb = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        };
        let g_glob = [RawGroup { ty: 0, num: 1, ptr: (&raw const raw_gb).cast() }];
        let sum_glob = thin::classify_barrier_groups(1, g_glob.as_ptr().cast());
        assert_ne!(sum_glob.flags & thin::BG_RES_OPAQUE, 0, "ty==0 global barrier must be opaque");

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(buf_a), 0);
        assert_eq!(release(buf_b), 0);
    }
}
