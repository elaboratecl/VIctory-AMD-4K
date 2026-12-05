//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        if let Some(bits) = self.0.get(slot as usize / 64)
            && bits.load(Acquire) & bit == 0
        {
            bits.fetch_or(bit, AcqRel);
        }
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>) {
        while bits != 0 {
            out.push(n as u32 * 64 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }

    /// The set slots selected by the same mask in each 64-slot word, in order.
    fn all(&self, mask: u64) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire) & mask, &mut out);
        }
        out
    }

    /// One part of a round-robin scan. The pattern repeats at every word boundary.
    #[cfg_attr(not(test), allow(dead_code))]
    fn part<const PARTS: u32>(&self, part: u32) -> Vec<u32> {
        let mut out = Vec::new();
        self.for_each_part::<PARTS>(part, |slot| out.push(slot));
        out
    }

    /// Calls `f(slot)` for every set bit in one part of a round-robin scan without allocating.
    #[cfg_attr(not(test), allow(dead_code))]
    fn for_each_part<const PARTS: u32>(&self, part: u32, mut f: impl FnMut(u32)) {
        const { assert!(PARTS > 0 && u64::BITS % PARTS == 0) };
        if part >= PARTS {
            return;
        }
        let mask = (part..u64::BITS)
            .step_by(PARTS as usize)
            .fold(0, |mask, bit| mask | (1 << bit));
        for (n, word) in self.0.iter().enumerate() {
            let mut bits = word.load(std::sync::atomic::Ordering::Acquire) & mask;
            let base = n as u32 * 64;
            while bits != 0 {
                f(base + bits.trailing_zeros());
                bits &= bits - 1;
            }
        }
    }

    /// Calls `f(slot)` for every set bit in one part of a round-robin scan
    /// whose corresponding bit in `skip_bits` is clear, without allocating.
    fn for_each_part_not_in<const N: usize>(
        &self,
        part: usize,
        skip_bits: &[u64],
        mut f: impl FnMut(u32),
    ) {
        const { assert!(N > 0 && (u64::BITS as usize) % N == 0) };
        if part >= N {
            return;
        }
        let mask = (part..u64::BITS as usize)
            .step_by(N)
            .fold(0u64, |mask, bit| mask | (1u64 << bit));
        for (n, word) in self.0.iter().enumerate() {
            let skip = skip_bits.get(n).copied().unwrap_or(0);
            let mut bits = word.load(std::sync::atomic::Ordering::Acquire) & mask & !skip;
            let base = n as u32 * 64;
            while bits != 0 {
                f(base + bits.trailing_zeros());
                bits &= bits - 1;
            }
        }
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out);
            }
        }
        out
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few thousandth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    locks: Box<[Mutex<()>]>,
}

impl Made {
    const LOCKS: usize = 1 << 14;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made { keys, locks: (0..Self::LOCKS).map(|_| Mutex::new(())).collect() }
    }

    /// The lock slot `index` is made under. Neighbours have different ones,
    /// and so have the slots that threads which go through parts of a heap in
    /// step are at (with one of 512 by the slot's lowest bits, they stood 2 to
    /// 4 ms a frame of each in each other's way, run b5-small).
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        let lock = index.wrapping_mul(0x9E37_79B1) as usize >> (32 - 14);
        self.locks[lock].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn try_lock(&self, index: u32) -> Option<std::sync::MutexGuard<'_, ()>> {
        let lock = index.wrapping_mul(0x9E37_79B1) as usize >> (32 - 14);
        self.locks[lock].try_lock().ok()
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Bitmask backing [`HostHeap::dynamic`] / [`HostHeap::release`] (64 slots per
/// word, 32 KiB for 262,144 slots: L1-resident and 64x faster to scan than
/// `Vec<bool>` under the contended `next` mutex).
struct DynamicBits {
    words: Vec<u64>,
    len: usize,
}

impl DynamicBits {
    fn new(len: usize) -> Self {
        Self { words: vec![0u64; len.div_ceil(64)], len }
    }

    /// Finds the first contiguous run of `n` free slots in `[lo, hi)`.
    fn find_in(&self, lo: usize, hi: usize, n: usize) -> Option<usize> {
        if hi <= lo || hi - lo < n {
            return None;
        }
        if n == 1 {
            let mut i = lo;
            while i < hi {
                let w_idx = i >> 6;
                let bit = i & 63;
                let end_bit = (hi - (w_idx << 6)).min(64);
                let mask = if end_bit == 64 { u64::MAX } else { (1u64 << end_bit) - 1 } & !((1u64 << bit) - 1);
                let free = !self.words[w_idx] & mask;
                if free != 0 {
                    return Some((w_idx << 6) + free.trailing_zeros() as usize);
                }
                i = (w_idx + 1) << 6;
            }
            return None;
        }
        let mut run = 0usize;
        let mut i = lo;
        while i < hi {
            let w_idx = i >> 6;
            let bit = i & 63;
            let end_bit = (hi - (w_idx << 6)).min(64);
            let avail = end_bit - bit;
            let word = self.words[w_idx];
            if bit == 0 && avail == 64 {
                if word == 0 {
                    run += 64;
                    if run >= n {
                        return Some(i + 64 - run);
                    }
                    i += 64;
                    continue;
                }
                if word == u64::MAX {
                    run = 0;
                    i += 64;
                    continue;
                }
            }
            for b in bit..end_bit {
                if (word & (1u64 << b)) != 0 {
                    run = 0;
                } else {
                    run += 1;
                    if run == n {
                        return Some((w_idx << 6) + b + 1 - n);
                    }
                }
            }
            i = (w_idx + 1) << 6;
        }
        None
    }

    fn find_run(&self, cursor: usize, n: usize) -> Option<usize> {
        if n == 0 || n > self.len {
            return None;
        }
        if let Some(at) = self.find_in(cursor, self.len, n) {
            return Some(at);
        }
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(self.len);
        self.find_in(0, second_end, n)
    }

    /// Whether slot `index` is marked taken. `None` when `index` is past the mask.
    #[cfg(feature = "diagnostics")]
    fn occupied(&self, index: usize) -> Option<bool> {
        if index >= self.len {
            return None;
        }
        let word = *self.words.get(index >> 6)?;
        Some(word & (1u64 << (index & 63)) != 0)
    }

    fn set_range(&mut self, first: usize, n: usize) {
        let mut i = first;
        let end = first + n;
        while i < end {
            let w = i >> 6;
            let bit = i & 63;
            let take = (64 - bit).min(end - i);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            self.words[w] |= mask;
            i += take;
        }
    }

    /// Clears `first..end` and returns how many slots were previously taken.
    fn clear_range(&mut self, first: usize, end: usize) -> u32 {
        let mut given = 0u32;
        let mut i = first;
        while i < end {
            let w = i >> 6;
            let bit = i & 63;
            let take = (64 - bit).min(end - i);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            given += (self.words[w] & mask).count_ones();
            self.words[w] &= !mask;
            i += take;
        }
        given
    }
}

/// Compact 8-byte slot holding an optional owned `ID3D12Resource` COM pointer
/// with bit 0 as a lightweight spinlock for rare concurrent readers (`kept_in`).
/// Reduces `HostHeap::kept` from 24 B/slot (~50 MB) to 8 B/slot (~16 MB),
/// eliminating 2M+ `SRWLOCK` mutexes and keeping the table inside L3 cache.
struct KeptSlot {
    ptr: std::sync::atomic::AtomicUsize,
}

impl KeptSlot {
    const LOCK_BIT: usize = 1;

    fn new() -> Self {
        Self {
            ptr: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[inline]
    fn lock_raw(&self) -> usize {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let mut cur = self.ptr.load(Relaxed) & !Self::LOCK_BIT;
        loop {
            match self.ptr.compare_exchange_weak(cur, cur | Self::LOCK_BIT, Acquire, Relaxed) {
                Ok(_) => return cur,
                Err(actual) => {
                    if actual & Self::LOCK_BIT != 0 {
                        std::hint::spin_loop();
                        cur = actual & !Self::LOCK_BIT;
                    } else {
                        cur = actual;
                    }
                }
            }
        }
    }

    #[inline]
    fn unlock_raw(&self, new_raw: usize) {
        debug_assert_eq!(new_raw & Self::LOCK_BIT, 0);
        self.ptr.store(new_raw, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    fn swap_ref(&self, resource: Option<&ID3D12Resource>) -> Option<ID3D12Resource> {
        use std::sync::atomic::Ordering::Acquire;
        use windows::core::Interface;
        let want_raw = resource.map_or(0usize, |r| r.as_raw() as usize);
        if self.ptr.load(Acquire) == want_raw {
            return None;
        }
        let cur = self.lock_raw();
        if cur == want_raw {
            self.unlock_raw(cur);
            return None;
        }
        let new_raw = resource.map_or(0usize, |r| r.clone().into_raw() as usize);
        self.unlock_raw(new_raw);
        if cur != 0 {
            // SAFETY: `cur` was an owned `ID3D12Resource::into_raw()` pointer removed from this slot.
            Some(unsafe { ID3D12Resource::from_raw(cur as *mut core::ffi::c_void) })
        } else {
            None
        }
    }

    #[inline]
    fn swap_owned(&self, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        use std::sync::atomic::Ordering::Acquire;
        use windows::core::Interface;
        let want_raw = resource.as_ref().map_or(0usize, |r| r.as_raw() as usize);
        if self.ptr.load(Acquire) == want_raw {
            return None;
        }
        let cur = self.lock_raw();
        if cur == want_raw {
            self.unlock_raw(cur);
            return None;
        }
        let new_raw = resource.map_or(0usize, |r| r.into_raw() as usize);
        self.unlock_raw(new_raw);
        if cur != 0 {
            // SAFETY: `cur` was an owned `ID3D12Resource::into_raw()` pointer removed from this slot.
            Some(unsafe { ID3D12Resource::from_raw(cur as *mut core::ffi::c_void) })
        } else {
            None
        }
    }

    fn get_cloned(&self) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        let cur = self.lock_raw();
        let out = if cur != 0 {
            // SAFETY: `cur` is a live owned `ID3D12Resource` pinned by `LOCK_BIT`.
            let borrowed = std::mem::ManuallyDrop::new(unsafe {
                ID3D12Resource::from_raw(cur as *mut core::ffi::c_void)
            });
            Some((*borrowed).clone())
        } else {
            None
        };
        self.unlock_raw(cur);
        out
    }
}

impl Drop for KeptSlot {
    fn drop(&mut self) {
        use windows::core::Interface;
        let raw = *self.ptr.get_mut() & !Self::LOCK_BIT;
        if raw != 0 {
            // SAFETY: `raw` is an owned `ID3D12Resource::into_raw()` pointer.
            let _ = unsafe { ID3D12Resource::from_raw(raw as *mut core::ffi::c_void) };
        }
    }
}

pub(crate) struct HostHeap {
    /// Strictly monotonic identifier for this `HostHeap` instance (prevents
    /// ABA collisions in TLS descriptor-table caches if a heap is recreated).
    id: u64,
    /// Monotonic generation assigned to each [`Zone2Slab`] carved from dynamic slots.
    next_slab_gen: std::sync::atomic::AtomicU64,
    /// Invalidated whenever any Zone-2 slab is reclaimed/evicted or the heap's
    /// dynamic slab epoch must reset mid-frame.
    slab_invalidation_gen: std::sync::atomic::AtomicU64,
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    /// Title's original descriptor count before optional Zone 0+1 compaction
    /// (`VICTORY_HEAP_COMPACT`), so expected Zone-2 API writes stay silent.
    title_count: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Startup-verified AMD RDNA2 direct GPU-BAR descriptor layout for zero-COM
    /// raw buffer SRV/CBV synthesis and direct 32-byte descriptor copies.
    amd_direct: Option<AmdDirectHeap>,
    /// Opt-in GPU descriptor relocation engine (`VICTORY_GPU_DESC_RELOC=1 &&
    /// amd_direct.is_some() && !debug_layer_active`); `None` by default (0 overhead).
    gpu_reloc: Option<std::sync::Arc<GpuRelocHeapEntry>>,
    /// Per-slot dirty bitset for the main half's secondary descriptor array
    /// (`amd.sec_base`): 0 means `sec_base[slot]` is known-zero from startup,
    /// eliminating ~99.9% of GPU-BAR `sec_base` writes.
    sec_dirty: Box<[std::sync::atomic::AtomicU64]>,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twin_count: u32,
    twins: Box<[std::sync::atomic::AtomicU64]>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// Lock-free mirror of `away.len()` so `texture_slot_here` skips locking
    /// `away` when zero slots are currently missing memory.
    away_len: std::sync::atomic::AtomicUsize,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    /// Co-located raw pointer mirror + Mutex<Option<ID3D12Resource>> so the
    /// fast-path pointer check and lock acquisition share one L1/L3 cache line.
    kept: Box<[KeptSlot]>,
    /// Occupancy bitset for `kept` (`1` = slot may hold a non-null COM ref):
    /// lets `release_batch` and `unpin_resources` scan only occupied slots in
    /// microseconds instead of walking 1.3M entries.
    kept_bits: Box<[std::sync::atomic::AtomicU64]>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, DynamicBits)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Title slots holding a ray-tracing acceleration structure view address in
    /// `VIEW_ADDRESSES` (zeroed when cleared).
    rtas_addrs: Slots,
    /// Permanent 64-slot RTAS bank base slot (`0` when `RtMode == Off`).
    rtas_bank_base: u32,
    /// Permanent 64-slot RTAS bank length (`64` when `RtMode != Off`, `0` when `Off`).
    rtas_bank_len: u32,
    /// Live RTAS descriptor state shared with `LIVE_RTAS_HEAPS` (`None` when `RtMode == Off`).
    rtas_state: Option<std::sync::Arc<Mutex<RtasHeapState>>>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Its slots ([`Queued`]).
    queued: std::sync::Arc<Queued>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
}

/// Whether a slot's write of no placed texture view leaves `placed` alone
/// when the slot is not in it ([`HostHeap::spanned`]; `VICTORY_SPANS_QUICK=0`:
/// its lock is taken for every write, as before).
///
/// Every record the pass over records copied as bytes mirrors went by that
/// one lock of the heap, from six threads, with the title's own threads and
/// the texture passes: 4 of the 16 ms a frame the submitting thread waited
/// for that pass were its threads waiting there (run city4, timeline 113).
/// What is done is the same: forgetting a slot that is not there does
/// nothing.
///
/// Run heapsync-ab3 (A/B in the street): 13,300 of 13,500 such writes a
/// frame left it alone; making views 1.7 ms a frame against 2.4, the pass
/// 11.7-12.0 ms against 13.2-13.8; the picture the same.
/// Since the last frame line: writes that left `placed` alone
/// ([`spans_quick`]), writes that took its lock.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Periodic GPU descriptor relocator telemetry (`VICTORY_GPU_DESC_RELOC=1`):
/// total descriptor slots relocated, compute prelude dispatches, lazy GPU page-table
/// region mappings, and CPU fallback descriptors across all `HostHeap`s.
pub(crate) static GPU_RELOC_SLOTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static GPU_RELOC_DISPATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static GPU_RELOC_PT_MAPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static GPU_RELOC_CPU_FALLBACKS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static GPU_RELOC_ZERO_FIND_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static GPU_RELOC_SMALL_CPU_FLUSHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Records one CPU fallback descriptor while `VICTORY_GPU_DESC_RELOC=1` is active.
#[inline(always)]
pub(crate) fn note_gpu_reloc_cpu_fallback() {
    GPU_RELOC_CPU_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Takes and resets periodic `(gpu_reloc_slots, gpu_reloc_dispatches)` telemetry counters.
#[allow(dead_code)]
pub(crate) fn gpu_reloc_stats_take() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        GPU_RELOC_SLOTS.swap(0, Relaxed),
        GPU_RELOC_DISPATCHES.swap(0, Relaxed),
    )
}

/// Non-destructive snapshot of `(gpu_reloc_slots, gpu_reloc_dispatches)` telemetry counters.
#[allow(dead_code)]
pub(crate) fn gpu_reloc_stats_snapshot() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        GPU_RELOC_SLOTS.load(Relaxed),
        GPU_RELOC_DISPATCHES.load(Relaxed),
    )
}

/// Emits a per-30s telemetry summary line when `VICTORY_GPU_DESC_RELOC=1`.
/// Zero overhead when `VICTORY_GPU_DESC_RELOC=0` (single `OnceLock<bool>` check).
pub(crate) fn gpu_reloc_periodic_log(frames: f64) {
    if !crate::gpu_desc_reloc::enabled() {
        return;
    }
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static ACC_FRAMES: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::coarse_ms();
    let f_add = frames.round().max(1.0) as u64;
    let total_frames = ACC_FRAMES.fetch_add(f_add, Relaxed) + f_add;
    let prev = LAST_MS.load(Relaxed);
    if prev == 0 {
        let _ = LAST_MS.compare_exchange(0, now.max(1), Relaxed, Relaxed);
        return;
    }
    if now.saturating_sub(prev) < 30_000 {
        return;
    }
    if LAST_MS
        .compare_exchange(prev, now, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let win_frames = ACC_FRAMES.swap(0, Relaxed).max(total_frames).max(1) as f64;
    let slots = GPU_RELOC_SLOTS.swap(0, Relaxed);
    let dispatches = GPU_RELOC_DISPATCHES.swap(0, Relaxed);
    let small_cpu_flushes = GPU_RELOC_SMALL_CPU_FLUSHES.swap(0, Relaxed);
    let zero_find_hits = GPU_RELOC_ZERO_FIND_HITS.swap(0, Relaxed);
    let pt_maps = GPU_RELOC_PT_MAPS.swap(0, Relaxed);
    let cpu_fallbacks = GPU_RELOC_CPU_FALLBACKS.swap(0, Relaxed);
    tracing::info!(
        gpu_reloc_slots = slots,
        gpu_reloc_dispatches = dispatches,
        gpu_reloc_small_cpu_flushes = small_cpu_flushes,
        gpu_reloc_zero_find_hits = zero_find_hits,
        gpu_reloc_pt_maps = pt_maps,
        gpu_reloc_cpu_fallbacks = cpu_fallbacks,
        "gpu descriptor relocator 30s (VICTORY_GPU_DESC_RELOC=1): gpu_reloc_slots={slots} ({:.1}/f), gpu_reloc_dispatches={dispatches} ({:.1}/f), gpu_reloc_small_cpu_flushes={small_cpu_flushes} ({:.1}/f), gpu_reloc_zero_find_hits={zero_find_hits} ({:.1}/f), gpu_reloc_pt_maps={pt_maps}, gpu_reloc_cpu_fallbacks={cpu_fallbacks} ({:.1}/f)",
        slots as f64 / win_frames,
        dispatches as f64 / win_frames,
        small_cpu_flushes as f64 / win_frames,
        zero_find_hits as f64 / win_frames,
        cpu_fallbacks as f64 / win_frames,
    );
}

struct TrackedRelocShadow {
    id: u64,
    weak: std::sync::Weak<crate::shadow::Shadow>,
    start: u64,
    pc_gpu: u64,
    len: u64,
    flags: u32,
}

/// Shared per-`HostHeap` GPU descriptor relocation state registered weakly in
/// `LIVE_GPU_RELOC_HEAPS` so `host.rs` flight preludes can dispatch, commit, and
/// fence-reclaim active heaps with zero overhead when `VICTORY_GPU_DESC_RELOC=0`.
struct GpuRelocHeapEntry {
    engine: crate::gpu_desc_reloc::d3d12::GpuRelocEngine,
    heap_gpu: u64,
    rec_base: usize,
    slot_limit: u32,
    raw: u32,
    _heap: ID3D12DescriptorHeap,
    pt_shadow_gen: std::sync::atomic::AtomicU64,
    pt_epoch: std::sync::atomic::AtomicU64,
    /// Shared 256-slot direct-mapped atomic cache storing `((pt_epoch & 0xFFFF) << 48) | (shadow_id & 0xFFFF_FFFF_FFFF)`.
    mapped_ids: Box<[std::sync::atomic::AtomicU64]>,
    tracked: Mutex<Vec<TrackedRelocShadow>>,
    reloc_slots: std::sync::atomic::AtomicU64,
    reloc_dispatches: std::sync::atomic::AtomicU64,
}

// SAFETY: `GpuRelocEngine` and `ID3D12DescriptorHeap` are free-threaded; mutable fields
// are protected by atomics or `tracked` mutex.
unsafe impl Send for GpuRelocHeapEntry {}
unsafe impl Sync for GpuRelocHeapEntry {}

impl GpuRelocHeapEntry {
    const MAPPED_CACHE_LEN: usize = 256;

    #[inline(always)]
    fn pack_mapped(epoch: u64, shadow_id: u64) -> u64 {
        ((epoch & 0xFFFF) << 48) | (shadow_id & 0x0000_FFFF_FFFF_FFFF)
    }

    fn new(
        engine: crate::gpu_desc_reloc::d3d12::GpuRelocEngine,
        heap_gpu: u64,
        rec_base: usize,
        slot_limit: u32,
        raw: u32,
        heap: ID3D12DescriptorHeap,
    ) -> Self {
        let mapped_ids = (0..Self::MAPPED_CACHE_LEN)
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            engine,
            heap_gpu,
            rec_base,
            slot_limit,
            raw,
            _heap: heap,
            pt_shadow_gen: std::sync::atomic::AtomicU64::new(crate::shadow::buffers_removed()),
            pt_epoch: std::sync::atomic::AtomicU64::new(1),
            mapped_ids,
            tracked: Mutex::new(Vec::with_capacity(64)),
            reloc_slots: std::sync::atomic::AtomicU64::new(0),
            reloc_dispatches: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Lazily mirrors `shadow`'s verified `(xbox_va, pc_gpuva, len)` region into
    /// `GpuPageTable` using a 2-level lock-free cache (TLS -> shared atomic -> mutex).
    fn ensure_shadow_mapped(
        &self,
        heap_id: u64,
        tls: &mut GpuRelocTlsCache,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
    ) -> bool {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let sid = shadow.id();
        let epoch = self.pt_epoch.load(Relaxed);
        if tls.heap_id == heap_id && tls.pt_epoch == epoch {
            let slot = (sid as usize) & (GpuRelocTlsCache::LEN - 1);
            if tls.mapped_ids[slot] == sid {
                return true;
            }
        }
        let (start, len) = shadow.span();
        if len == 0
            || (start & (crate::gpu_desc_reloc::PAGE_SIZE - 1)) != 0
            || start
                .checked_add(len)
                .is_none_or(|e| e > crate::gpu_desc_reloc::PAGE_TABLE_VA_LIMIT)
        {
            return false;
        }
        let pc_gpu = shadow.gpu(start);
        if (pc_gpu >> 48) != 0 || pc_gpu.checked_add(len).is_none_or(|e| (e >> 48) != 0) {
            return false;
        }
        let packed = Self::pack_mapped(epoch, sid);
        let shared_idx = (sid as usize) & (Self::MAPPED_CACHE_LEN - 1);
        if self.mapped_ids[shared_idx].load(Acquire) == packed {
            tls.remember(heap_id, epoch, sid);
            return true;
        }
        let flags = if shadow.in_place() {
            crate::gpu_desc_reloc::PT_FLAG_IN_PLACE
        } else {
            0
        };
        let mut tracked = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        let cur_epoch = self.pt_epoch.load(Acquire);
        let already = tracked.iter().any(|t| t.id == sid);
        if !already {
            if !self.engine.map_region(start, pc_gpu, len, flags) {
                return false;
            }
            GPU_RELOC_PT_MAPS.fetch_add(1, Relaxed);
            tracked.push(TrackedRelocShadow {
                id: sid,
                weak: std::sync::Arc::downgrade(shadow),
                start,
                pc_gpu,
                len,
                flags,
            });
        }
        let cur_packed = Self::pack_mapped(cur_epoch, sid);
        self.mapped_ids[shared_idx].store(cur_packed, Release);
        tls.remember(heap_id, cur_epoch, sid);
        true
    }

    /// Prunes dropped `Weak<Shadow>` regions from `GpuPageTable` whenever
    /// `shadow::buffers_removed()` advances. Because every in-flight `HostList` pins
    /// its referenced `Arc<Shadow>`, only genuinely dead shadows (`strong_count() == 0`)
    /// are ever unmapped, eliminating mid-flight page-table races without touching `shadow.rs`.
    fn prune_dead_shadows(&self) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let cur_sg = crate::shadow::buffers_removed();
        if cur_sg == self.pt_shadow_gen.load(Relaxed) {
            return;
        }
        let mut tracked = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        self.pt_shadow_gen.store(cur_sg, Release);
        let mut dead: Vec<(u64, u64)> = Vec::new();
        tracked.retain(|t| {
            if t.weak.strong_count() == 0 {
                dead.push((t.start, t.len));
                false
            } else {
                true
            }
        });
        if dead.is_empty() {
            return;
        }
        self.engine.with_page_table(|pt| {
            for &(start, len) in &dead {
                pt.unmap_region(start, len);
            }
            for live in tracked.iter() {
                let l_end = live.start.saturating_add(live.len);
                let overlaps = dead.iter().any(|&(d_start, d_len)| {
                    let d_end = d_start.saturating_add(d_len);
                    live.start < d_end && d_start < l_end
                });
                if overlaps {
                    let _ = pt.map_region(live.start, live.pc_gpu, live.len, live.flags);
                }
            }
        });
        // Bump `pt_epoch` (skip 0 so default 0 slots never collide) and invalidate resident table.
        self.engine.resident_table().invalidate();
        let mut next = self.pt_epoch.load(Acquire).wrapping_add(1);
        if (next & 0xFFFF) == 0 {
            next = next.wrapping_add(1);
        }
        self.pt_epoch.store(next, Release);
    }

    fn flush_small_cpu(&self, emit_twins: bool, native_cbv_256: bool, min_batch: u32) -> u32 {
        let effective_twins = emit_twins && self.raw != 0;
        // SAFETY: `self.rec_base` is the verified linear BAR base of `self._heap` covering
        // `self.slot_limit` main slots plus `self.raw` twin bank when `effective_twins`.
        let flushed = unsafe {
            self.engine.flush_small_cpu_bar(
                self.rec_base,
                self.slot_limit,
                self.raw,
                effective_twins,
                native_cbv_256,
                min_batch,
            )
        };
        if flushed > 0 {
            use std::sync::atomic::Ordering::Relaxed;
            self.reloc_slots.fetch_add(u64::from(flushed), Relaxed);
            GPU_RELOC_SLOTS.fetch_add(u64::from(flushed), Relaxed);
            GPU_RELOC_SMALL_CPU_FLUSHES.fetch_add(1, Relaxed);
        }
        flushed
    }

    fn flush_slice_cpu_fallback(
        &self,
        slots: &[crate::gpu_desc_reloc::XboxDescSlot],
        emit_twins: bool,
        native_cbv_256: bool,
    ) {
        let effective_twins = emit_twins && self.raw != 0;
        // SAFETY: `self.rec_base` is the verified linear BAR base of `self._heap` covering
        // `self.slot_limit` main slots plus `self.raw` twin bank when `effective_twins`.
        unsafe {
            self.engine.flush_slice_cpu_bar(
                slots,
                self.rec_base,
                self.slot_limit,
                self.raw,
                effective_twins,
                native_cbv_256,
            );
        }
    }

    fn dispatch_prelude(
        &self,
        list: &ID3D12GraphicsCommandList,
        emit_twins: bool,
        native_cbv_256: bool,
    ) -> u32 {
        let effective_twins = emit_twins && self.raw != 0;
        let relocated = self.engine.record_prelude(
            list,
            self.heap_gpu,
            self.raw,
            effective_twins,
            native_cbv_256,
        );
        if relocated > 0 {
            use std::sync::atomic::Ordering::Relaxed;
            self.reloc_slots.fetch_add(u64::from(relocated), Relaxed);
            self.reloc_dispatches.fetch_add(1, Relaxed);
            GPU_RELOC_SLOTS.fetch_add(u64::from(relocated), Relaxed);
            GPU_RELOC_DISPATCHES.fetch_add(1, Relaxed);
        }
        relocated
    }
}

/// Global registry of active `GpuReloc`-enabled shader-visible `HostHeap`s.
/// Never touched when `VICTORY_GPU_DESC_RELOC=0` (zero overhead).
static LIVE_GPU_RELOC_HEAPS: Mutex<Vec<std::sync::Weak<GpuRelocHeapEntry>>> =
    Mutex::new(Vec::new());

fn live_gpu_reloc_heaps() -> Vec<std::sync::Arc<GpuRelocHeapEntry>> {
    let mut heaps = LIVE_GPU_RELOC_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(heaps.len());
    heaps.retain(|w| {
        if let Some(arc) = w.upgrade() {
            out.push(arc);
            true
        } else {
            false
        }
    });
    out
}

/// Fast check for `host.rs`: true iff `VICTORY_GPU_DESC_RELOC=1` and at least one
/// active shader-visible `HostHeap` has queued descriptors waiting for prelude dispatch.
#[allow(dead_code)]
pub(crate) fn has_pending_gpu_reloc() -> bool {
    if !crate::gpu_desc_reloc::enabled() {
        return false;
    }
    let heaps = live_gpu_reloc_heaps();
    heaps.iter().any(|h| h.engine.pending_count() > 0)
}

/// Flushes tiny flights (`< VICTORY_GPU_DESC_RELOC_MIN_BATCH`, default `128`) directly to
/// CPU GPU-BAR in `~1 µs` so they skip opening a prelude command list, launching
/// `CS_RelocateDescriptors`, and emitting a global `UAV(NULL)` pipeline barrier.
///
/// Returns `true` iff at least one active heap still has `>= min_batch` pending slots
/// requiring a GPU compute prelude dispatch in `record_gpu_reloc`.
pub(crate) fn flush_small_and_has_gpu_reloc() -> bool {
    if !crate::gpu_desc_reloc::enabled() {
        return false;
    }
    let heaps = live_gpu_reloc_heaps();
    if heaps.is_empty() {
        return false;
    }
    let min_batch = crate::gpu_desc_reloc::min_batch();
    let native_cbv_256 = !crate::port_cbv::on() && crate::port_cbv::native_256_on();
    let mut any_gpu_dispatch = false;
    for entry in heaps {
        entry.prune_dead_shadows();
        let pending = entry.engine.pending_count();
        if pending == 0 {
            continue;
        }
        if pending < min_batch {
            let flushed = entry.flush_small_cpu(true, native_cbv_256, min_batch);
            if flushed == 0 && entry.engine.pending_count() > 0 {
                any_gpu_dispatch = true;
            }
        } else {
            any_gpu_dispatch = true;
        }
    }
    any_gpu_dispatch
}

/// Records `CS_RelocateDescriptors` prelude dispatches onto `list` for every active
/// shader-visible `HostHeap` with pending descriptors (`>= min_batch`, flushing any tiny
/// `< min_batch` heap directly to CPU BAR without emitting `UAV(NULL)`), proactively
/// reclaiming completed fences and pruning dead shadows first. Returns total GPU-relocated slots.
pub(crate) fn dispatch_pending_gpu_reloc(
    list: &ID3D12GraphicsCommandList,
    completed_fence: u64,
) -> u32 {
    if !crate::gpu_desc_reloc::enabled() {
        return 0;
    }
    let heaps = live_gpu_reloc_heaps();
    if heaps.is_empty() {
        return 0;
    }
    let min_batch = crate::gpu_desc_reloc::min_batch();
    let native_cbv_256 = !crate::port_cbv::on() && crate::port_cbv::native_256_on();
    let emit_twins = true;
    let mut total = 0u32;
    for entry in heaps {
        if completed_fence != u64::MAX {
            entry.engine.reclaim(completed_fence);
        }
        entry.prune_dead_shadows();
        let pending = entry.engine.pending_count();
        if pending == 0 {
            continue;
        }
        if pending < min_batch {
            let flushed = entry.flush_small_cpu(emit_twins, native_cbv_256, min_batch);
            if flushed > 0 {
                continue;
            }
        }
        if entry.engine.pending_count() > 0 {
            total += entry.dispatch_prelude(list, emit_twins, native_cbv_256);
        }
    }
    total
}

/// Tags all uncommitted GPU reloc ring slices across live heaps with submission `fence`.
pub(crate) fn commit_gpu_reloc_flight(fence: u64) {
    if !crate::gpu_desc_reloc::enabled() {
        return;
    }
    for entry in live_gpu_reloc_heaps() {
        entry.engine.commit_flight(fence);
    }
}

/// Reclaims completed GPU reloc ring slices (`<= completed_fence`) across live heaps.
pub(crate) fn reclaim_gpu_reloc(completed_fence: u64) {
    if !crate::gpu_desc_reloc::enabled() {
        return;
    }
    for entry in live_gpu_reloc_heaps() {
        entry.engine.reclaim(completed_fence);
    }
}

/// Commits and immediately reclaims GPU reloc ring slices up to `fence` after sync wait.
pub(crate) fn reclaim_gpu_reloc_sync(fence: u64) {
    if !crate::gpu_desc_reloc::enabled() {
        return;
    }
    for entry in live_gpu_reloc_heaps() {
        entry.engine.reclaim_sync(fence);
    }
}

/// True when the D3D12 Debug Layer (`d3d12SDKLayers.dll`) is active on `device`.
/// Direct-to-heap Root UAV writes (`VICTORY_GPU_DESC_RELOC=1`) are strictly disabled
/// whenever the Debug Layer is active so validation never rejects descriptor-heap GPUVAs.
#[inline]
fn debug_layer_active(device: &ID3D12Device) -> bool {
    use windows::core::Interface;
    device.cast::<ID3D12InfoQueue>().is_ok()
}

fn spans_quick() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPANS_QUICK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPANS_QUICK").is_none_or(|v| v != "0"))
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` (`11`).
const RTAS_VIEW_DIM: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;

/// Cached DXR 1.1 capability on the live host device.
#[inline]
fn dxr_supported_host() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| host().is_some_and(|h| crate::rtas::dxr_1_1_supported(&h.device)))
}

/// Writes a native DXR 1.1 `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` (`11`)
/// SRV at `at` with 256-byte-aligned `pc_tlas_gpuva`. When `pc_tlas_gpuva == 0`,
/// substitutes `crate::rtas::null_tlas_gpuva()` (a valid permanent 0-instance PC TLAS
/// in `RtMode::Shadow|Hw` so ungated RDNA2 `TraceRayInline` never TDRs, or `0` in
/// `RtMode::Off`/uninitialized — NEVER a null 2D texture!).
#[inline]
pub(crate) fn write_rtas_srv_at(
    device: &ID3D12Device,
    pc_tlas_gpuva: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let resolved = if pc_tlas_gpuva != 0 {
        pc_tlas_gpuva
    } else {
        crate::rtas::null_tlas_gpuva()
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: resolved & !0xFF,
            },
        },
    };
    // SAFETY: D3D12 requires `pResource == NULL` for RTAS SRVs; `Location` is 256B-aligned or 0.
    unsafe {
        device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at);
    }
}

/// Pure layout split reserving the permanent 64-slot RTAS bank at the end of
/// dynamic slots ONLY when `!sampler && rt_active`. Wastes `0` slots when `RtMode == Off`.
#[inline]
fn reserve_rtas_bank(sampler: bool, count: u32, extra: u32, rt_active: bool) -> (u32, u32, u32) {
    let bank = crate::rtas::RTAS_BANK_SLOTS;
    if !sampler && rt_active && extra >= bank {
        let dyn_slots = extra - bank;
        (dyn_slots, count + dyn_slots, bank)
    } else {
        (extra, 0, 0)
    }
}

/// Per-`HostHeap` RTAS descriptor state kept behind `Arc<Mutex<_>>` so global
/// `update_rtas_bank_slot` and `refresh_rtas_views` remain 100% safe across
/// `HostHeap` moves and drops.
struct RtasHeapState {
    cpu: usize,
    step: u32,
    count: u32,
    rtas_bank_base: u32,
    rtas_bank_len: u32,
    zone01_slots: std::collections::HashMap<u32, u64>,
    _heap: ID3D12DescriptorHeap,
}

// SAFETY: D3D12 descriptor heaps are free-threaded; all mutations to `RtasHeapState`
// are serialized through its `Mutex`.
unsafe impl Send for RtasHeapState {}

static LIVE_RTAS_HEAPS: Mutex<Vec<std::sync::Weak<Mutex<RtasHeapState>>>> = Mutex::new(Vec::new());

/// Updates permanent RTAS bank slot `bank_slot` (`0..RTAS_BANK_SLOTS`) across all live
/// non-sampler `HostHeap`s that reserved an RTAS bank (`RtMode != Off`).
pub(crate) fn update_rtas_bank_slot(bank_slot: u32, pc_tlas_gpuva: u64) {
    if !crate::rtas::rt_mode().is_active() || bank_slot >= crate::rtas::RTAS_BANK_SLOTS {
        return;
    }
    let Some(host) = host() else { return };
    if !dxr_supported_host() {
        return;
    }
    let live: Vec<std::sync::Arc<Mutex<RtasHeapState>>> = {
        let mut heaps = LIVE_RTAS_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(heaps.len());
        heaps.retain(|w| {
            if let Some(arc) = w.upgrade() {
                out.push(arc);
                true
            } else {
                false
            }
        });
        out
    };
    for arc in live {
        let state = arc.lock().unwrap_or_else(|e| e.into_inner());
        if bank_slot < state.rtas_bank_len {
            let slot = state.rtas_bank_base + bank_slot;
            let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: state.cpu + slot as usize * state.step as usize,
            };
            write_rtas_srv_at(&host.device, pc_tlas_gpuva, at);
        }
    }
}

/// Sweeps active Zone 0+1 RTAS descriptor slots (`rtas_addrs`) across all live
/// non-sampler `HostHeap`s (~4–20 slots, <1 µs) and refreshes their native
/// `ViewDimension == 11` SRVs when `RtasRegistry` updates `title_va -> pc_tlas_gpuva`.
/// Passing `title_va == 0` refreshes every recorded Zone 0+1 RTAS slot via `rtas::lookup_pc_tlas_gpuva`.
pub(crate) fn refresh_rtas_views(title_va: u64, pc_tlas_gpuva: u64) {
    if !crate::rtas::rt_mode().is_active() {
        return;
    }
    let Some(host) = host() else { return };
    if !dxr_supported_host() {
        return;
    }
    let live: Vec<std::sync::Arc<Mutex<RtasHeapState>>> = {
        let mut heaps = LIVE_RTAS_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(heaps.len());
        heaps.retain(|w| {
            if let Some(arc) = w.upgrade() {
                out.push(arc);
                true
            } else {
                false
            }
        });
        out
    };
    for arc in live {
        let state = arc.lock().unwrap_or_else(|e| e.into_inner());
        for (&slot, &xbox_va) in &state.zone01_slots {
            if slot < state.count && (title_va == 0 || xbox_va == title_va) {
                let loc = if title_va != 0 {
                    pc_tlas_gpuva
                } else {
                    crate::rtas::lookup_pc_tlas_gpuva(xbox_va)
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: state.cpu + slot as usize * state.step as usize,
                };
                write_rtas_srv_at(&host.device, loc, at);
            }
        }
    }
}

static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

static TEXTURE_VIEW_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static LIST_VIEWS_DRAIN_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static EPHEMERAL_VIEWS_DRAIN_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn request_list_views_drain_throttled(min_interval_ms: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST_DRAIN_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_DRAIN_MS.load(Relaxed);
    if now.saturating_sub(prev) >= min_interval_ms
        && LAST_DRAIN_MS
            .compare_exchange(prev, now, Relaxed, Relaxed)
            .is_ok()
    {
        LIST_VIEWS_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// Periodically wraps only the ephemeral buffer/CBV ring `[EPHEMERAL_BASE..SLOTS)`
/// in every thread's `ListViews` so idle `LOOSE` windows release their `Arc<Shadow>`
/// and `ID3D12Resource` COM refs without disturbing cached persistent textures.
#[inline]
pub(crate) fn request_ephemeral_views_drain_throttled(min_interval_ms: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST_EPH_DRAIN_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_EPH_DRAIN_MS.load(Relaxed);
    if now.saturating_sub(prev) >= min_interval_ms
        && LAST_EPH_DRAIN_MS
            .compare_exchange(prev, now, Relaxed, Relaxed)
            .is_ok()
    {
        EPHEMERAL_VIEWS_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
pub(crate) fn texture_view_epoch() -> u64 {
    TEXTURE_VIEW_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
pub(crate) fn bump_texture_view_epoch() {
    TEXTURE_VIEW_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
#[allow(dead_code)]
pub(crate) fn levels_changed(start: u64) {
    bump_texture_view_epoch();
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    bump_texture_view_epoch();
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
    /// When it was asked (`crate::host::now_ms`), for `crate::texlate`.
    asked: u64,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER=1`; off).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v != "0"))
}

/// Whether a title slot that would show a texture made while submissions
/// begun before it may still run shows it only once those have finished
/// (`VICTORY_SHOW_NEW_LATER`, on; 0: at once, as before; A/B-able).
///
/// [`show_after`] left out slots made "at once" from a draw's table, the
/// texture pass's paths that are no upload of theirs, and the heap's own
/// look at buffer views: the device losses of steps-ab2, start-3 and the
/// user's play-1125-2107 (no ray tracing) were all page faults at the first
/// byte of a texture in a block made that millisecond, its slot changed "at
/// once" while lists sent before read that slot by index (its neighbours,
/// shown after their upload, did not fault).
pub(crate) fn show_new_later() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SHOW_NEW_LATER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_NEW_LATER").is_none_or(|v| v != "0"))
}

/// Slots [`show_new_later`] holds back now: heap, slot, record.
static NEW_PENDING: std::sync::LazyLock<Mutex<std::collections::HashSet<(usize, u32, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// Slots held back by [`show_new_later`] since the start.
pub(crate) static NEW_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The submissions begun when the host texture `view` shows was made, if
/// one begun before that may still run ([`crate::pool::begun_before`]). The
/// host texture is made here if it is not yet, as [`make`] would.
fn begun_before(view: &View) -> Option<u64> {
    // (Resolved first: the texture made here, a moment ago, is the case.)
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    let texture = crate::resource::host_resource(resource as crate::object::This)?;
    crate::pool::begun_before(texture)
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn neutral_hits() -> u64 {
    LATE[3].load(std::sync::atomic::Ordering::Relaxed)
}

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
static BEFORE: Mutex<std::collections::BTreeMap<u32, (u64, u64, (u64, u64), &'static str)>> =
    Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::now_ms(), crate::host::submissions(), by);
        BEFORE.lock().unwrap_or_else(|e| e.into_inner()).insert(index, entry);
    }
}

/// A 1x1 gray texture, in the place of one that is not there yet.
fn neutral() -> Option<&'static ID3D12Resource> {
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            let (from, data) = host.upload_buffer(256)?;
            // SAFETY: the buffer's mapping; plain creation and recording,
            // waited for before what it names goes.
            unsafe {
                // RGB = 0x80 (~0.502 neutral midpoint for diffuse/normal/roughness),
                // A = 0x7F (~0.498 < 0.5) so alpha-cutout foliage/leaf cards cleanly
                // discard while streaming instead of flashing solid/stippled grey quads.
                for pixel in std::slice::from_raw_parts_mut(data, 256).chunks_exact_mut(4) {
                    pixel.copy_from_slice(&[0x80, 0x80, 0x80, 0x7F]);
                }
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 1,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .ok()?;
                let made = made?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&made),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
                queue.Signal(&fence, 1).ok()?;
                // (Without an event: this waits.)
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
                Some(made)
            }
        })
        .as_ref()
}

/// Makes the descriptor of [`neutral`] for a slot of `view` at `at`, if the
/// view is a 2D texture's or an array's; else a null one of its kind.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    let dimension = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    let desc = match dimension {
        TEXTURE2D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        },
        TEXTURE2D_ARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
            },
        },
        _ => {
            null_for(view, at);
            return None;
        }
    };
    let (Some(texture), Some(host)) = (neutral(), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    Some(texture.clone())
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Texture slots whose `ahead` copy-queue upload failed or returned empty/incomplete:
/// `(heap_ptr, slot_index, handle, record_key)`. Drained by `texture_slots_remapped`
/// so the slot is immediately re-queued for normal list upload instead of remaining
/// permanently stuck on the flat grey `neutral` placeholder.
static AHEAD_REQUEUE: Mutex<Vec<(usize, u32, u64, u64)>> = Mutex::new(Vec::new());

/// Zero-overhead atomic texture-lifecycle health telemetry (logged every 5s as `TEX_HEALTH`):
/// `[0]` flip `make()` returned `None` (re-queued), `[1]` flip found unmapped (re-queued),
/// `[2]` `mirror()` dropped `keep_shown` to `NULL` due to `!room_lately()`,
/// `[3]` `ahead` copy-queue failure/empty re-queued, `[4]` upload refused due to `!room`,
/// `[5]` successful `texture_slots_flip`, `[6]` flip skipped because slot key changed/gone.
pub(crate) static TEX_HEALTH: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

fn requeue_ahead(heap: usize, index: u32, handle: u64, key: u64) {
    TEX_HEALTH[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    AHEAD_REQUEUE.lock().unwrap_or_else(|e| e.into_inner()).push((heap, index, handle, key));
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame). By description without
    /// its filler words (`crate::resource::without_filler`), which do not
    /// change the size.
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        let desc = crate::resource::without_filler(desc);
        *self.sizes.entry(desc).or_insert_with(|| crate::resource::placed_bytes(&desc))
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        // Uninitialized / placeholder views with address 0 must not enter
        // `Spans` or evict one another (prevented 146k+ false `unmake_stale`
        // null wipes and mutex storms in Wave 6).
        if start == 0 || end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with. Under `Rule::Start`, two
        // textures only clash if their byte ranges actually overlap AND one
        // starts inside the other's head block (`min(HEAD, len)`): small
        // packed textures (`256B_*` / `LINEAR`, 256-byte aligned on Scarlett)
        // placed adjacent (`old_end <= start`) must never evict each other.
        let new_head = HEAD.min(end - start);
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(new_head))
                .filter(|&(&at, &(old_end, _))| {
                    at < end
                        && start < old_end
                        && (at >= start || start < at.saturating_add(HEAD.min(old_end - at)))
                })
                .map(|(&at, _)| at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// `min(HEAD, len)` bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        let head = HEAD.min(end.saturating_sub(start));
        self.by_start.range(start.saturating_add(head)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        join(&mut ranges);
        if ranges.len() >= MOST {
            // No pass runs (no shader that picks textures by index is bound):
            // the slots there are looked at when they are due, as before.
            STALE[2].fetch_add(ranges.len() as u64, Relaxed);
            ranges.clear();
        }
    }
    ranges.push((start, end));
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
/// Raised from 8 to 64 (2 s at 30 fps, still ~4x under `TABLED_FRAMES`) so
/// per-draw descriptor table ring slots that wrap slower than 8 frames are
/// not mirrored redundantly by `sync_heaps` every frame.
const COPIED_FRAMES: u32 = 64;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    checked: TextureRecheck,
    /// When the slot first waited for this (`crate::host::now_ms`), for
    /// `crate::texlate`: kept over writes until it is brought up to date;
    /// and whether it waited for its memory meanwhile.
    since: u64,
    waited: bool,
    /// When a look last found its memory away (or no more of it): 0 none.
    away: u64,
}

/// The last whole upload of a texture picked by index. A zero fingerprint
/// means the slot has no recheck scheduled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TextureRecheck {
    pub(crate) address: u64,
    pub(crate) bytes: u64,
    pub(crate) fingerprint: u64,
    pub(crate) unchanged_looks: u8,
    pub(crate) uploaded: u64,
    /// This descriptor has already had an in-place change without a notice.
    pub(crate) changed_in_place: bool,
}

/// Deferred [`TextureQueue`] update emitted by `heap_textures` and flushed under
/// a single `self.textures.lock()` at the end of the pass.
pub(crate) enum TextureQueueOp {
    Done {
        index: u32,
        write: u64,
        again: Option<(u64, u64)>,
    },
    Later {
        index: u32,
        write: u64,
        frame: u64,
        most: u64,
    },
    Recheck {
        index: u32,
        write: u64,
        due: u64,
        checked: TextureRecheck,
    },
    Held {
        index: u32,
        write: u64,
        due: u64,
    },
}

/// Compact hot projection of [`Waiting`] scanned lock-free outside `textures`
/// (`VICTORY_QUEUE_SNAPSHOT`, on by default) to avoid blocking view-slot writers.
#[derive(Clone, Copy)]
struct HotSlot {
    index: u32,
    flags: u8,
    written: u64,
    due: u64,
    write: u64,
}

impl HotSlot {
    #[inline]
    fn from_waiting(index: u32, w: &Waiting) -> Self {
        let flags = u8::from(w.mapped > 0) | (u8::from(w.looks > 0) << 1);
        Self {
            index,
            flags,
            written: w.written,
            due: w.due,
            write: w.write,
        }
    }
}

fn queue_snapshot_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_SNAPSHOT").is_none_or(|v| v != "0"))
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::HashMap<u32, Waiting, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    hot: Vec<HotSlot>,
    pos: std::collections::HashMap<u32, usize, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
    /// Which slots are in `slots`, for those who only want one out
    /// ([`Queued`]).
    queued: std::sync::Arc<Queued>,
}

/// A bit for each slot of a heap's [`TextureQueue`], changed under its lock
/// and read without it: most of the 50,000 descriptors a frame written,
/// looked at and made are not textures, and all of them took that lock to
/// take nothing out of the queue (12 ms a frame of waiting, run city1).
/// Empty: not known.
#[derive(Default)]
pub(crate) struct Queued(Box<[std::sync::atomic::AtomicU64]>);

impl Queued {
    fn new(slots: u32) -> Queued {
        Queued((0..slots.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    fn set(&self, slot: u32, there: bool) {
        use std::sync::atomic::Ordering::SeqCst;
        if let Some(word) = self.0.get(slot as usize / 64) {
            let bit = 1 << (slot % 64);
            if there {
                word.fetch_or(bit, SeqCst);
            } else {
                word.fetch_and(!bit, SeqCst);
            }
        }
    }

    /// Whether `slot` may be in the queue.
    fn may(&self, slot: u32) -> bool {
        let word = self.0.get(slot as usize / 64);
        word.is_none_or(|w| w.load(std::sync::atomic::Ordering::SeqCst) >> (slot % 64) & 1 != 0)
    }
}

/// Slots due of a [`TextureQueue`], of those looked at before and of the
/// others: the frame each was written in, the slot and its write's number.
type Due = [Vec<(u64, u32, u64)>; 2];

impl TextureQueue {
    fn sync_hot(&mut self, index: u32) {
        if let Some(w) = self.slots.get(&index)
            && let Some(&slot_pos) = self.pos.get(&index)
        {
            self.hot[slot_pos] = HotSlot::from_waiting(index, w);
        }
    }

    fn insert(&mut self, index: u32, waiting: Waiting) {
        let entry = HotSlot::from_waiting(index, &waiting);
        if self.slots.insert(index, waiting).is_none() {
            let slot_pos = self.hot.len();
            self.hot.push(entry);
            self.pos.insert(index, slot_pos);
            self.queued.set(index, true);
        } else if let Some(&slot_pos) = self.pos.get(&index) {
            self.hot[slot_pos] = entry;
        }
    }

    fn take_out(&mut self, index: u32) -> bool {
        let was = self.slots.remove(&index).is_some();
        if was {
            if let Some(slot_pos) = self.pos.remove(&index) {
                self.hot.swap_remove(slot_pos);
                if slot_pos < self.hot.len() {
                    let moved = self.hot[slot_pos].index;
                    self.pos.insert(moved, slot_pos);
                }
            }
            self.queued.set(index, false);
        }
        was
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        let (since, waited, away) = self.kept(index);
        self.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: TextureRecheck::default(), since, waited, away });
    }

    /// What a slot written again keeps of its wait.
    fn kept(&self, index: u32) -> (u64, bool, u64) {
        self.slots.get(&index).map_or_else(
            || (crate::host::now_ms(), false, 0),
            |w| (w.since, w.waited || w.looks > 0 || w.mapped > 0, w.away),
        )
    }

    /// When slot `index` began to wait, whether it waited for its memory, and
    /// when a look last found that away.
    fn since(&self, index: u32) -> Option<(u64, bool, u64)> {
        self.slots.get(&index).map(|w| (w.since, w.waited || w.looks > 0 || w.mapped > 0, w.away))
    }

    fn remove(&mut self, index: u32) {
        self.take_out(index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        Self::in_order(self.all_due(frame), max)
    }

    /// The slots due at `frame`, for [`TextureQueue::in_order`].
    #[cfg(test)]
    fn all_due(&self, frame: u64) -> Due {
        let mut due = Due::default();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            due[usize::from(w.looks == 0 && w.mapped == 0)].push((w.written, index, w.write));
        }
        due
    }

    /// Single-pass collection of due slots (when `collect` is true) and queue
    /// census counters from a compact [`HotSlot`] slice (safe to run outside the lock).
    fn all_due_and_census_from_hot(hot: &[HotSlot], frame: u64, collect: bool) -> (Due, [u64; 5]) {
        let mut due = Due::default();
        let mut c = [hot.len() as u64, 0, 0, 0, 0];
        for h in hot {
            if h.flags & 1 != 0 {
                c[3] += 1;
            } else if h.flags & 2 != 0 {
                c[2] += 1;
            }
            if h.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(h.written));
                if collect {
                    due[usize::from(h.flags == 0)].push((h.written, h.index, h.write));
                }
            }
        }
        (due, c)
    }

    /// Partially orders the `need_new` newest (largest `.2`) entries at the
    /// front and `need_old` oldest (smallest `.2`) entries at the back in O(N),
    /// matching full descending sort for alternating newest/oldest consumption.
    fn order_ends(v: &mut [(u64, u32, u64)], max: usize) {
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        let len = v.len();
        if len <= max || len <= 128 {
            v.sort_unstable_by(newest_first);
            return;
        }
        let need_new = max.div_ceil(2).min(len);
        let need_old = (max / 2).min(len - need_new);
        if need_new > 0 {
            v.select_nth_unstable_by(need_new - 1, newest_first);
            v[..need_new].sort_unstable_by(newest_first);
        }
        if need_old > 0 {
            let rest = &mut v[need_new..];
            let old_start = rest.len() - need_old;
            rest.select_nth_unstable_by(old_start, newest_first);
            rest[old_start..].sort_unstable_by(newest_first);
        }
    }

    /// What [`TextureQueue::due`] says of `due` (with nothing held: selects
    /// only the `max` newest/oldest slots instead of full-sorting tens of
    /// thousands of entries).
    ///
    /// Alternates newest and oldest within both `again` and `fresh`, and
    /// interleaves `again` with `fresh` 1:1 so:
    /// - previously-queried `again` slots still start first,
    /// - newly-written `fresh` textures for the current shot/cutscene are never
    ///   starved behind thousands of unmapped `again` retries, and
    /// - older `again` slots whose memory streamed in later cannot starve for
    ///   thousands of frames behind newer retries.
    fn in_order([mut again, mut fresh]: Due, max: usize) -> Vec<(u32, u64)> {
        if max == 0 {
            return Vec::new();
        }
        Self::order_ends(&mut again, max);
        Self::order_ends(&mut fresh, max);
        let mut order: Vec<(u32, u64)> = Vec::with_capacity(max.min(again.len() + fresh.len()));
        let (mut a_new, mut a_old) = (0, again.len());
        let (mut f_new, mut f_old) = (0, fresh.len());
        let mut a_take_new = true;
        let mut f_take_new = true;
        while order.len() < max && (a_new < a_old || f_new < f_old) {
            if a_new < a_old {
                let item = if a_take_new {
                    let v = again[a_new];
                    a_new += 1;
                    v
                } else {
                    a_old -= 1;
                    again[a_old]
                };
                a_take_new = !a_take_new;
                order.push((item.1, item.2));
            }
            if order.len() < max && f_new < f_old {
                let item = if f_take_new {
                    let v = fresh[f_new];
                    f_new += 1;
                    v
                } else {
                    f_old -= 1;
                    fresh[f_old]
                };
                f_take_new = !f_take_new;
                order.push((item.1, item.2));
            }
        }
        order
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.take_out(index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
            w.away = crate::host::now_ms();
            self.sync_hot(index);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.sync_hot(index);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                self.sync_hot(index);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
            self.sync_hot(index);
        }
    }

    /// Look at the texture again from frame `due`, unless its descriptor
    /// was rewritten during the pass.
    fn recheck(&mut self, index: u32, write: u64, due: u64, checked: TextureRecheck) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = checked;
            self.sync_hot(index);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32, write: u64) -> Option<TextureRecheck> {
        self.slots
            .get(&index)
            .filter(|w| w.write == write && w.checked.fingerprint != 0)
            .map(|w| w.checked)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        let (since, waited, away) = self.kept(index);
        self.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: TextureRecheck::default(), since, waited, away });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    #[cfg(test)]
    fn census(&self, frame: u64) -> [u64; 5] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
        }
        c
    }
}

/// Whether `view` is a DXR acceleration structure SRV (`ViewDimension == 11`).
#[inline(always)]
pub(crate) fn is_rtas_view(view: &View) -> bool {
    matches!(view, View::Shader(_, Some(d)) if d[1] == RTAS_VIEW_DIM)
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(_, Some(d)) if d[1] == 1 || d[1] == RTAS_VIEW_DIM => false,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element and integer kind flags for a buffer view, computed in a
/// single [`view_elements`] decode.
#[cfg(test)]
fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let Some((stride, raw, format)) = view_elements(view) else {
        return (None, 0);
    };
    let s = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let k = match (stride, raw, format) {
        (0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62) => VIEW_INTEGER,
        (0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    };
    (Some(s), k)
}

#[cfg(test)]
fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

const _: () = {
    assert!(std::mem::size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>() == 40);
    assert!(std::mem::size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() == 40);
    assert!(std::mem::offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, Anonymous) == 16);
    assert!(std::mem::offset_of!(D3D12_BUFFER_SRV, FirstElement) == 0);
    assert!(std::mem::offset_of!(D3D12_BUFFER_SRV, StructureByteStride) == 12);
    assert!(std::mem::offset_of!(D3D12_BUFFER_SRV, Flags) == 16);
    assert!(std::mem::offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, Anonymous) == 8);
    assert!(std::mem::offset_of!(D3D12_BUFFER_UAV, FirstElement) == 0);
    assert!(std::mem::offset_of!(D3D12_BUFFER_UAV, StructureByteStride) == 12);
    assert!(std::mem::offset_of!(D3D12_BUFFER_UAV, Flags) == 24);
};

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => (d, *unordered),
        _ => return None,
    };
    let format = crate::resource::pc_format(words[0]);
    if unordered {
        let raw = words[8] & (D3D12_BUFFER_UAV_FLAG_RAW.0 as u32) != 0;
        Some((words[5], raw, format))
    } else {
        let raw = words[8] & (D3D12_BUFFER_SRV_FLAG_RAW.0 as u32) != 0;
        Some((words[7], raw, format))
    }
}

/// Decoded buffer/RTAS metadata for [`HostHeap::note_buffer`], computed in a
/// single pass over view words without building 40-byte D3D12 desc structs or
/// repeating `resource::buffer_bytes` lookups.
enum NoteViewInfo {
    Buffer { stride: u32, kind: u32, address: u64 },
    Rtas(u64),
    Other,
}

fn decode_note_view(view: &View, want_address: bool) -> NoteViewInfo {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    const BUFFER: u32 = 1;
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;

    let (words, unordered, base_src): (&[u32], bool, Result<u64, usize>) = match view {
        View::Shader(_, Some(d)) if d[1] == STRUCTURE => {
            return NoteViewInfo::Rtas(u64::from(d[4]) | (u64::from(d[5]) << 32));
        }
        View::Shader(r, Some(d)) if d[1] == BUFFER => (d, false, Err(*r)),
        View::Unordered(r, _, Some(d)) if d[1] == BUFFER => (d, true, Err(*r)),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            let base = u64::from(d[10]) | (u64::from(d[11]) << 32);
            (d, *unordered, Ok(base))
        }
        _ => return NoteViewInfo::Other,
    };

    let format = crate::resource::pc_format(words[0]);
    let (raw_stride, raw, first_element) = if unordered {
        (
            words[5],
            words[8] & (D3D12_BUFFER_UAV_FLAG_RAW.0 as u32) != 0,
            u64::from(words[2]) | (u64::from(words[3]) << 32),
        )
    } else {
        (
            words[7],
            words[8] & (D3D12_BUFFER_SRV_FLAG_RAW.0 as u32) != 0,
            u64::from(words[4]) | (u64::from(words[5]) << 32),
        )
    };
    let typed_elem = if raw_stride == 0 && !raw {
        crate::resource::element(format).map(|(bytes, _)| bytes)
    } else {
        None
    };
    let stride = if raw_stride > 0 {
        raw_stride
    } else if raw {
        1
    } else {
        typed_elem.unwrap_or(0) as u32
    };
    let kind = match (raw_stride, raw, format) {
        (0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62) => VIEW_INTEGER,
        (0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    };
    let address = if !want_address {
        0
    } else {
        let base = match base_src {
            Ok(b) => Some(b),
            Err(r) => crate::resource::buffer_bytes(r as crate::object::This).map(|(p, _)| p as u64),
        };
        match base {
            Some(base) => {
                if raw_stride > 0 {
                    base + first_element * u64::from(raw_stride)
                } else if raw {
                    base + first_element * 4
                } else if let Some(eb) = typed_elem {
                    base + first_element * eb
                } else if unordered {
                    0
                } else {
                    base
                }
            }
            None => 0,
        }
    };
    NoteViewInfo::Buffer { stride, kind, address }
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). With no raw twin,
/// an untyped structured view also needs that copy to be 16-byte aligned.
/// A typed view of 12-byte elements also needs its own copy when its start
/// is a multiple of 16 but not a multiple of 12.
/// Where in its host copy a buffer view may start: on its element, and a
/// raw view on 16 bytes. The host refuses a raw view whose first byte is
/// not 16-byte aligned in its buffer (`DXGI_ERROR_INVALID_CALL`), where
/// the console takes any dword.
fn copy_alignment(element: u64, raw: bool) -> u64 {
    if raw {
        element.max(u64::from(D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT))
    } else {
        element
    }
}

/// Whether `view` is made as a raw buffer view on the host: constant
/// buffers and buffer views with the raw flag.
#[cfg(test)]
fn view_raw(view: &View) -> bool {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Constant(..) => return true,
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => match desc[..10].try_into() {
            Ok(words) => (*unordered, words),
            Err(_) => return false,
        },
        _ => return false,
    };
    if words[1] != 1 {
        return false;
    }
    if unordered {
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { uav_desc(words).Anonymous.Buffer };
        buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0
    } else {
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { srv_desc(words).Anonymous.Buffer };
        buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0
    }
}

fn off_elements(offset: u64, stride: u32, raw: bool, element: u64, has_raw_twins: bool) -> bool {
    let needs_raw = stride > 0 && stride.is_multiple_of(4) && !has_raw_twins;
    let align = copy_alignment(element, raw || needs_raw);
    if raw || needs_raw {
        !offset.is_multiple_of(align)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        align > 0 && !offset.is_multiple_of(align)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    // Pick the same copy when creating the descriptor and when refreshing it,
    // even if the latter lookup comes before the title creates its view heap.
    if stride > 0 {
        probe_view_limit();
    }
    let has_raw_twins = victory_shader::emit::raw_views() != 0;
    if !off_elements(offset, stride, raw, element, has_raw_twins) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = host
                .next
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .1
                .occupied((index - host.count) as usize);
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.has_twin_slot(index).then(|| host.twin_is_set(index));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        // (hazza) `VICTORY_VIEW_HEAP_BITS=22`: heaps of twice the views where the host takes
        // them, some three million dynamic slots in place of one: the open world asks for more
        // than a million a frame in its busier places, and a draw that does not get its table is
        // not drawn. Shaders are translated for the heap's size, so a change re-translates them.
        let big = std::env::var("VICTORY_VIEW_HEAP_BITS").is_ok_and(|v| v.trim() == "22")
            && fits(if raw_twins() { 4 * RAW_TWINS } else { 2 * UNCAPPED_VIEWS });
        BIG_HEAP.store(big, std::sync::atomic::Ordering::Relaxed);
        let scale = if big { 2 } else { 1 };
        let twins = raw_twins() && fits(2 * scale * RAW_TWINS);
        if twins {
            victory_shader::emit::set_raw_views(scale * RAW_TWINS);
        }
        // (The twins lie past the null slot.)
        let views = if twins {
            scale * RAW_TWINS
        } else if fits(scale * UNCAPPED_VIEWS) {
            scale * UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            raw_twins = twins,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Whether view heaps are of the bigger size (`VICTORY_VIEW_HEAP_BITS=22`, and the host took one).
static BIG_HEAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Permanent null descriptor tail reserved right below `view_heap_limit()`
/// (`[null - NULL_TABLE_SLOTS ..= null]`) so bind-time OOB static `RootType::Table`
/// clamping (`draw.rs`) can redirect out-of-bounds view tables onto a contiguous
/// run of permanently null primary + raw-twin descriptors without risking GPU page
/// faults when shaders elide per-load `VIEW_LIMIT` clamps.
pub(crate) const NULL_TABLE_SLOTS: u32 = 1024;

/// Total tracked slots (`Zone 0+1 mirrored + dynamic`) when `VICTORY_HEAP_COMPACT`
/// compacts `HostHeap` on a `BIG_HEAP` (`VIEW_HEAP_BITS=22`): keeps `~1.74M` dynamic
/// slots (`360,448` Zone 0+1 + `1,736,704` dynamic) while reclaiming `~124 MiB` of
/// Host RAM (`kept` + `made` + `quick` + `copied` + `tabled` + bitsets) without
/// shrinking `VIEW_HEAP_BITS=22` or invalidating `host-pipelines.bin`.
const COMPACT_TOTAL_TRACKED: u32 = 1 << 21;

/// Whether `HostHeap` compacts mirrored Zone 0+1 tracking to the title heap's
/// `mirrored_limit()` (`VICTORY_HEAP_COMPACT=0` disables compaction).
fn heap_compact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_COMPACT").is_none_or(|v| v != "0"))
}

/// Resolves the Zone 0+1 `mirrored_limit()` for an uninitialized view heap of
/// `title_count` slots registered in `super::SHADER_HEAPS`.
fn lookup_mirrored_limit(title_count: u32) -> u32 {
    let Ok(heaps) = super::SHADER_HEAPS.try_read() else {
        return title_count;
    };
    for &(_, _, at) in heaps.iter().rev() {
        // SAFETY: registered heaps stay alive while `SHADER_HEAPS` is locked.
        let heap = unsafe { &*(at as *const super::Heap) };
        if !heap.samplers() && heap.desc.count == title_count && heap.host.get().is_none() {
            return heap.mirrored_limit().min(title_count);
        }
    }
    title_count
}

/// Pure layout calculator for `HostHeap` Zone 0+1 compaction and permanent null
/// tail reservation. Returns `(mirrored_count, dynamic_slots, null_reserve)`.
fn compact_zone01_layout(
    title_count: u32,
    mirrored_limit: u32,
    null: u32,
    big_heap: bool,
    compact_on: bool,
    dynamic_override: Option<u32>,
) -> (u32, u32, u32) {
    let compacted = compact_on && mirrored_limit > 0 && mirrored_limit < title_count;
    let count = if compacted { mirrored_limit } else { title_count };
    if null == 0 {
        return (count, DYNAMIC, 0);
    }
    let null_reserve = NULL_TABLE_SLOTS.min(null / 4);
    let usable_null = null.saturating_sub(null_reserve);
    let extra = if usable_null < PORTABLE_VIEWS.saturating_sub(null_reserve) {
        DYNAMIC
    } else {
        let default_most = if big_heap {
            if compacted {
                COMPACT_TOTAL_TRACKED.saturating_sub(count)
            } else {
                u32::MAX
            }
        } else {
            DYNAMIC << 2
        };
        let most = dynamic_override.unwrap_or(default_most);
        usable_null.saturating_sub(count).min(most).max(DYNAMIC)
    };
    let fitted = if count.saturating_add(extra) <= usable_null {
        count
    } else {
        usable_null.saturating_sub(extra)
    };
    (fitted, extra, null_reserve)
}

/// Optional `VICTORY_DYNAMIC_SLOTS` override (parsed once).
fn dynamic_slots_override() -> Option<u32> {
    static OVERRIDE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        // Sampler heaps always back the full 2,048 hardware limit and reserve
        // slot 2,047 as a permanent null point sampler so `umin(index, 2047)`
        // in `victory-shader` never reads past smaller title sampler heaps.
        const SAMPLERS: u32 = 2048;
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            SAMPLERS - 1
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let title_count = count;
        let mirrored_limit = if sampler {
            count
        } else {
            lookup_mirrored_limit(count)
        };
        let big_heap = BIG_HEAP.load(std::sync::atomic::Ordering::Relaxed);
        let compact_on = !sampler && heap_compact_on();
        let (fitted_count, extra, null_reserve) = if sampler {
            (count.min(SAMPLERS - 1), 0, 0)
        } else {
            compact_zone01_layout(
                title_count,
                mirrored_limit,
                null,
                big_heap,
                compact_on,
                dynamic_slots_override(),
            )
        };
        let (heap, count, size) = if sampler {
            match make(SAMPLERS) {
                Ok(heap) => (heap, fitted_count, SAMPLERS),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if null == 0 {
            match make(fitted_count + extra) {
                Ok(heap) => (heap, fitted_count, fitted_count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            if fitted_count < title_count && mirrored_limit >= title_count {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count = title_count, "host view heap capped at {size}; views past it read a null slot");
            } else if compact_on && fitted_count < title_count {
                tracing::info!(
                    title_count,
                    mirrored_count = fitted_count,
                    dynamic = extra,
                    null_table_slots = null_reserve,
                    heap_size = size,
                    "host view heap compacted to Zone 0+1 (VICTORY_HEAP_COMPACT=1)"
                );
            }
            match make(size) {
                Ok(heap) => (heap, fitted_count, size),
                Err(e) => {
                    tracing::warn!(error = %e, count = title_count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                // The strides, then the views' title addresses
                // (`victory_shader::emit::VIEW_ADDRESSES`).
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_BYTES);
                let (buffer, data) = host
                    .mapped_card_buffer(bytes, false)
                    .or_else(|| host.upload_buffer(bytes))?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let queued = std::sync::Arc::new(Queued::new(if sampler { 0 } else { count }));
        let amd_direct = (!sampler)
            .then(|| {
                let driver = amd_direct_driver()?;
                let last = (size as usize).saturating_sub(1);
                let probes = [
                    0,
                    1.min(last),
                    (count as usize / 2).min(last),
                    (count as usize).min(last),
                    (raw as usize).min(last),
                    last,
                ];
                let (rec_base, sec_base) = amd_linear_bases(cpu, step as usize, &probes)?;
                Some(AmdDirectHeap {
                    rec_base,
                    sec_base,
                    driver,
                })
            })
            .flatten();
        // Strictly opt-in (`VICTORY_GPU_DESC_RELOC=1`, default OFF = 0): single `OnceLock<bool>`
        // fast exit on default runs, gated on `amd_direct.is_some() && !debug_layer_active`.
        let gpu_reloc = if crate::gpu_desc_reloc::enabled()
            && !sampler
            && let Some(amd) = amd_direct
            && !debug_layer_active(&host.device)
        {
            let profile = crate::gpu_desc_reloc::AmdDriverProfile {
                raw_srv_flags: amd.driver.raw_srv_flags,
                raw_4b_ok: amd.driver.raw_4b_ok,
                cbv_flags: amd.driver.cbv_flags,
                null_cbv_rec: amd.driver.null_cbv_rec,
                null_raw_rec: amd.driver.null_raw_rec,
                null_view_rec: amd.driver.null_view_rec,
            };
            match crate::gpu_desc_reloc::d3d12::GpuRelocEngine::new(&host.device, profile) {
                Ok(engine) => {
                    tracing::info!(
                        host_heap_gpu = format_args!("{gpu:#018x}"),
                        raw_base = raw,
                        "GPU descriptor relocator (VICTORY_GPU_DESC_RELOC=1): active on HostHeap"
                    );
                    let entry = std::sync::Arc::new(GpuRelocHeapEntry::new(
                        engine,
                        gpu,
                        amd.rec_base,
                        count + extra,
                        raw,
                        heap.clone(),
                    ));
                    LIVE_GPU_RELOC_HEAPS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&entry));
                    Some(entry)
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "GPU descriptor relocator (VICTORY_GPU_DESC_RELOC=1): init failed, falling back to CPU"
                    );
                    None
                }
            }
        } else {
            None
        };
        let sec_dirty = if amd_direct.is_some() {
            (0..((count + extra) as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        } else {
            Box::new([])
        };
        let twin_count = if raw == 0 { 0 } else { count + extra };
        let twins = (0..(twin_count as usize).div_ceil(64))
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let rt_active = crate::rtas::rt_mode().is_active();
        let (dyn_slots, rtas_bank_base, rtas_bank_len) =
            reserve_rtas_bank(sampler, count, extra, rt_active);
        let rtas_state = (!sampler && rt_active).then(|| {
            let state = std::sync::Arc::new(Mutex::new(RtasHeapState {
                cpu,
                step,
                count,
                rtas_bank_base,
                rtas_bank_len,
                zone01_slots: std::collections::HashMap::new(),
                _heap: heap.clone(),
            }));
            LIVE_RTAS_HEAPS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(std::sync::Arc::downgrade(&state));
            state
        });
        static NEXT_HOST_HEAP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let h = HostHeap {
            id: NEXT_HOST_HEAP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            next_slab_gen: std::sync::atomic::AtomicU64::new(1),
            slab_invalidation_gen: std::sync::atomic::AtomicU64::new(0),
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            heap,
            cpu,
            gpu,
            step,
            title_count,
            count,
            dynamic: dyn_slots,
            sampler,
            amd_direct,
            gpu_reloc,
            sec_dirty,
            raw,
            twin_count,
            twins,
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            away_len: std::sync::atomic::AtomicUsize::new(0),
            kept: (0..count + extra).map(|_| KeptSlot::new()).collect(),
            kept_bits: (0..((count + extra) as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            next: Mutex::new((0, DynamicBits::new(dyn_slots as usize))),
            free: std::sync::atomic::AtomicU32::new(dyn_slots),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            buffers: Slots::new(count as usize),
            rtas_addrs: Slots::new(count as usize),
            rtas_bank_base,
            rtas_bank_len,
            rtas_state,
            changed: Slots::new(count as usize),
            textures: Mutex::new(TextureQueue { queued: queued.clone(), ..Default::default() }),
            queued,
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        if h.rtas_bank_len > 0 && dxr_supported_host() {
            for i in 0..h.rtas_bank_len {
                write_rtas_srv_at(&host.device, 0, h.cpu(h.rtas_bank_base + i));
            }
            tracing::info!(
                base = h.rtas_bank_base,
                slots = h.rtas_bank_len,
                "permanent 64-slot RTAS bank initialized on HostHeap"
            );
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Base slot of the permanent 64-slot RTAS bank (`0` when `RtMode == Off`).
    #[inline]
    pub(crate) fn rtas_bank_base(&self) -> u32 {
        self.rtas_bank_base
    }

    /// Number of permanent RTAS bank slots reserved on this heap (`64` when `RtMode != Off`, `0` when `Off`).
    #[inline]
    pub(crate) fn rtas_bank_len(&self) -> u32 {
        self.rtas_bank_len
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n_usize = n as usize;
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let found = if enough { taken.find_run(cursor, n_usize) } else { None };
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken.set_range(first, n_usize);
        self.free.fetch_sub(n, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n_usize) % end) as u32;
        Some(self.count + first as u32)
    }

    /// Monotonic identity of this host heap (never reused across heap recreations).
    #[inline]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Raw-twin offset base (`0` when `raw_twins` is disabled, else twin slot offset).
    #[inline]
    pub(crate) fn raw_twins_base(&self) -> u32 {
        self.raw
    }

    /// Current free dynamic descriptor slots available in this heap.
    #[inline]
    pub(crate) fn dynamic_free(&self) -> u32 {
        self.free.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Total dynamic descriptor slot capacity in this heap.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn dynamic_cap(&self) -> u32 {
        self.dynamic
    }

    /// Current Zone-2 slab invalidation epoch for this heap.
    #[inline]
    pub(crate) fn slab_invalidation_gen(&self) -> u64 {
        self.slab_invalidation_gen.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bumps the Zone-2 slab invalidation epoch so all TLS caches immediately
    /// discard any cached descriptor tables referencing retired slabs.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn bump_slab_invalidation_gen(&self) -> u64 {
        self.slab_invalidation_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1
    }

    /// Carves a fence-gated [`Zone2Slab`] from this heap's existing dynamic
    /// descriptor range (`0 B` extra VRAM) for per-worker TLS `FrameTableCache`
    /// deduplication, preserving ample headroom so per-list allocations never hit
    /// `no_room`.
    pub(crate) fn alloc_zone2_slab(&self, heap_ptr: usize, min_slots: u32) -> Option<std::sync::Arc<Zone2Slab>> {
        if self.sampler || min_slots == 0 || min_slots > 64 {
            return None;
        }
        let (slab_len, reserve) = if self.dynamic >= 1_500_000 {
            (2048u32, 131_072u32)
        } else if self.dynamic >= 512 * 1024 {
            (2048u32, 65_536u32)
        } else {
            (512u32, 32_768u32)
        };
        if slab_len < min_slots || self.dynamic_free() < reserve.saturating_add(slab_len) {
            return None;
        }
        let base = self.dynamic(slab_len)?;
        let slab_gen = self
            .next_slab_gen
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(std::sync::Arc::new(Zone2Slab {
            host_id: self.id,
            heap_ptr,
            base,
            len: slab_len,
            slab_gen,
            retired: std::sync::atomic::AtomicBool::new(false),
            retire_fence: std::sync::atomic::AtomicU64::new(0),
            last_hit_frame: std::sync::atomic::AtomicU64::new(crate::frame::current()),
            #[cfg(test)]
            test_release: None,
        }))
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let (due, census) = if queue_snapshot_on() {
            let snap = {
                let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                textures.hot.clone()
            };
            TextureQueue::all_due_and_census_from_hot(&snap, frame, max > 0)
        } else {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            TextureQueue::all_due_and_census_from_hot(&textures.hot, frame, max > 0)
        };
        (TextureQueue::in_order(due, max), census)
    }

    /// Snapshots due texture slots along with `(checked, mapped)` metadata
    /// under a single `self.textures` lock so `heap_textures` skips thousands
    /// of per-slot mutex acquisitions.
    pub(crate) fn texture_slots_due_with_meta(
        &self,
        frame: u64,
        max: usize,
    ) -> (Vec<(u32, u64, Option<TextureRecheck>, u64)>, [u64; 5]) {
        let (order, census) = self.texture_slots_due(frame, max);
        if order.is_empty() {
            return (Vec::new(), census);
        }
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let out = order
            .into_iter()
            .map(|(index, write)| {
                let checked = textures.checked(index, write);
                let mapped = textures.mapped(index);
                (index, write, checked, mapped)
            })
            .collect();
        (out, census)
    }

    /// Applies a batch of [`TextureQueueOp`] mutations under a single `self.textures` lock.
    pub(crate) fn apply_texture_ops(&self, ops: &[TextureQueueOp]) {
        if ops.is_empty() {
            return;
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for op in ops {
            match *op {
                TextureQueueOp::Done { index, write, again } => match again {
                    Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
                    None => textures.done(index, write),
                },
                TextureQueueOp::Later { index, write, frame, most } => {
                    textures.later(index, write, frame, most);
                }
                TextureQueueOp::Recheck { index, write, due, checked } => {
                    textures.recheck(index, write, due, checked);
                }
                TextureQueueOp::Held { index, write, due } => {
                    textures.hold(index, write, due);
                }
            }
        }
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.textures.lock().unwrap_or_else(|e| e.into_inner()).writes;
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        let ahead_retry = !AHEAD_REQUEUE.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        (writes, noted(&REMAPPED) || noted(&PAGE_WRITTEN) || ahead_retry)
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.fingerprint != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_since(&self, index: u32) -> Option<(u64, bool, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).since(index)
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date.
    #[cfg(test)]
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).room(frame)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let mut requeued = 0usize;
        {
            let mut pending = AHEAD_REQUEUE.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                let own = std::ptr::from_ref(self) as usize;
                let (mine, rest): (Vec<_>, Vec<_>) = pending.drain(..).partition(|&(h, _, _, _)| h == own);
                *pending = rest;
                drop(pending);
                if !mine.is_empty() {
                    let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                    for (_, index, handle, key) in mine {
                        if key != 0 && record_key(handle) == key && !self.tabled_lately(index, frame) {
                            textures.changed(index, frame, frame);
                            requeued += 1;
                        }
                    }
                }
            }
        }
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return requeued;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len() + requeued
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0)[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.fingerprint != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept_in(index).is_some()
    }

    /// Whether a texture of about `bytes` made for slot `index` would take
    /// the place of the one the slot shows now, no smaller than it, with a
    /// full card ([`HostHeap::texture_slot_made_from`]'s next case): the slot
    /// lets the old one go when the new one shows ([`HostHeap::keep`]), so the
    /// card holds about as much as before. Without it a full card refused the
    /// new texture for good and showed the old one meanwhile (1.12 million
    /// slots "kept showing" in the user's drive of 2026-11-29: roads loading
    /// late or never).
    pub(crate) fn texture_slot_swaps(&self, index: u32, bytes: u64) -> bool {
        bytes > 0 && self.kept_in(index).is_some_and(|old| crate::resource::host_bytes(&old) >= bytes)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        // Under VRAM pressure (`!room_lately`), release already-unmapped textures
        // promptly (500 ms) so dead streamed-out slots do not starve live cutscene textures.
        let wait = if crate::resource::room_lately() { wait } else { wait.min(500) };
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                    self.away_len.store(away.len(), std::sync::atomic::Ordering::Release);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    self.away_len.store(away.len(), std::sync::atomic::Ordering::Release);
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if self.show_later(index, handle) {
            self.flip(list, index, handle, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| match kin(&old, &view) {
                Kin::Same | Kin::Moved | Kin::Sized => kin(&old, &view).kept(keep_shown()),
                kin => crate::resource::room_lately() && kin.kept(keep_shown()),
            });
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64) {
        if !self.show_later(index, handle) {
            return;
        }
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let wait_flights = show_new_later();
        let min_after = if wait_flights { job.begun_before().unwrap_or(0) } else { 0 };
        let late = Some(crate::frame::current());
        let asked = crate::host::now_ms();
        job.then(move || {
            // PR #636: wait for every submission begun by the time the upload
            // completes so no in-flight list reads a descriptor rewritten under it.
            let after = if wait_flights {
                min_after.max(crate::host::submissions().0)
            } else {
                0
            };
            let flip = Flip { after, heap, index, handle, key, late, asked };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
        job.on_fail(move || requeue_ahead(heap, index, handle, key));
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = super::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror_ensure(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, late: Option<u64>) {
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let asked = crate::host::now_ms();
        list.defer_host(move || {
            let after = crate::host::submissions().0;
            let flip = Flip { after, heap, index, handle, key, late, asked };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        let mut flipped = 0;
        let mut requeue: Vec<u32> = Vec::new();
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                TEX_HEALTH[6].fetch_add(1, Relaxed);
                continue;
            };
            // Its memory went meanwhile: re-queue so the texture pass picks it up once mapped again.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    TEX_HEALTH[1].fetch_add(1, Relaxed);
                    requeue.push(f.index);
                    continue;
                }
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                TEX_HEALTH[5].fetch_add(1, Relaxed);
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                crate::texlate::note(
                    if f.late.is_some() { crate::texlate::Kind::New } else { crate::texlate::Kind::Sharper },
                    f.asked,
                );
                if let Some(since) = f.late {
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            } else {
                // `make()` returned `None` (e.g., host copy evicted before flip ran):
                // re-queue immediately instead of stranding the slot on `neutral` / `NULL`.
                TEX_HEALTH[0].fetch_add(1, Relaxed);
                requeue.push(f.index);
            }
        }
        if !requeue.is_empty() {
            let frame = crate::frame::current();
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for slot in requeue {
                textures.changed(slot, frame, frame + 1);
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        if self.away_len.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if away.remove(&index).is_some() {
            self.away_len.store(away.len(), std::sync::atomic::Ordering::Release);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.at(index)),
            None => null_view(self.at(index)),
        }
        self.put(index);
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() && self.queued.may(index) {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.take_out(index) {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        // (A slot is written by one thread at a time.)
        if !(texture && !read_now) && !self.queued.may(index) {
            return;
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// Stamps `n` contiguous title slots starting at `first` as belonging to a
    /// draw's table in `frame`, reading the frame counter once.
    pub(crate) fn slots_tabled(&self, first: u32, n: u32, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let end = (first as usize + n as usize).min(self.tabled.len());
        if let Some(slice) = self.tabled.get(first as usize..end) {
            for stamp in slice {
                if stamp.load(Relaxed) & !TABLED_READ != now {
                    stamp.store(now, Relaxed);
                }
            }
        }
    }

    /// Stamps each bit-selected slot `first + k` (`k in mask`) as belonging to
    /// a draw's table in `frame`, computing the stamp once.
    pub(crate) fn slots_tabled_mask(&self, first: u32, mut mask: u64, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let first = first as usize;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(stamp) = self.tabled.get(first + k)
                && stamp.load(Relaxed) & !TABLED_READ != now
            {
                stamp.store(now, Relaxed);
            }
        }
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(u64::MAX)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `PARTS` parts: every
    /// slot is in the same part each time.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn buffer_slots_of<const PARTS: u32>(&self, part: u32) -> Vec<u32> {
        self.buffers.part::<PARTS>(part)
    }

    /// Calls `f(index)` for each active buffer slot in one of `PARTS` parts without allocating.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn for_each_buffer_slot_of<const PARTS: u32>(&self, part: u32, f: impl FnMut(u32)) {
        self.buffers.for_each_part::<PARTS>(part, f);
    }

    /// Calls `f(index)` for each active buffer slot in one of `N` parts whose
    /// corresponding bit in `skip_bits` is clear, without allocating.
    pub(crate) fn for_each_buffer_slot_of_not_in<const N: usize>(
        &self,
        part: usize,
        skip_bits: &[u64],
        f: impl FnMut(u32),
    ) {
        self.buffers.for_each_part_not_in::<N>(part, skip_bits, f);
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        const BUFFER: u32 = 1;
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let (texture, tex_stat_idx) = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != BUFFER => (true, 0usize),
            Some(View::Shader(_, Some(d))) if d[1] == BUFFER || d[1] == RTAS_VIEW_DIM => (false, usize::MAX),
            Some(View::Shader(r, _))
                if crate::resource::buffer_bytes(*r as crate::object::This).is_none() =>
            {
                (true, 1usize)
            }
            _ => (false, usize::MAX),
        };
        if tex_stat_idx != usize::MAX {
            note_buffer_stat_bump(tex_stat_idx);
        }
        let frame = crate::frame::current();
        if texture || self.queued.may(index) {
            self.queue_texture(index, texture, seen, frame);
        }
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != BUFFER && !self.tabled_lately(index, frame) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let stale = if placed_view.is_none() && !in_spans(index) && spans_quick() {
            note_buffer_stat_bump(2);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            note_buffer_stat_bump(3);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &(slot, _) in &stale {
                textures.remove(slot);
            }
        }
        let strides_data = self
            .strides
            .as_ref()
            .filter(|_| index < victory_shader::emit::SLOT_STRIDES_COUNT)
            .map(|(_, _, data)| *data);
        match view.map_or(NoteViewInfo::Other, |v| decode_note_view(v, strides_data.is_some())) {
            NoteViewInfo::Buffer { stride, kind, address } => {
                if let Some(data) = strides_data {
                    // SAFETY: inside the mapping; shaders read it while we write (a
                    // dword, either value is one the slot had).
                    unsafe { (data as *mut u32).add(index as usize).write_volatile(stride | kind) };
                    write_view_address_raw(data, index, address);
                }
                self.buffers.put(index);
                if self.rtas_addrs.remove(index)
                    && let Some(ref rs) = self.rtas_state
                {
                    rs.lock().unwrap_or_else(|e| e.into_inner()).zone01_slots.remove(&index);
                }
                self.changed.put(index);
            }
            NoteViewInfo::Rtas(addr) => {
                if let Some(data) = strides_data {
                    // SAFETY: inside the mapping; clears stale buffer stride and records RTAS address.
                    unsafe { (data as *mut u32).add(index as usize).write_volatile(0) };
                    write_view_address_raw(data, index, addr);
                }
                self.rtas_addrs.put(index);
                if let Some(ref rs) = self.rtas_state {
                    rs.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .zone01_slots
                        .insert(index, addr);
                }
                if self.buffers.remove(index) {
                    self.changed.put(index);
                }
            }
            NoteViewInfo::Other => {
                let was_buf = self.buffers.remove(index);
                let was_rtas = self.rtas_addrs.remove(index);
                if was_rtas
                    && let Some(ref rs) = self.rtas_state
                {
                    rs.lock().unwrap_or_else(|e| e.into_inner()).zone01_slots.remove(&index);
                }
                if was_buf || was_rtas {
                    if let Some(data) = strides_data {
                        // SAFETY: inside the mapping; clears stale buffer/RTAS stride and address.
                        unsafe { (data as *mut u32).add(index as usize).write_volatile(0) };
                        write_view_address_raw(data, index, 0);
                    }
                    if was_buf {
                        self.changed.put(index);
                    }
                }
            }
        }
        stale
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    #[allow(dead_code)]
    /// Drops any `kept` COM refs still sitting in a released dynamic range
    /// `[first, first + n)` before returning those slots to the free ring.
    /// Fast path checks `kept_bits` word-by-word (0 cost when all bits are 0).
    fn clear_dynamic_kept(&self, first: u32, n: u32) {
        let end = (first + n).min(self.count + self.dynamic);
        let mut s = first;
        while s < end {
            let wi = (s as usize) >> 6;
            let bit_off = (s & 63) as u32;
            let chunk = (64 - bit_off).min(end - s);
            let mask = if chunk == 64 {
                u64::MAX
            } else {
                ((1u64 << chunk) - 1) << bit_off
            };
            let mut active = self
                .kept_bits
                .get(wi)
                .map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed))
                & mask;
            while active != 0 {
                let b = active.trailing_zeros();
                active &= active - 1;
                self.keep_ref(((wi << 6) as u32) + b, None);
            }
            s += chunk;
        }
    }

    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        self.clear_dynamic_kept(first, n);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if (at as usize) < end {
            let given = guard.1.clear_range(at as usize, end);
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Gives back a batch of `(first, n)` dynamic slot ranges under a single
    /// `self.next` lock acquisition.
    pub(crate) fn release_batch(&self, ranges: &[(u32, u32)]) {
        if ranges.is_empty() {
            return;
        }
        for &(first, n) in ranges {
            if first >= self.count {
                self.clear_dynamic_kept(first, n);
            }
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let mut given_total = 0u32;
        for &(first, n) in ranges {
            let Some(at) = first.checked_sub(self.count) else {
                continue;
            };
            let end = (at + n).min(self.dynamic) as usize;
            if (at as usize) < end {
                given_total = given_total.saturating_add(guard.1.clear_range(at as usize, end));
            }
        }
        if given_total > 0 {
            self.free.fetch_add(given_total, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Unmakes and unpins any title descriptor slot (`0..self.count`) currently
    /// pinning one of the raw `ID3D12Resource` pointers in `targets`.
    ///
    /// Safe against GPU page faults (TDR): writes a valid null descriptor first
    /// (batched via `amd_direct` when active) and retires the old COM reference
    /// through `host::retire_resource` so it stays alive until all in-flight GPU
    /// submissions finish. Breaks the refcount deadlock that otherwise pins dead
    /// textures in 64 MiB `pool_tex` blocks (`0 blocks returned`) and dead `LOOSE`
    /// shadow windows forever.
    pub(crate) fn unpin_resources(
        &self,
        targets: &std::collections::HashSet<usize, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    ) -> usize {
        if self.sampler || targets.is_empty() {
            return 0;
        }
        let mut batch = CopyBatch::new();
        let mut unpinned = 0usize;
        let max_words = (self.count as usize).div_ceil(64).min(self.kept_bits.len());
        for wi in 0..max_words {
            let mut bits = self.kept_bits[wi].load(std::sync::atomic::Ordering::Acquire);
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                let slot = ((wi << 6) as u32) + b;
                if slot >= self.count {
                    break;
                }
                let raw = self.kept[slot as usize]
                    .ptr
                    .load(std::sync::atomic::Ordering::Relaxed)
                    & !KeptSlot::LOCK_BIT;
                if raw == 0 || !targets.contains(&raw) {
                    continue;
                }
                let Some(_made) = self.made.try_lock(slot) else {
                    continue;
                };
                let cur_raw = self.kept[slot as usize]
                    .ptr
                    .load(std::sync::atomic::Ordering::Acquire)
                    & !KeptSlot::LOCK_BIT;
                if cur_raw != raw {
                    continue;
                }
                self.quick_is(slot, 0);
                self.made.set(slot, 0);
                self.make_null_into(slot, &mut batch, true, true);
                unpinned += 1;
            }
        }
        if unpinned > 0 {
            self.flush_copy_batch(&mut batch);
            #[cfg(target_arch = "x86_64")]
            // SAFETY: SSE (`sfence`) is baseline on x86_64; flushes WC null writes.
            unsafe {
                std::arch::x86_64::_mm_sfence();
            }
        }
        unpinned
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let kept = make_twinned(view, self.at(index), self.twin(index));
        if kept.is_none() {
            null_for(view, self.at(index));
        }
        self.put(index);
        self.twin_made(index, kept.is_some() && twinned(view));
        self.keep(index, kept.flatten());
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). Appends the copy operations to `batch` so an entire
    /// table flushes in 1–2 `CopyDescriptors` COM calls instead of `2 * n`.
    /// Single-probe fast path on `ListViews::made` hits; also returns `Some(View)`
    /// when the caller still needs `readable()` for this slot, avoiding a second
    /// TLS borrow and HashMap lookup (`listed_view`).
    /// Borrows this thread's `ListViews` cache ONCE for an entire dynamic
    /// descriptor table (`for k in 0..n`), hoisting TLS borrow, `buffers_removed`
    /// and `LIST_VIEWS_DRAIN_EPOCH` checks out of the inner slot loop and
    /// enabling O(1) index-based `note_listed_at` / `cbv_shadow_at` updates.
    pub(crate) fn with_list_views<R>(
        &self,
        recording: u64,
        batch: &mut CopyBatch,
        f: impl FnOnce(&mut ListViewsSession<'_>, &mut CopyBatch) -> R,
    ) -> Option<R> {
        if self.sampler {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            let cur_sg = crate::shadow::buffers_removed();
            let cur_fg = super::forget_gen();
            let cur_drain = LIST_VIEWS_DRAIN_EPOCH.load(std::sync::atomic::Ordering::Acquire);
            let cur_eph_drain = EPHEMERAL_VIEWS_DRAIN_EPOCH.load(std::sync::atomic::Ordering::Acquire);
            let keep_across = list_views_frame();
            let must_clear = if keep_across {
                views.drain_epoch != cur_drain
            } else {
                views.recording != recording
            };
            if must_clear {
                batch.flush(self);
                // Always retire old `ListViews` COM refs through `host::retire`
                // so dynamic slots never need per-slot `HostHeap::keep_ref`
                // spinlocks or COM AddRef/Release churn.
                views.clear_preserving_capacity(cur_sg, cur_drain, true);
                views.ephemeral_drain_epoch = cur_eph_drain;
                LIST_VIEWS_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                if views.ephemeral_drain_epoch != cur_eph_drain {
                    views.ephemeral_drain_epoch = cur_eph_drain;
                    if !views.ephemeral_keys.is_empty() {
                        batch.flush(self);
                        views.wrap_ephemeral_ring();
                    }
                }
                if views.shadow_gen != cur_sg {
                    views.shadow_gen = cur_sg;
                }
            }
            views.recording = recording;
            let mut session = ListViewsSession {
                views,
                recording,
                cur_sg,
                cur_fg,
                cur_drain,
                keep_across,
            };
            Some(f(&mut session, batch))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_listed_in_session(
        &self,
        session: &mut ListViewsSession<'_>,
        list: &crate::host::HostList,
        words: [u32; 3],
        index: u32,
        epoch: u64,
        tested_depth: usize,
        compute: bool,
        kind_override: Option<victory_shader::native::ResourceType>,
        is_selected: bool,
        keep_in_heap: bool,
        table_sec_dirty: bool,
        table_twins_dirty: bool,
        batch: &mut CopyBatch,
    ) -> Option<(usize, Listed, Option<ReadTarget>)> {
        let views = &mut *session.views;
        let recording = session.recording;
        let cur_sg = session.cur_sg;
        let cur_fg = session.cur_fg;
        let cur_drain = session.cur_drain;
        let keep_across = session.keep_across;
        let key = ListViews::key(words);
        let is_inline = (words[2] >> super::KIND_SHIFT) != 0;
        let (v_start, v_step) = (views.start, views.step);
        let slot_handle = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: v_start + at as usize * v_step,
        };
        let twins = self.has_twin_slot(index);
        // Single lookup: validate `is_view_live` (table entries only; inline views never die on
        // `forget_gen`) and `has_removed_shadow` ONLY when epochs advanced.
        let hit_idx = views.lookup(key).and_then(|idx| {
            let i = idx as usize;
            let entry = &mut views.entries[i];
            if !is_inline && entry.checked_fg != cur_fg {
                if !super::is_view_live(words[1], words[2]) {
                    views.remove_entry(key);
                    return None;
                }
                views.entries[i].checked_fg = cur_fg;
            }
            if views.entries[i].checked_sg != cur_sg {
                if views.entries[i].has_removed_shadow() {
                    views.remove_entry(key);
                    return None;
                }
                views.entries[i].checked_sg = cur_sg;
            }
            if views.entries[i].listed.texture {
                let cur_te = texture_view_epoch();
                if views.entries[i].tex_epoch != cur_te {
                    // Evict stale texture entries cleanly instead of mutating in place so
                    // `remove_entry` retires `kept` via `retire_resource`, clears `tex_content`,
                    // and the miss path rebuilds the SRV, refreshes `read_target`, and resets
                    // `listed.ready` (preventing dangling `Resource*` UAF and skipped uploads).
                    batch.flush(self);
                    if views.tex_content_epoch != cur_te {
                        views.tex_content.clear();
                        views.tex_content_epoch = cur_te;
                    }
                    views.remove_entry_tex_stale(key);
                    return None;
                }
            }
            if views.entries[i].listed.rtas
                && views.entries[i].tlas_epoch != crate::rtas::tlas_view_epoch()
            {
                // TLAS GPUVA rotated to a new sub-heap slice (old slice may be
                // retired/overwritten): evict this RTAS SRV without bumping
                // `LIST_VIEWS_LOCAL_GEN` (`has_rtas` tables are excluded from
                // `FrameTableCache` and gated in `FreshTable`).
                batch.flush(self);
                views.remove_entry_inner(key, false);
                return None;
            }
            Some(idx)
        });
        let made_idx: usize = if let Some(idx) = hit_idx {
            views.bump_hit();
            let i = idx as usize;
            let existing = &mut views.entries[i];
            if existing.listed_recording != recording {
                existing.listed_recording = recording;
                existing.listed.ready = (0, 0, false);
                existing.listed.tabled = None;
            }
            i
        } else {
            views.bump_miss();
            // Fast path for inline constant views (~31k misses/frame): decode
            // directly from `words` without `is_view_live`, `texture_view_epoch`,
            // `view_at`, or constructing a 120-byte `View` enum.
            let inline_cbv = super::inline_constant(words);
            let cbv_or_view = if let Some((address, size)) = inline_cbv {
                Ok((address, size))
            } else {
                if !is_inline && !super::is_view_live(words[1], words[2]) {
                    return None;
                }
                match super::view_at(words[1], words[2])? {
                    View::Constant(address, size) => Ok((address, size)),
                    other => Err(other),
                }
            };
            match cbv_or_view {
                Ok((address, size)) => {
                if !crate::port_cbv::on() {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PORT_OFF);
                    return None;
                }
                if !crate::port_cbv::in_place_on() {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PLACE_OFF);
                    return None;
                }
                if !twins {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NO_TWINS);
                    return None;
                }
                let smode = crate::port_cbv::shadow_mode();
                let cur_b_gen = crate::shadow::buffers_changed();
                let shadow = match views.lookup_recent_shadow(address, u64::from(size), cur_b_gen, cur_sg as u32) {
                    Some(hit) => views.fast_shadow_arc(hit).clone(),
                    None => {
                        let Some(s) = crate::shadow::find(address, u64::from(size)) else {
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_FIND_NONE);
                            return None;
                        };
                        views.remember_recent_shadow(&s, address, cur_sg as u32);
                        s
                    }
                };
                let direct_kind = if shadow.in_place() {
                    1u8
                } else if shadow.cbv_shadow_ok(smode, address, u64::from(size)) {
                    2u8
                } else {
                    if smode == 0 {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NOT_INPLACE_SM0);
                    } else if shadow.is_gpu_written_in(address, u64::from(size)) {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_GPU_WRITTEN);
                    } else if !shadow.carded() {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NOT_CARDED);
                    } else {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_WRITES_PENDING);
                    }
                    return None;
                };
                let offset = shadow.offset(address);
                let width = shadow.width();
                if offset >= width || !crate::port_cbv::raw_ok(offset) {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_UNALIGNED);
                    return None;
                }
                let bytes = u64::from(constant_bytes(size)).min(width - offset) & !3;
                if bytes == 0 {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_UNALIGNED);
                    return None;
                }
                if views.next_ephemeral + 2 > ListViews::SLOTS {
                    if keep_across {
                        batch.flush(self);
                        views.wrap_ephemeral_ring();
                    } else {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_LISTVIEWS_FULL);
                        return None;
                    }
                }
                let host = host()?;
                let at = views.next_ephemeral;
                let gpu = shadow.gpu(address);
                let cbv_size = if gpu.is_multiple_of(256) {
                    constant_bytes(size).min(((width - offset) & !255) as u32)
                } else {
                    0
                };
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: offset / 4,
                            NumElements: (bytes / 4) as u32,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                // SAFETY: slots in this thread's ListViews ephemeral ring; live shadow buffer.
                // When `cbv_size == 0` (~94% of 16-byte-aligned constant buffers),
                // reuse the permanent null CBV at slot 0 instead of issuing a
                // `CreateConstantBufferView(null)` COM call and consuming 2 slots.
                let (main_at, twin_at) = if cbv_size > 0 {
                    crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_CBV);
                    crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_SRV);
                    unsafe {
                        let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                            BufferLocation: gpu,
                            SizeInBytes: cbv_size,
                        };
                        host.device.CreateConstantBufferView(Some(&cbv), slot_handle(at));
                        host.device.CreateShaderResourceView(&shadow.buffer, Some(&raw), slot_handle(at + 1));
                    }
                    views.next_ephemeral = at + 2;
                    (at, at + 1)
                } else {
                    crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_SRV);
                    unsafe {
                        host.device.CreateShaderResourceView(&shadow.buffer, Some(&raw), slot_handle(at));
                    }
                    views.next_ephemeral = at + 1;
                    (0, at)
                };
                let kept = Some(shadow.buffer.clone());
                let listed = Listed {
                    kind: Some(victory_shader::native::ResourceType::Cbv),
                    texture: false,
                    rtas: false,
                    ready_compute: false,
                    cbv_direct: direct_kind,
                    cbv_size: size,
                    ready: (0, 0, false),
                    tabled: None,
                };
                let idx = views.alloc_entry(ListView {
                    view: None,
                    main_at,
                    twin_at,
                    twin: true,
                    has_sec: false,
                    kept,
                    shadows: [Some(shadow.clone()), None],
                    cbv_shadow: (direct_kind == 2).then_some((shadow, address, size)),
                    read_target: ReadTarget::None,
                    listed,
                    listed_recording: recording,
                    tex_epoch: 0,
                    tlas_epoch: 0,
                    checked_sg: cur_sg,
                    checked_fg: cur_fg,
                });
                views.insert(key, idx);
                views.ephemeral_keys.push(key);
                idx as usize
            }
            Err(view) => {
                // `View::Placed` buffer descriptors (ring-buffer instance/vertex/culling SRVs
                // and UAVs) change address every frame (~15k/frame): route them into the upper
                // ephemeral ring so they wrap independently without wiping warm textures/objects.
                let is_ephemeral_placed = matches!(&view, View::Placed(_, resource, _) if resource[0] == 1);
                let cur_te = if is_ephemeral_placed { 0 } else { texture_view_epoch() };
                let cur_tlas_epoch = if is_rtas_view(&view) {
                    crate::rtas::tlas_view_epoch()
                } else {
                    0
                };
                if is_ephemeral_placed {
                    if views.next_ephemeral + 2 > ListViews::SLOTS {
                        if keep_across {
                            batch.flush(self);
                            views.wrap_ephemeral_ring();
                        } else {
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_LISTVIEWS_FULL);
                            return None;
                        }
                    }
                } else if views.next_slot + 2 > ListViews::EPHEMERAL_BASE {
                    if keep_across {
                        batch.flush(self);
                        views.clear_preserving_capacity(cur_sg, cur_drain, true);
                        LIST_VIEWS_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_LISTVIEWS_FULL);
                        return None;
                    }
                }
                let at = if is_ephemeral_placed { views.next_ephemeral } else { views.next_slot };
                let twin = twinned(&view);
                let (main_at, twin_at, kept, shadows, resolved_rt) = match &view {
                    View::Shader(resource, d) => {
                        if let Some(d_words) = d
                            && d_words[1] == RTAS_VIEW_DIM
                            && dxr_supported_host()
                            && let Some(host) = host()
                        {
                            let xbox_va = u64::from(d_words[4]) | (u64::from(d_words[5]) << 32);
                            let pc_gpuva = if crate::rtas::rt_mode().uses_dxr() {
                                crate::rtas::lookup_pc_tlas_gpuva(xbox_va)
                            } else {
                                0
                            };
                            write_rtas_srv_at(&host.device, pc_gpuva, slot_handle(at));
                            views.next_slot = at + 1;
                            (at, at, None, [None, None], Some(ReadTarget::None))
                        } else {
                        let res = *resource as crate::object::This;
                        if let Some(copy) = crate::resource::host_copy(res) {
                            let (entry_at, kept) =
                                texture_srv_in_views(res, &copy, d, cur_te, views, &slot_handle)?;
                            (
                                entry_at,
                                entry_at,
                                kept,
                                [None, None],
                                Some(ReadTarget::TextureSrv {
                                    resource: *resource,
                                    first_mip: 0,
                                }),
                            )
                        } else if let (Some((data, len)), Some(d)) = (crate::resource::buffer_bytes(res), d) {
                            let cur_b_gen = crate::shadow::buffers_changed();
                            let pre_shadow = views
                                .lookup_recent_shadow(data as u64, len, cur_b_gen, cur_sg as u32)
                                .map(|hit| views.fast_shadow_arc(hit).clone());
                            let (entry_at, twin_same, kept, shadows, rt) = buffer_srv_in_views(
                                data as u64,
                                len,
                                d,
                                at,
                                &slot_handle,
                                views.amd_direct,
                                pre_shadow,
                                Some((views, cur_sg as u32)),
                            )?;
                            views.next_slot = entry_at + if twin_same { 1 } else { 2 };
                            (entry_at, if twin_same { entry_at } else { entry_at + 1 }, kept, shadows, rt)
                        } else {
                            return None;
                        }
                        }
                    }
                    View::Placed(false, resource, d) => {
                        if resource[0] == 1 {
                            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                            if len == 0 {
                                return None;
                            }
                            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                            let words10: &[u32; 10] = d[..10].try_into().unwrap_or(&[0; 10]);
                            let cur_b_gen = crate::shadow::buffers_changed();
                            let pre_shadow = views
                                .lookup_recent_shadow(address, len, cur_b_gen, cur_sg as u32)
                                .map(|hit| views.fast_shadow_arc(hit).clone());
                            let (entry_at, twin_same, kept, shadows, rt) = buffer_srv_in_views(
                                address,
                                len,
                                words10,
                                at,
                                &slot_handle,
                                views.amd_direct,
                                pre_shadow,
                                Some((views, cur_sg as u32)),
                            )?;
                            views.next_ephemeral = entry_at + if twin_same { 1 } else { 2 };
                            (entry_at, if twin_same { entry_at } else { entry_at + 1 }, kept, shadows, rt)
                        } else if let Some(View::Shader(tex_res, tex_d)) = placed_texture(&view) {
                            let res = tex_res as crate::object::This;
                            let copy = crate::resource::host_copy(res)?;
                            let (entry_at, kept) =
                                texture_srv_in_views(res, &copy, &tex_d, cur_te, views, &slot_handle)?;
                            let first_mip = tex_d.as_ref().map_or(0, |td| crate::resource::first_mip(td));
                            (
                                entry_at,
                                entry_at,
                                kept,
                                [None, None],
                                Some(ReadTarget::TextureSrv {
                                    resource: tex_res,
                                    first_mip,
                                }),
                            )
                        } else {
                            let (kept, shadows) = make_twinned_with_shadows(
                                &view,
                                slot_handle(at),
                                twin.then(|| slot_handle(at + 1)),
                            )?;
                            views.next_slot = at + if twin { 2 } else { 1 };
                            (at, if twin { at + 1 } else { at }, kept, shadows, None)
                        }
                    }
                    _ => {
                        let (kept, shadows) = make_twinned_with_shadows(
                            &view,
                            slot_handle(at),
                            twin.then(|| slot_handle(at + 1)),
                        )?;
                        let step = if twin { 2 } else { 1 };
                        if is_ephemeral_placed {
                            views.next_ephemeral = at + step;
                        } else {
                            views.next_slot = at + step;
                        }
                        (at, if twin { at + 1 } else { at }, kept, shadows, None)
                    }
                };
                let listed = Listed {
                    kind: crate::draw::view_kind(&view),
                    texture: is_texture_view(&view),
                    rtas: is_rtas_view(&view),
                    ready_compute: false,
                    cbv_direct: 0,
                    cbv_size: 0,
                    ready: (0, 0, false),
                    tabled: None,
                };
                let read_target = resolved_rt.unwrap_or_else(|| resolve_read_target(&view));
                let mut shadows = shadows;
                if shadows[0].is_none()
                    && let ReadTarget::Buffer { ref shadow, .. } = read_target
                {
                    shadows[0] = Some(shadow.clone());
                }
                let has_sec = listed.texture
                    && views.amd_direct.is_some_and(|(_, lv_sec, _)| {
                        // SAFETY: `main_at < ListViews::SLOTS`, verified linear `lv_sec`.
                        unsafe { !is_zero_32(lv_sec + main_at as usize * 32) }
                    });
                let idx = views.alloc_entry(ListView {
                    view: listed.texture.then_some(view),
                    main_at,
                    twin_at,
                    twin,
                    has_sec,
                    kept,
                    shadows,
                    cbv_shadow: None,
                    read_target,
                    listed,
                    listed_recording: recording,
                    tex_epoch: cur_te,
                    tlas_epoch: cur_tlas_epoch,
                    checked_sg: cur_sg,
                    checked_fg: cur_fg,
                });
                views.insert(key, idx);
                if is_ephemeral_placed {
                    views.ephemeral_keys.push(key);
                }
                idx as usize
            }
            }
        };
            let made = &mut views.entries[made_idx];
            // In shadow_mode == 2, if this cached CBV range later acquired GPU
            // writes, fall back to the normal CBV path for this draw.
            if made.listed.cbv_direct == 2
                && crate::port_cbv::shadow_mode() == 2
                && made
                    .cbv_shadow
                    .as_ref()
                    .is_some_and(|(s, addr, sz)| s.is_gpu_written_in(*addr, u64::from(*sz)))
            {
                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_LISTED_RECHECK);
                return None;
            }
            if let (Some(amd), Some((lv_rec, lv_sec, _))) = (self.amd_direct, views.amd_direct) {
                batch.push_amd_main_from(self, index, lv_rec + made.main_at as usize * 32);
                if made.has_sec {
                    self.write_main_sec(amd, index, lv_sec + made.main_at as usize * 32);
                } else if table_sec_dirty {
                    self.clear_sec_if_dirty(amd, index);
                }
                if made.twin && twins {
                    batch.push_amd_twin_from(self, self.raw + index, lv_rec + made.twin_at as usize * 32);
                    batch.push_twin_set(self, index);
                } else {
                    self.clear_twin_into(index, batch, table_twins_dirty);
                }
            } else {
                batch.push_main(self, index, slot_handle(made.main_at));
                if made.twin && twins {
                    batch.push_twin(self, self.raw + index, slot_handle(made.twin_at));
                    batch.push_twin_set(self, index);
                } else {
                    self.clear_twin_into(index, batch, table_twins_dirty);
                }
            }
            // Dynamic slots (`index >= self.count`) owned by this list already
            // have their `kept` COM refs held by `ListViews` (and retired via
            // `host::retire` on wrap/clear/remove), so skip per-slot `KeptSlot`
            // spinlock + COM AddRef/Release unless sharing across lists.
            if keep_in_heap || index < self.count {
                self.keep_ref(index, made.kept.as_ref());
            }
            let effective_kind = kind_override.or_else(|| is_selected.then_some(()).and(made.listed.kind));
            let need_read = made.listed.cbv_direct == 0
                && effective_kind.is_some_and(|k| {
                    !(k == victory_shader::native::ResourceType::Srv
                        && made.listed.ready.0 == epoch
                        && made.listed.ready.1 == tested_depth
                        && made.listed.ready_compute == compute)
                });
            let read_target = if need_read {
                // Zero-clone fast path for buffer SRVs: refresh/pin `&shadow` directly
                // here instead of cloning `Arc<Shadow>` into `draw.rs` only to drop it.
                if effective_kind == Some(victory_shader::native::ResourceType::Srv) {
                    match made.read_target {
                        ReadTarget::Buffer { ref shadow, address, len } => {
                            shadow.refresh(list, address, len);
                            made.listed.ready = (epoch, tested_depth, false);
                            made.listed.ready_compute = compute;
                            None
                        }
                        ReadTarget::None => {
                            made.listed.ready = (epoch, tested_depth, false);
                            made.listed.ready_compute = compute;
                            None
                        }
                        _ => Some(made.read_target.clone()),
                    }
                } else {
                    Some(made.read_target.clone())
                }
            } else {
                None
            };
            Some((made_idx, made.listed, read_target))
    }

    /// Flushes any pending batched descriptor copies for a dynamic table.
    pub(crate) fn flush_copy_batch(&self, batch: &mut CopyBatch) {
        batch.flush(self);
    }

    /// Copies a slice of `(dst_slot, src_handle)` entries in sorted `dst_slot`
    /// order using coalesced `CopyDescriptors` calls (1 COM call per contiguous
    /// destination run).
    fn copy_runs(&self, entries: &[(u32, D3D12_CPU_DESCRIPTOR_HANDLE)]) {
        if entries.is_empty() {
            return;
        }
        let Some(host) = host() else { return };
        #[cfg(feature = "diagnostics")]
        if !self.written.is_empty() {
            let now = crate::host::coarse_ms() as u32;
            for &(to, _) in entries {
                if let Some(written) = self.written.get(to as usize) {
                    written.store(now, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let mut i = 0;
        while i < entries.len() {
            let dst0 = entries[i].0;
            let mut end = i + 1;
            while end < entries.len() && entries[end].0 == dst0 + (end - i) as u32 {
                end += 1;
            }
            let run_len = end - i;
            if run_len == 1 {
                crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC_SIMPLE);
                // SAFETY: a slot of our heap, and one of this thread's ListViews heap.
                unsafe {
                    host.device.CopyDescriptorsSimple(
                        1,
                        self.cpu(dst0),
                        entries[i].1,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            } else {
                crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC);
                let mut srcs = [const { std::mem::MaybeUninit::<D3D12_CPU_DESCRIPTOR_HANDLE>::uninit() }; CopyBatch::CAP];
                for (k, &(_, src)) in entries[i..end].iter().enumerate() {
                    srcs[k].write(src);
                }
                let dst_start = self.cpu(dst0);
                let dst_size = run_len as u32;
                // SAFETY: contiguous destination slots in our heap and `run_len`
                // initialized source handles in `srcs[..run_len]`.
                unsafe {
                    host.device.CopyDescriptors(
                        1,
                        &dst_start,
                        Some(&dst_size),
                        dst_size,
                        srcs.as_ptr().cast(),
                        None,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }
            i = end;
        }
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else if let Some(amd) = self.amd_direct {
            // SAFETY: `index < count + dynamic`, verified linear `amd.rec_base`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    amd.driver.null_view_rec.as_ptr(),
                    (amd.rec_base + index as usize * 32) as *mut u8,
                    32,
                );
            }
            self.clear_sec_if_dirty(amd, index);
        } else {
            null_view(self.at(index));
            self.put(index);
        }
        self.clear_twin(index);
        self.keep_ref(index, None);
    }

    /// Batched [`make_null`] for dynamic tables: stages 32B descriptor in
    /// `CopyBatch` for contiguous WC-coalesced GPU-BAR flush when `amd_direct`
    /// is active, else coalesces into `CopyDescriptors`.
    pub(crate) fn make_null_into(
        &self,
        index: u32,
        batch: &mut CopyBatch,
        keep_in_heap: bool,
        table_twins_dirty: bool,
    ) {
        if let Some(amd) = self.amd_direct {
            batch.push_amd_main_bytes(self, index, amd.driver.null_view_rec);
            self.clear_sec_if_dirty(amd, index);
            self.clear_twin_into(index, batch, table_twins_dirty);
            if keep_in_heap || index < self.count {
                self.keep_ref(index, None);
            }
            return;
        }
        if !self.sampler
            && let Some(src) = staged_null_handle(3)
        {
            batch.push_main(self, index, src);
            self.clear_twin_into(index, batch, table_twins_dirty);
            if keep_in_heap || index < self.count {
                self.keep_ref(index, None);
            }
            return;
        }
        self.make_null(index);
    }

    #[inline]
    fn mark_sec_dirty(&self, index: u32) {
        let word_idx = (index as usize) >> 6;
        if let Some(w) = self.sec_dirty.get(word_idx) {
            let bit = 1u64 << (index & 63);
            if w.load(std::sync::atomic::Ordering::Relaxed) & bit == 0 {
                w.fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn clear_sec_if_dirty(&self, amd: AmdDirectHeap, index: u32) {
        let word_idx = (index as usize) >> 6;
        if let Some(w) = self.sec_dirty.get(word_idx) {
            let bit = 1u64 << (index & 63);
            if w.load(std::sync::atomic::Ordering::Relaxed) & bit != 0 {
                // SAFETY: `index < count + dynamic`, verified linear `amd.sec_base`.
                unsafe { zero_amd_32(amd.sec_base + index as usize * 32) };
                w.fetch_and(!bit, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub(crate) fn any_sec_dirty(&self, first: u32, count: u32) -> bool {
        if count == 0 || self.sec_dirty.is_empty() {
            return false;
        }
        let end = (first as usize).saturating_add(count as usize).min(self.sec_dirty.len() * 64);
        let mut s = first as usize;
        while s < end {
            let wi = s >> 6;
            let bit_off = s & 63;
            let chunk = (64 - bit_off).min(end - s);
            let mask = if chunk == 64 { u64::MAX } else { ((1u64 << chunk) - 1) << bit_off };
            if self.sec_dirty[wi].load(std::sync::atomic::Ordering::Relaxed) & mask != 0 {
                return true;
            }
            s += chunk;
        }
        false
    }

    #[inline]
    pub(crate) fn any_twin_set(&self, first: u32, count: u32) -> bool {
        let count = count.min(self.twin_count.saturating_sub(first));
        if count == 0 || self.twins.is_empty() {
            return false;
        }
        let end = (first as usize).saturating_add(count as usize).min(self.twins.len() * 64);
        let mut s = first as usize;
        while s < end {
            let wi = s >> 6;
            let bit_off = s & 63;
            let chunk = (64 - bit_off).min(end - s);
            let mask = if chunk == 64 { u64::MAX } else { ((1u64 << chunk) - 1) << bit_off };
            if self.twins[wi].load(std::sync::atomic::Ordering::Relaxed) & mask != 0 {
                return true;
            }
            s += chunk;
        }
        false
    }

    #[inline]
    fn write_main_sec(&self, amd: AmdDirectHeap, index: u32, src_sec: usize) {
        // SAFETY: verified linear `amd.sec_base` and valid 32B `src_sec`.
        unsafe {
            std::ptr::copy_nonoverlapping(src_sec as *const u8, (amd.sec_base + index as usize * 32) as *mut u8, 32);
        }
        self.mark_sec_dirty(index);
    }

    /// True when startup-verified AMD direct GPU-BAR descriptor writes are active.
    #[inline(always)]
    pub(crate) fn has_amd_direct(&self) -> bool {
        self.amd_direct.is_some()
    }

    /// True when opt-in GPU descriptor relocation (`VICTORY_GPU_DESC_RELOC=1 &&
    /// amd_direct.is_some() && !debug_layer_active`) is active on this heap.
    /// Default (`VICTORY_GPU_DESC_RELOC=0`) exits on a single `OnceLock<bool>` load.
    #[inline(always)]
    #[allow(dead_code)]
    pub fn gpu_reloc_active(&self) -> bool {
        crate::gpu_desc_reloc::enabled() && self.gpu_reloc.is_some()
    }

    /// Registers an Xbox VA -> PC GPUVA arena mapping in this heap's GPU page table.
    #[inline]
    #[allow(dead_code)]
    pub fn gpu_reloc_map_region(&self, xbox_va: u64, pc_gpuva: u64, size_bytes: u64, flags: u32) -> bool {
        if !crate::gpu_desc_reloc::enabled() {
            return false;
        }
        let ok = self
            .gpu_reloc
            .as_ref()
            .is_some_and(|e| e.engine.map_region(xbox_va, pc_gpuva, size_bytes, flags));
        if ok {
            GPU_RELOC_PT_MAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        ok
    }

    /// Unmaps an Xbox VA range from this heap's GPU page table.
    #[inline]
    #[allow(dead_code)]
    pub fn gpu_reloc_unmap_region(&self, xbox_va: u64, size_bytes: u64) {
        if !crate::gpu_desc_reloc::enabled() {
            return;
        }
        if let Some(ref entry) = self.gpu_reloc {
            entry.engine.unmap_region(xbox_va, size_bytes);
        }
    }

    /// Lock-free enqueue of one packed 32-byte `XboxDescSlot` targeting `dst_slot` in
    /// this `HostHeap`'s GPU descriptor relocation ring (`VICTORY_GPU_DESC_RELOC=1`).
    ///
    /// Returns `false` with zero overhead when `VICTORY_GPU_DESC_RELOC=0` (single
    /// `OnceLock<bool>` check), when `amd_direct` / non-debug-layer gating is inactive,
    /// when `dst_slot` is out of bounds, or when the fence-gated ring is full.
    #[inline]
    #[allow(dead_code)]
    pub fn gpu_reloc_enqueue(&self, dst_slot: u32, slot: crate::gpu_desc_reloc::XboxDescSlot) -> bool {
        if !crate::gpu_desc_reloc::enabled() {
            return false;
        }
        let Some(ref entry) = self.gpu_reloc else {
            return false;
        };
        if dst_slot >= self.count.saturating_add(self.dynamic) {
            return false;
        }
        entry.engine.enqueue(slot.with_dst_slot(dst_slot)).is_some()
    }

    /// Records the pre-draw GPU descriptor relocation compute prelude directly onto this
    /// `HostHeap`'s shader-visible GPUVA (`self.gpu`) and emits one global NULL UAV barrier
    /// for RDNA2 K$ coherency.
    ///
    /// Returns the number of relocated slots (`0` with zero GPU work when disabled or empty).
    #[inline]
    #[allow(dead_code)]
    pub fn gpu_reloc_dispatch_prelude(
        &self,
        list: &ID3D12GraphicsCommandList,
        emit_twins: bool,
        native_cbv_256: bool,
    ) -> u32 {
        if !crate::gpu_desc_reloc::enabled() {
            return 0;
        }
        let Some(ref entry) = self.gpu_reloc else {
            return 0;
        };
        entry.dispatch_prelude(list, emit_twins, native_cbv_256)
    }

    /// Per-heap cumulative `(gpu_reloc_slots, gpu_reloc_dispatches)` telemetry counters.
    #[inline]
    #[allow(dead_code)]
    pub fn gpu_reloc_telemetry(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        match self.gpu_reloc {
            Some(ref entry) => (
                entry.reloc_slots.load(Relaxed),
                entry.reloc_dispatches.load(Relaxed),
            ),
            None => (0, 0),
        }
    }

    /// Attempts to offload a verified ephemeral CBV slot (`PORT_CBV` or `VICTORY_NATIVE_CBV_256`)
    /// to `CS_RelocateDescriptors`, staging into `batch`'s table-local `[XboxDescSlot; 64]` buffer
    /// (1 `RwLock::read()` + 1 CAS per descriptor table instead of per slot).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn try_gpu_reloc_cbv(
        &self,
        tls: &mut GpuRelocTlsCache,
        shadow: Option<&std::sync::Arc<crate::shadow::Shadow>>,
        address: u64,
        cbv_size: u32,
        gpu: u64,
        main_cbv_blocks: u16,
        twin_bytes: u32,
        native_256: bool,
        raw_4b_ok: bool,
        index: u32,
        batch: &mut CopyBatch,
    ) -> bool {
        let Some(ref entry) = self.gpu_reloc else {
            return false;
        };
        if index >= self.count.saturating_add(self.dynamic) {
            note_gpu_reloc_cpu_fallback();
            return false;
        }
        let Some(shadow) = shadow else {
            note_gpu_reloc_cpu_fallback();
            return false;
        };
        if !entry.ensure_shadow_mapped(self.id, tls, shadow) {
            note_gpu_reloc_cpu_fallback();
            return false;
        }
        let (start, len) = shadow.span();
        if address < start || address >= start.saturating_add(len) {
            note_gpu_reloc_cpu_fallback();
            return false;
        }
        let want_cbv = constant_bytes(cbv_size);
        let pt_avail = (start + len - address).min(u64::from(u32::MAX)) as u32;
        if native_256 {
            if main_cbv_blocks == 0
                || want_cbv == 0
                || (gpu & 255) != 0
                || (pt_avail & !255) < want_cbv
            {
                note_gpu_reloc_cpu_fallback();
                return false;
            }
        } else {
            let align_mask = if raw_4b_ok { 3u64 } else { 15u64 };
            let gpu_raw = want_cbv.min(pt_avail) & !3;
            let gpu_cbv_blocks = if (gpu & 255) == 0 {
                want_cbv.min(pt_avail & !255) >> 4
            } else {
                0
            };
            if (gpu & align_mask) != 0
                || gpu_raw == 0
                || gpu_raw != twin_bytes
                || gpu_cbv_blocks != u32::from(main_cbv_blocks)
            {
                note_gpu_reloc_cpu_fallback();
                return false;
            }
        }
        let slot = crate::gpu_desc_reloc::XboxDescSlot::cbv(address, cbv_size).with_dst_slot(index);
        batch.push_gpu_reloc(self, slot);
        true
    }

    /// Attempts to offload a verified ephemeral `PlacedBufferSrv` slot to `CS_RelocateDescriptors`,
    /// staging into `batch`'s table-local `[XboxDescSlot; 64]` buffer (1 lock + 1 CAS per table).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn try_gpu_reloc_placed_srv(
        &self,
        tls: &mut GpuRelocTlsCache,
        shadow: Option<&std::sync::Arc<crate::shadow::Shadow>>,
        start_va: u64,
        main_gpu: u64,
        main_bytes: u32,
        raw_4b_ok: bool,
        index: u32,
        batch: &mut CopyBatch,
    ) -> bool {
        let Some(ref entry) = self.gpu_reloc else {
            return false;
        };
        if index >= self.count.saturating_add(self.dynamic) {
            note_gpu_reloc_cpu_fallback();
            return false;
        }
        let align_mask = if raw_4b_ok { 3u64 } else { 15u64 };
        if start_va == 0
            || main_bytes < 4
            || (main_bytes & 3) != 0
            || (main_gpu & align_mask) != 0
        {
            note_gpu_reloc_cpu_fallback();
            return false;
        }
        let Some(shadow) = shadow else {
            note_gpu_reloc_cpu_fallback();
            return false;
        };
        if !entry.ensure_shadow_mapped(self.id, tls, shadow) {
            note_gpu_reloc_cpu_fallback();
            return false;
        }
        let (start, len) = shadow.span();
        if start_va < start {
            note_gpu_reloc_cpu_fallback();
            return false;
        }
        let rel = start_va - start;
        if rel.checked_add(u64::from(main_bytes)).is_none_or(|e| e > len) {
            note_gpu_reloc_cpu_fallback();
            return false;
        }
        let slot = crate::gpu_desc_reloc::XboxDescSlot::placed_buffer_srv(
            start_va,
            main_bytes,
            false,
        )
        .with_dst_slot(index);
        batch.push_gpu_reloc(self, slot);
        true
    }

    /// Zero-`shadow::find`, zero-`cbv_mru`, zero-`RwLock`, zero-BAR-write fast path for
    /// clean GPU-page-table-resident CBVs (`VICTORY_GPU_DESC_RELOC=1`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn try_gpu_reloc_cbv_zero_find(
        &self,
        session: &mut ListViewsSession<'_>,
        list: &crate::host::HostList,
        amd: AmdDirectHeap,
        address: u64,
        size: u32,
        smode: u8,
        native_256: bool,
        index: u32,
        recording: u64,
        write_epoch: u64,
        wgen_u32: u32,
        table_sec_dirty: bool,
        table_twins_dirty: bool,
        batch: &mut CopyBatch,
        shadows: &mut TableShadowCollector,
    ) -> Option<EphemeralDirect> {
        let entry = self.gpu_reloc.as_ref()?;
        if index >= self.count.saturating_add(self.dynamic) {
            return None;
        }
        let cur_pt_epoch = entry.pt_epoch.load(std::sync::atomic::Ordering::Acquire);
        let cur_b_gen = crate::shadow::buffers_changed();
        let cur_sg = session.cur_sg as u32;
        let views = &mut *session.views;
        let hit = views.gpu_reloc_tls.lookup_resident(
            self.id,
            cur_pt_epoch,
            cur_b_gen,
            address,
            u64::from(size),
        )?;

        let slot = views.gpu_reloc_tls.resident_slot_mut(hit);
        let flags = slot.flags;
        let is_primary = (flags & RELOC_RES_IS_PRIMARY) != 0;
        let in_place = (flags & RELOC_RES_IN_PLACE) != 0;
        let rebar_direct = (flags & RELOC_RES_REBAR_DIRECT) != 0;
        let xbox_base = slot.xbox_base;
        let xbox_len_end = slot.xbox_len_end;
        let pc_gpuva_base = slot.pc_gpuva_base;
        let need_sg_check = slot.checked_sg != cur_sg;

        // Validate liveness on `buffers_removed()` transitions.
        if is_primary {
            if views.primary_in_place.is_none() {
                views.gpu_reloc_tls.primary_resident.clear();
                return None;
            }
            if need_sg_check {
                if views.primary_in_place.as_ref().is_some_and(|p| p.is_removed()) {
                    views.clear_ephemeral_mru();
                    return None;
                }
                views.primary_checked_sg = cur_sg;
                views.gpu_reloc_tls.primary_resident.checked_sg = cur_sg;
            }
        } else {
            let s_slot = views.gpu_reloc_tls.resident_slot_mut(hit);
            if s_slot.shadow.is_none() {
                s_slot.clear();
                return None;
            }
            if need_sg_check {
                if s_slot.shadow.as_ref().is_some_and(|s| s.is_removed()) {
                    s_slot.clear();
                    return None;
                }
                s_slot.checked_sg = cur_sg;
            }
        }

        // For non-in-place shadows (`CLEAN_RO_SHADOW`), enforce `cbv_shadow_ok` (rejects GPU-written).
        if !in_place {
            let ok = views
                .gpu_reloc_tls
                .resident_slot_mut(hit)
                .shadow
                .as_ref()
                .is_some_and(|s| s.cbv_shadow_ok(smode, address, u64::from(size)));
            if !ok {
                return Some(EphemeralDirect::Fallback);
            }
        }

        // Verify exact bit-for-bit alignment & bounds matching `CS_RelocateDescriptors`.
        let pc_gpu = pc_gpuva_base + (address - xbox_base);
        let pt_avail = (xbox_len_end - address).min(u64::from(u32::MAX)) as u32;
        let want_cbv = constant_bytes(size);
        if native_256 {
            if (pc_gpu & 255) != 0
                || want_cbv == 0
                || (pt_avail & !255) < want_cbv
                || amd.driver.cbv_flags.is_none()
            {
                return Some(EphemeralDirect::Fallback);
            }
        } else {
            let align_mask = if amd.driver.raw_4b_ok { 3u64 } else { 15u64 };
            let gpu_raw = want_cbv.min(pt_avail) & !3;
            let gpu_cbv_size = if (pc_gpu & 255) == 0 {
                want_cbv.min(pt_avail & !255)
            } else {
                0
            };
            if (pc_gpu & align_mask) != 0
                || gpu_raw == 0
                || (gpu_cbv_size > 0 && amd.driver.cbv_flags.is_none())
            {
                return Some(EphemeralDirect::Fallback);
            }
        }

        // Stage into table-local batch (0 RwLock, 0 BAR writes).
        batch.push_gpu_reloc(
            self,
            crate::gpu_desc_reloc::XboxDescSlot::cbv(address, size).with_dst_slot(index),
        );
        if table_sec_dirty {
            self.clear_sec_if_dirty(amd, index);
        }
        if native_256 {
            if table_twins_dirty {
                self.clear_twin_into(index, batch, true);
            }
        } else {
            batch.push_twin_set(self, index);
        }

        views.gpu_reloc_tls.bump_zero_find_hit();

        if is_primary {
            if views.primary_kept_rec != recording || views.primary_kept_epoch != write_epoch {
                if rebar_direct {
                    crate::rebar_arena::sfence();
                }
                if let Some(ref primary) = views.primary_in_place {
                    list.keep_in_place(primary);
                }
                views.primary_kept_rec = recording;
                views.primary_kept_epoch = write_epoch;
            }
            if shadows.is_enabled() {
                if let Some(ref primary) = views.primary_in_place {
                    shadows.note(primary);
                } else {
                    shadows.mark_strict();
                }
            }
            return Some(if native_256 {
                EphemeralDirect::CbvNative256Primary(size)
            } else {
                EphemeralDirect::CbvInPlacePrimary(size)
            });
        }

        let s_slot = views.gpu_reloc_tls.resident_slot_mut(hit);
        if in_place {
            if let Some(ref shadow) = s_slot.shadow {
                if s_slot.kept_rec != recording || s_slot.kept_epoch != write_epoch {
                    if rebar_direct {
                        crate::rebar_arena::sfence();
                    }
                    list.keep_in_place(shadow);
                    s_slot.kept_rec = recording;
                    s_slot.kept_epoch = write_epoch;
                }
                if shadows.is_enabled() {
                    shadows.note(shadow);
                }
            }
            return Some(if native_256 {
                EphemeralDirect::CbvNative256(size)
            } else {
                EphemeralDirect::CbvInPlace(size)
            });
        }

        // Clean read-only non-in-place CBV shadow: skip `shadow::find` + `cbv_mru`, refresh only if needed.
        if let Some(ref shadow) = s_slot.shadow {
            if shadows.is_enabled() {
                shadows.note(shadow);
            }
            let end_addr = address.saturating_add(u64::from(size));
            if s_slot.refresh_rec == recording
                && s_slot.refresh_epoch == write_epoch
                && s_slot.refresh_wgen == wgen_u32
                && address >= s_slot.refresh_lo
                && end_addr <= s_slot.refresh_hi
            {
                return Some(EphemeralDirect::CbvShadowReady(size));
            }
            s_slot.refresh_rec = recording;
            s_slot.refresh_epoch = write_epoch;
            s_slot.refresh_wgen = wgen_u32;
            s_slot.refresh_lo = address;
            s_slot.refresh_hi = end_addr;
            return Some(EphemeralDirect::CbvShadow(shadow.clone(), address, size));
        }
        None
    }

    /// Zero-`shadow::find`, zero-`placed_mru`, zero-`RwLock`, zero-BAR-write fast path for
    /// clean GPU-page-table-resident `PlacedBufferSrv` slots (`!is_uav`, `VICTORY_GPU_DESC_RELOC=1`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn try_gpu_reloc_placed_zero_find(
        &self,
        session: &mut ListViewsSession<'_>,
        list: &crate::host::HostList,
        amd: AmdDirectHeap,
        address: u64,
        meta: super::PlacedBufMeta,
        index: u32,
        recording: u64,
        write_epoch: u64,
        table_sec_dirty: bool,
        batch: &mut CopyBatch,
        shadows: &mut TableShadowCollector,
    ) -> bool {
        let Some(entry) = self.gpu_reloc.as_ref() else {
            return false;
        };
        if index >= self.count.saturating_add(self.dynamic) {
            return false;
        }
        let Some(start) = address.checked_add(meta.start_off) else {
            return false;
        };
        let view_len = meta.view_len;
        let Ok(main_bytes) = u32::try_from(view_len) else {
            return false;
        };
        if start == 0 || main_bytes < 4 || (main_bytes & 3) != 0 {
            return false;
        }
        let Some(view_end) = start.checked_add(view_len) else {
            return false;
        };
        let cur_pt_epoch = entry.pt_epoch.load(std::sync::atomic::Ordering::Acquire);
        let cur_b_gen = crate::shadow::buffers_changed();
        let cur_sg = session.cur_sg as u32;
        let views = &mut *session.views;
        let Some(hit) = views.gpu_reloc_tls.lookup_resident(
            self.id,
            cur_pt_epoch,
            cur_b_gen,
            address,
            meta.buf_len,
        ) else {
            return false;
        };

        let slot = views.gpu_reloc_tls.resident_slot_mut(hit);
        let flags = slot.flags;
        let is_primary = (flags & RELOC_RES_IS_PRIMARY) != 0;
        let in_place = (flags & RELOC_RES_IN_PLACE) != 0;
        let rebar_direct = (flags & RELOC_RES_REBAR_DIRECT) != 0;
        let xbox_base = slot.xbox_base;
        let xbox_safe_end = slot.xbox_safe_end;
        let xbox_len_end = slot.xbox_len_end;
        let pc_gpuva_base = slot.pc_gpuva_base;
        let bias = slot.bias;
        let need_sg_check = slot.checked_sg != cur_sg;

        if start < xbox_base || view_end > xbox_safe_end {
            return false;
        }
        let offset = (address - xbox_base) + bias;
        let Some(byte_off) = offset.checked_add(meta.start_off) else {
            return false;
        };
        let pc_gpu = pc_gpuva_base + (start - xbox_base);
        if amd.driver.raw_4b_ok {
            if (byte_off & 3) != 0 || (pc_gpu & 3) != 0 {
                return false;
            }
        } else {
            if view_bytes()
                && off_elements(byte_off, meta.stride, meta.is_raw, u64::from(meta.elem_bytes), true)
            {
                return false;
            }
            if (meta.is_raw && (offset & 3) != 0) || (byte_off & 15) != 0 || (pc_gpu & 15) != 0 {
                return false;
            }
        }

        // Validate liveness on `buffers_removed()` transitions.
        if is_primary {
            if views.primary_in_place.is_none() {
                views.gpu_reloc_tls.primary_resident.clear();
                return false;
            }
            if need_sg_check {
                if views.primary_in_place.as_ref().is_some_and(|p| p.is_removed()) {
                    views.clear_ephemeral_mru();
                    return false;
                }
                views.primary_checked_sg = cur_sg;
                views.gpu_reloc_tls.primary_resident.checked_sg = cur_sg;
            }
        } else {
            let s_slot = views.gpu_reloc_tls.resident_slot_mut(hit);
            if s_slot.shadow.is_none() {
                s_slot.clear();
                return false;
            }
            if need_sg_check {
                if s_slot.shadow.as_ref().is_some_and(|s| s.is_removed()) {
                    s_slot.clear();
                    return false;
                }
                s_slot.checked_sg = cur_sg;
            }
        }

        // Pin or refresh as needed, then stage straight into table-local batch!
        if is_primary {
            if views.primary_kept_rec != recording || views.primary_kept_epoch != write_epoch {
                if rebar_direct {
                    crate::rebar_arena::sfence();
                }
                if let Some(ref primary) = views.primary_in_place {
                    list.keep_in_place(primary);
                }
                views.primary_kept_rec = recording;
                views.primary_kept_epoch = write_epoch;
            }
            if shadows.is_enabled() {
                if let Some(ref primary) = views.primary_in_place {
                    shadows.note(primary);
                } else {
                    shadows.mark_strict();
                }
            }
        } else {
            let s_slot = views.gpu_reloc_tls.resident_slot_mut(hit);
            if let Some(ref shadow) = s_slot.shadow {
                if in_place {
                    if s_slot.kept_rec != recording || s_slot.kept_epoch != write_epoch {
                        if rebar_direct {
                            crate::rebar_arena::sfence();
                        }
                        list.keep_in_place(shadow);
                        s_slot.kept_rec = recording;
                        s_slot.kept_epoch = write_epoch;
                    }
                } else if s_slot.refresh_rec != recording
                    || s_slot.refresh_epoch != write_epoch
                    || start < s_slot.refresh_lo
                    || view_end > s_slot.refresh_hi
                {
                    shadow.refresh(list, start, view_len);
                    let (lo, hi) = if shadow.watched_known() {
                        (
                            (start & !4095).max(xbox_base),
                            view_end.next_multiple_of(4096).min(xbox_len_end).max(view_end),
                        )
                    } else {
                        (start, view_end)
                    };
                    s_slot.refresh_rec = recording;
                    s_slot.refresh_epoch = write_epoch;
                    s_slot.refresh_lo = lo;
                    s_slot.refresh_hi = hi;
                }
                if shadows.is_enabled() {
                    shadows.note(shadow);
                }
            } else {
                return false;
            }
        }

        batch.push_gpu_reloc(
            self,
            crate::gpu_desc_reloc::XboxDescSlot::placed_buffer_srv(start, main_bytes, false)
                .with_dst_slot(index),
        );
        if table_sec_dirty {
            self.clear_sec_if_dirty(amd, index);
        }
        batch.push_twin_set(self, index);
        views.gpu_reloc_tls.bump_zero_find_hit();
        true
    }

    /// True when raw twin slots exist for the entire contiguous range `first..first+n`.
    #[inline(always)]
    pub(crate) fn has_raw_twins_for(&self, first: u32, n: u32) -> bool {
        self.raw != 0 && first.saturating_add(n) <= self.twin_count
    }

    /// Zero-COM, zero-`ListViews`-HashMap direct GPU-BAR path for an ephemeral
    /// inline `View::Constant` or `View::Placed` raw/structured buffer SRV slot
    /// in a dynamic table (`!share`), backed by isolated 4-way set-associative
    /// L2 key-directory MRUs inside `ListViews` (`placed_mru` 32768×64B +
    /// `cbv_mru` 16384×64B) so repeated bindings skip `shadow::find`,
    /// `shadow::loose`, `inline_placed_buffer_meta`, `srv_desc`, and
    /// `twin_window` completely while probing only 1 compact 32B cache line.
    ///
    /// `cbv_mode` encodes the hoisted per-table CBV mode:
    /// - `0`: `PORT_CBV=0` (and `VICTORY_NATIVE_CBV_256=0`)
    /// - `1`: `PORT_CBV=1`, `in_place_on() == false`
    /// - `2..=4`: `PORT_CBV=1`, `in_place_on() == true`, `shadow_mode = cbv_mode - 2`
    /// - `5`: `PORT_CBV=0` + `VICTORY_NATIVE_CBV_256=1` (single 32B native CBV write, 0 twin writes,
    ///   covering both `in_place` and `shadow_mode == 2` carded non-GPU-written shadows)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_ephemeral_direct(
        &self,
        session: &mut ListViewsSession<'_>,
        list: &crate::host::HostList,
        words: [u32; 3],
        kind_bits: u32,
        index: u32,
        cbv_mode: u8,
        has_twins: bool,
        recording: u64,
        write_epoch: u64,
        wgen: u64,
        table_sec_dirty: bool,
        table_twins_dirty: bool,
        batch: &mut CopyBatch,
        shadows: &mut TableShadowCollector,
    ) -> EphemeralDirect {
        let Some(amd) = self.amd_direct else {
            return EphemeralDirect::Fallback;
        };
        let gpu_reloc_on = self.gpu_reloc_active();
        let key = ListViews::key(words);
        let cur_sg = session.cur_sg as u32;
        let write_epoch_u32 = write_epoch as u32;
        let wgen_u32 = wgen as u32;

        if kind_bits == super::CONSTANT {
            let native_256 = cbv_mode == 5;
            if cbv_mode < 2 || (!native_256 && !has_twins) {
                return EphemeralDirect::Fallback;
            }
            let smode = if native_256 {
                native_256_shadow_mode()
            } else {
                cbv_mode - 2
            };
            // Zero-`shadow::find`, zero-`cbv_mru`, zero-lock fast path when `VICTORY_GPU_DESC_RELOC=1`.
            let mut pre_decoded_cbv: Option<(u64, u32)> = None;
            if gpu_reloc_on {
                let Some((address, size)) = super::inline_constant(words) else {
                    return EphemeralDirect::Fallback;
                };
                if address == 0 || size == 0 {
                    if index < self.count.saturating_add(self.dynamic) {
                        batch.push_gpu_reloc(
                            self,
                            crate::gpu_desc_reloc::XboxDescSlot::cbv(0, 0).with_dst_slot(index),
                        );
                    } else {
                        note_gpu_reloc_cpu_fallback();
                        batch.push_amd_main_bytes(self, index, amd.driver.null_cbv_rec);
                        if !native_256 {
                            batch.push_amd_twin_bytes(self, self.raw + index, amd.driver.null_raw_rec);
                        }
                    }
                    if table_sec_dirty {
                        self.clear_sec_if_dirty(amd, index);
                    }
                    if native_256 {
                        if table_twins_dirty {
                            self.clear_twin_into(index, batch, true);
                        }
                    } else {
                        batch.push_twin_set(self, index);
                    }
                    return EphemeralDirect::NullCbv;
                }
                if let Some(res) = self.try_gpu_reloc_cbv_zero_find(
                    session,
                    list,
                    amd,
                    address,
                    size,
                    smode,
                    native_256,
                    index,
                    recording,
                    write_epoch,
                    wgen_u32,
                    table_sec_dirty,
                    table_twins_dirty,
                    batch,
                    shadows,
                ) {
                    return res;
                }
                pre_decoded_cbv = Some((address, size));
            }
            let want_native_bit = if native_256 { CBV_KIND_NATIVE_256 } else { 0 };
            let set = ListViews::cbv_set(key);
            let base = set * CBV_MRU_WAYS;
            let hit_way = if let Some(way) = plru8_find(&session.views.cbv_keys[set], key) {
                let m = &session.views.cbv_mru[base + way];
                if m.kind != CBV_KIND_EMPTY && (m.kind & CBV_KIND_NATIVE_256) == want_native_bit {
                    Some(way)
                } else {
                    session.views.clear_cbv_slot(set, way);
                    None
                }
            } else {
                None
            };
            if let Some(hit_way) = hit_way {
                let slot_idx = base + hit_way;
                let hit_kind = session.views.cbv_mru[slot_idx].kind & !CBV_KIND_NATIVE_256;
                if hit_kind == (CBV_KIND_IN_PLACE | CBV_KIND_IS_PRIMARY) {
                    if session.views.primary_in_place.is_none() {
                        session.views.clear_cbv_slot(set, hit_way);
                    } else if session.views.primary_checked_sg != cur_sg
                        && session.views.primary_in_place.as_ref().is_some_and(|p| p.is_removed())
                    {
                        session.views.clear_ephemeral_mru();
                    } else {
                        session.views.primary_checked_sg = cur_sg;
                        if session.views.primary_kept_rec != recording
                            || session.views.primary_kept_epoch != write_epoch
                        {
                            if let Some(ref primary) = session.views.primary_in_place {
                                list.keep_in_place(primary);
                            }
                            session.views.primary_kept_rec = recording;
                            session.views.primary_kept_epoch = write_epoch;
                        }
                        let views = &mut *session.views;
                        let mru = &views.cbv_mru[slot_idx];
                        let cbv_size = mru.cbv_size;
                        let gpu_done = gpu_reloc_on
                            && self.try_gpu_reloc_cbv(
                                &mut views.gpu_reloc_tls,
                                views.primary_in_place.as_ref(),
                                mru.address,
                                cbv_size,
                                mru.gpu,
                                mru.main_cbv_blocks,
                                mru.twin_bytes,
                                native_256,
                                amd.driver.raw_4b_ok,
                                index,
                                batch,
                            );
                        if gpu_done
                            && let (Some(ref entry), Some(ref primary)) =
                                (self.gpu_reloc.as_ref(), views.primary_in_place.as_ref())
                        {
                            views.gpu_reloc_tls.remember_resident(
                                entry,
                                self.id,
                                primary,
                                mru.address,
                                true,
                                cur_sg,
                                Some((recording, write_epoch)),
                                None,
                            );
                        }
                        if !gpu_done {
                            if let Some((mq0, mq1)) = mru.main_qwords(&amd.driver) {
                                batch.push_amd_main_qwords(self, index, mq0, mq1);
                            } else {
                                batch.push_amd_main_bytes(self, index, amd.driver.null_cbv_rec);
                            }
                        }
                        if table_sec_dirty {
                            self.clear_sec_if_dirty(amd, index);
                        }
                        if native_256 {
                            if table_twins_dirty {
                                self.clear_twin_into(index, batch, true);
                            }
                        } else {
                            if !gpu_done {
                                let (tq0, tq1) = mru.twin_qwords(&amd.driver);
                                batch.push_amd_twin_qwords(self, self.raw + index, tq0, tq1);
                            }
                            batch.push_twin_set(self, index);
                        }
                        session.views.cbv_lru[set] = plru8_touch(session.views.cbv_lru[set], hit_way);
                        session.views.bump_eph(0);
                        if shadows.is_enabled() {
                            if let Some(ref primary) = session.views.primary_in_place {
                                shadows.note(primary);
                            } else {
                                shadows.mark_strict();
                            }
                        }
                        return if native_256 {
                            EphemeralDirect::CbvNative256Primary(cbv_size)
                        } else {
                            EphemeralDirect::CbvInPlacePrimary(cbv_size)
                        };
                    }
                } else if hit_kind == CBV_KIND_IN_PLACE {
                    let valid = {
                        let mru = &mut session.views.cbv_mru[slot_idx];
                        if mru.checked_sg != cur_sg {
                            if mru.shadow.as_ref().is_some_and(|s| s.is_removed()) {
                                false
                            } else {
                                mru.checked_sg = cur_sg;
                                true
                            }
                        } else {
                            true
                        }
                    };
                    if !valid {
                        session.views.clear_cbv_slot(set, hit_way);
                    } else {
                        let views = &mut *session.views;
                        let mru = &mut views.cbv_mru[slot_idx];
                        if let Some(ref shadow) = mru.shadow {
                            if mru.ready_recording != recording || mru.ready_epoch != write_epoch_u32 {
                                list.keep_in_place(shadow);
                                mru.ready_recording = recording;
                                mru.ready_epoch = write_epoch_u32;
                            }
                            if shadows.is_enabled() {
                                shadows.note(shadow);
                            }
                            let cbv_size = mru.cbv_size;
                            let gpu_done = gpu_reloc_on
                                && self.try_gpu_reloc_cbv(
                                    &mut views.gpu_reloc_tls,
                                    Some(shadow),
                                    mru.address,
                                    cbv_size,
                                    mru.gpu,
                                    mru.main_cbv_blocks,
                                    mru.twin_bytes,
                                    native_256,
                                    amd.driver.raw_4b_ok,
                                    index,
                                    batch,
                                );
                            if gpu_done && let Some(ref entry) = self.gpu_reloc {
                                views.gpu_reloc_tls.remember_resident(
                                    entry,
                                    self.id,
                                    shadow,
                                    mru.address,
                                    false,
                                    cur_sg,
                                    Some((recording, write_epoch)),
                                    None,
                                );
                            }
                            if !gpu_done {
                                if let Some((mq0, mq1)) = mru.main_qwords(&amd.driver) {
                                    batch.push_amd_main_qwords(self, index, mq0, mq1);
                                } else {
                                    batch.push_amd_main_bytes(self, index, amd.driver.null_cbv_rec);
                                }
                            }
                            if table_sec_dirty {
                                self.clear_sec_if_dirty(amd, index);
                            }
                            if native_256 {
                                if table_twins_dirty {
                                    self.clear_twin_into(index, batch, true);
                                }
                            } else {
                                if !gpu_done {
                                    let (tq0, tq1) = mru.twin_qwords(&amd.driver);
                                    batch.push_amd_twin_qwords(self, self.raw + index, tq0, tq1);
                                }
                                batch.push_twin_set(self, index);
                            }
                            session.views.cbv_lru[set] = plru8_touch(session.views.cbv_lru[set], hit_way);
                            session.views.bump_eph(0);
                            return if native_256 {
                                EphemeralDirect::CbvNative256(cbv_size)
                            } else {
                                EphemeralDirect::CbvInPlace(cbv_size)
                            };
                        }
                        session.views.clear_cbv_slot(set, hit_way);
                    }
                } else {
                    let valid = {
                        let mru = &mut session.views.cbv_mru[slot_idx];
                        if mru.checked_sg != cur_sg {
                            if mru.shadow.as_ref().is_some_and(|s| s.is_removed()) {
                                false
                            } else {
                                mru.checked_sg = cur_sg;
                                true
                            }
                        } else {
                            true
                        }
                    };
                    if !valid {
                        session.views.clear_cbv_slot(set, hit_way);
                    } else {
                        let gpu_written = {
                            let mru = &session.views.cbv_mru[slot_idx];
                            smode == 2
                                && mru
                                    .shadow
                                    .as_ref()
                                    .is_some_and(|s| s.is_gpu_written_in(mru.address, u64::from(mru.cbv_size)))
                        };
                        if gpu_written {
                            session.views.clear_cbv_slot(set, hit_way);
                            session.views.bump_eph(1);
                            return EphemeralDirect::Fallback;
                        }
                        let views = &mut *session.views;
                        let mru = &mut views.cbv_mru[slot_idx];
                        if let Some(ref shadow) = mru.shadow {
                            if shadows.is_enabled() {
                                shadows.note(shadow);
                            }
                            let cbv_size = mru.cbv_size;
                            let gpu_done = gpu_reloc_on
                                && self.try_gpu_reloc_cbv(
                                    &mut views.gpu_reloc_tls,
                                    Some(shadow),
                                    mru.address,
                                    cbv_size,
                                    mru.gpu,
                                    mru.main_cbv_blocks,
                                    mru.twin_bytes,
                                    native_256,
                                    amd.driver.raw_4b_ok,
                                    index,
                                    batch,
                                );
                            if gpu_done && let Some(ref entry) = self.gpu_reloc {
                                let already_ready = mru.ready_recording == recording
                                    && mru.ready_epoch == write_epoch_u32
                                    && mru.ready_wgen == wgen_u32;
                                views.gpu_reloc_tls.remember_resident(
                                    entry,
                                    self.id,
                                    shadow,
                                    mru.address,
                                    false,
                                    cur_sg,
                                    None,
                                    already_ready.then_some((
                                        recording,
                                        write_epoch,
                                        wgen_u32,
                                        mru.address,
                                        mru.address.saturating_add(u64::from(cbv_size)),
                                    )),
                                );
                            }
                            if !gpu_done {
                                if let Some((mq0, mq1)) = mru.main_qwords(&amd.driver) {
                                    batch.push_amd_main_qwords(self, index, mq0, mq1);
                                } else {
                                    batch.push_amd_main_bytes(self, index, amd.driver.null_cbv_rec);
                                }
                            }
                            if table_sec_dirty {
                                self.clear_sec_if_dirty(amd, index);
                            }
                            if native_256 {
                                if table_twins_dirty {
                                    self.clear_twin_into(index, batch, true);
                                }
                            } else {
                                if !gpu_done {
                                    let (tq0, tq1) = mru.twin_qwords(&amd.driver);
                                    batch.push_amd_twin_qwords(self, self.raw + index, tq0, tq1);
                                }
                                batch.push_twin_set(self, index);
                            }
                            if mru.ready_recording == recording
                                && mru.ready_epoch == write_epoch_u32
                                && mru.ready_wgen == wgen_u32
                            {
                                views.cbv_lru[set] = plru8_touch(views.cbv_lru[set], hit_way);
                                views.bump_eph(0);
                                return EphemeralDirect::CbvShadowReady(cbv_size);
                            }
                            mru.ready_recording = recording;
                            mru.ready_epoch = write_epoch_u32;
                            mru.ready_wgen = wgen_u32;
                            let addr = mru.address;
                            let cloned = shadow.clone();
                            views.cbv_lru[set] = plru8_touch(views.cbv_lru[set], hit_way);
                            views.bump_eph(0);
                            return EphemeralDirect::CbvShadow(cloned, addr, cbv_size);
                        }
                        session.views.clear_cbv_slot(set, hit_way);
                    }
                }
            }
            session.views.bump_eph(1);
            let Some((address, size)) = pre_decoded_cbv.or_else(|| super::inline_constant(words)) else {
                return EphemeralDirect::Fallback;
            };
            if address == 0 || size == 0 {
                let gpu_done = gpu_reloc_on && index < self.count.saturating_add(self.dynamic);
                if gpu_done {
                    batch.push_gpu_reloc(
                        self,
                        crate::gpu_desc_reloc::XboxDescSlot::cbv(0, 0).with_dst_slot(index),
                    );
                } else {
                    if gpu_reloc_on {
                        note_gpu_reloc_cpu_fallback();
                    }
                    batch.push_amd_main_bytes(self, index, amd.driver.null_cbv_rec);
                }
                if table_sec_dirty {
                    self.clear_sec_if_dirty(amd, index);
                }
                if native_256 {
                    if table_twins_dirty {
                        self.clear_twin_into(index, batch, true);
                    }
                } else {
                    if !gpu_done {
                        batch.push_amd_twin_bytes(self, self.raw + index, amd.driver.null_raw_rec);
                    }
                    batch.push_twin_set(self, index);
                }
                return EphemeralDirect::NullCbv;
            }
            enum ShadowSource {
                Fast(FastShadowHit),
                Found(std::sync::Arc<crate::shadow::Shadow>),
            }
            let cur_b_gen = crate::shadow::buffers_changed();
            let source = match session.views.lookup_recent_shadow(address, u64::from(size), cur_b_gen, cur_sg) {
                Some(hit) => ShadowSource::Fast(hit),
                None => {
                    let Some(shadow) = crate::shadow::find(address, u64::from(size)) else {
                        return EphemeralDirect::Fallback;
                    };
                    ShadowSource::Found(shadow)
                }
            };
            let shadow_ref: &crate::shadow::Shadow = match &source {
                ShadowSource::Fast(hit) => session.views.fast_shadow_ref(*hit),
                ShadowSource::Found(s) => s,
            };
            let in_place = shadow_ref.in_place();
            if !in_place && !shadow_ref.cbv_shadow_ok(smode, address, u64::from(size)) {
                return EphemeralDirect::Fallback;
            }
            let offset = shadow_ref.offset(address);
            let width = shadow_ref.width();
            if offset >= width {
                return EphemeralDirect::Fallback;
            }
            let avail_bytes = width - offset;
            let gpu = shadow_ref.gpu(address);
            if gpu >> 48 != 0 {
                return EphemeralDirect::Fallback;
            }
            let want_cbv_bytes = constant_bytes(size);
            if native_256 {
                // Opt-in native 256B mode (`PORT_CBV=0`): handles both `in_place` and
                // `shadow_mode == 2` carded non-GPU-written shadows whenever
                // `(host_gpuva & 0xFF) == 0 && aligned_size <= avail_bytes`, writing
                // ONLY `main_rec` (0 raw twin writes). Unaligned `<256B` or OOB CBVs
                // safely fall back to staging/port_cbv logic.
                let Some((mq0, mq1, main_cbv_blocks)) =
                    encode_native_256_cbv(&amd.driver, gpu, avail_bytes, size)
                else {
                    return EphemeralDirect::Fallback;
                };
                let gpu_done = gpu_reloc_on
                    && match &source {
                        ShadowSource::Fast(hit) => {
                            let (s_arc, tls) = session.views.fast_shadow_arc_and_reloc_tls(*hit);
                            self.try_gpu_reloc_cbv(
                                tls,
                                Some(s_arc),
                                address,
                                size,
                                gpu,
                                main_cbv_blocks,
                                0,
                                true,
                                amd.driver.raw_4b_ok,
                                index,
                                batch,
                            )
                        }
                        ShadowSource::Found(s_arc) => self.try_gpu_reloc_cbv(
                            &mut session.views.gpu_reloc_tls,
                            Some(s_arc),
                            address,
                            size,
                            gpu,
                            main_cbv_blocks,
                            0,
                            true,
                            amd.driver.raw_4b_ok,
                            index,
                            batch,
                        ),
                    };
                if !gpu_done {
                    batch.push_amd_main_qwords(self, index, mq0, mq1);
                }
                if table_sec_dirty {
                    self.clear_sec_if_dirty(amd, index);
                }
                if table_twins_dirty {
                    self.clear_twin_into(index, batch, true);
                }
                let (res, mru_shadow, mru_kind) = match source {
                    ShadowSource::Fast(FastShadowHit::Primary) => {
                        if session.views.primary_kept_rec != recording
                            || session.views.primary_kept_epoch != write_epoch
                        {
                            if let Some(ref primary) = session.views.primary_in_place {
                                list.keep_in_place(primary);
                            }
                            session.views.primary_kept_rec = recording;
                            session.views.primary_kept_epoch = write_epoch;
                        }
                        (
                            EphemeralDirect::CbvNative256Primary(size),
                            None,
                            CBV_KIND_NATIVE_256 | CBV_KIND_IN_PLACE | CBV_KIND_IS_PRIMARY,
                        )
                    }
                    ShadowSource::Fast(hit) => {
                        if in_place {
                            let shadow = session.views.keep_fast_in_place_and_clone(hit, list, recording, write_epoch);
                            (
                                EphemeralDirect::CbvNative256(size),
                                Some(shadow),
                                CBV_KIND_NATIVE_256 | CBV_KIND_IN_PLACE,
                            )
                        } else {
                            let shadow = session.views.fast_shadow_arc(hit).clone();
                            (
                                EphemeralDirect::CbvShadow(shadow.clone(), address, size),
                                Some(shadow),
                                CBV_KIND_NATIVE_256 | CBV_KIND_SHADOW,
                            )
                        }
                    }
                    ShadowSource::Found(shadow) => {
                        if in_place {
                            let is_primary = session.views.note_in_place_shadow(&shadow, address, cur_sg, recording, list);
                            if is_primary {
                                (
                                    EphemeralDirect::CbvNative256Primary(size),
                                    None,
                                    CBV_KIND_NATIVE_256 | CBV_KIND_IN_PLACE | CBV_KIND_IS_PRIMARY,
                                )
                            } else {
                                (
                                    EphemeralDirect::CbvNative256(size),
                                    Some(shadow),
                                    CBV_KIND_NATIVE_256 | CBV_KIND_IN_PLACE,
                                )
                            }
                        } else {
                            session.views.remember_recent_shadow(&shadow, address, cur_sg);
                            (
                                EphemeralDirect::CbvShadow(shadow.clone(), address, size),
                                Some(shadow),
                                CBV_KIND_NATIVE_256 | CBV_KIND_SHADOW,
                            )
                        }
                    }
                };
                if shadows.is_enabled() {
                    if let Some(s) = mru_shadow.as_ref().or(session.views.primary_in_place.as_ref()) {
                        shadows.note(s);
                    } else {
                        shadows.mark_strict();
                    }
                }
                let is_primary_cbv = (mru_kind & CBV_KIND_IS_PRIMARY) != 0;
                if gpu_done && let Some(ref entry) = self.gpu_reloc {
                    let views = &mut *session.views;
                    if let Some(s) = mru_shadow.as_ref().or(views.primary_in_place.as_ref()) {
                        views.gpu_reloc_tls.remember_resident(
                            entry,
                            self.id,
                            s,
                            address,
                            is_primary_cbv,
                            cur_sg,
                            in_place.then_some((recording, write_epoch)),
                            (!in_place).then_some((
                                recording,
                                write_epoch,
                                wgen_u32,
                                address,
                                address.saturating_add(u64::from(size)),
                            )),
                        );
                    }
                }
                session.views.store_cbv_slot(
                    set,
                    CbvMruEntry {
                        key,
                        ready_recording: if is_primary_cbv { 0 } else { recording },
                        address,
                        gpu,
                        shadow: mru_shadow,
                        checked_sg: cur_sg,
                        ready_epoch: if is_primary_cbv { 0 } else { write_epoch_u32 },
                        ready_wgen: if in_place { 0 } else { wgen_u32 },
                        cbv_size: size,
                        twin_bytes: 0,
                        main_cbv_blocks,
                        kind: mru_kind,
                    },
                );
                return res;
            }
            let cbv_size = if gpu.is_multiple_of(256) {
                want_cbv_bytes.min((avail_bytes & !255).min(u64::from(u32::MAX)) as u32)
            } else {
                0
            };
            let raw_aligned = if amd.driver.raw_4b_ok {
                offset.is_multiple_of(4)
            } else {
                crate::port_cbv::raw_ok(offset)
            };
            if !raw_aligned {
                return EphemeralDirect::Fallback;
            }
            let bytes = u64::from(want_cbv_bytes).min(width - offset) & !3;
            let Ok(bytes_u32) = u32::try_from(bytes) else {
                return EphemeralDirect::Fallback;
            };
            if bytes_u32 == 0 {
                return EphemeralDirect::Fallback;
            }
            debug_assert!(cbv_size <= 64 * 1024);
            let Ok(main_cbv_blocks) = u16::try_from(cbv_size / 16) else {
                return EphemeralDirect::Fallback;
            };
            if main_cbv_blocks > 0 && amd.driver.cbv_flags.is_none() {
                return EphemeralDirect::Fallback;
            }
            let gpu_done = gpu_reloc_on
                && match &source {
                    ShadowSource::Fast(hit) => {
                        let (s_arc, tls) = session.views.fast_shadow_arc_and_reloc_tls(*hit);
                        self.try_gpu_reloc_cbv(
                            tls,
                            Some(s_arc),
                            address,
                            size,
                            gpu,
                            main_cbv_blocks,
                            bytes_u32,
                            false,
                            amd.driver.raw_4b_ok,
                            index,
                            batch,
                        )
                    }
                    ShadowSource::Found(s_arc) => self.try_gpu_reloc_cbv(
                        &mut session.views.gpu_reloc_tls,
                        Some(s_arc),
                        address,
                        size,
                        gpu,
                        main_cbv_blocks,
                        bytes_u32,
                        false,
                        amd.driver.raw_4b_ok,
                        index,
                        batch,
                    ),
                };
            if !gpu_done {
                if let Some((stride_hi, cbv_flags)) =
                    (main_cbv_blocks > 0).then_some(amd.driver.cbv_flags).flatten()
                {
                    batch.push_amd_main_qwords(
                        self,
                        index,
                        gpu | stride_hi,
                        u64::from(main_cbv_blocks) | (u64::from(cbv_flags) << 32),
                    );
                } else {
                    batch.push_amd_main_bytes(self, index, amd.driver.null_cbv_rec);
                }
            }
            if table_sec_dirty {
                self.clear_sec_if_dirty(amd, index);
            }
            if !gpu_done {
                batch.push_amd_twin_qwords(
                    self,
                    self.raw + index,
                    gpu,
                    u64::from(bytes_u32) | (u64::from(amd.driver.raw_srv_flags) << 32),
                );
            }
            batch.push_twin_set(self, index);
            let (res, mru_shadow, mru_kind) = match source {
                ShadowSource::Fast(FastShadowHit::Primary) => {
                    if session.views.primary_kept_rec != recording
                        || session.views.primary_kept_epoch != write_epoch
                    {
                        if let Some(ref primary) = session.views.primary_in_place {
                            list.keep_in_place(primary);
                        }
                        session.views.primary_kept_rec = recording;
                        session.views.primary_kept_epoch = write_epoch;
                    }
                    (
                        EphemeralDirect::CbvInPlacePrimary(size),
                        None,
                        CBV_KIND_IN_PLACE | CBV_KIND_IS_PRIMARY,
                    )
                }
                ShadowSource::Fast(hit) => {
                    if in_place {
                        let shadow = session.views.keep_fast_in_place_and_clone(hit, list, recording, write_epoch);
                        (EphemeralDirect::CbvInPlace(size), Some(shadow), CBV_KIND_IN_PLACE)
                    } else {
                        let shadow = session.views.fast_shadow_arc(hit).clone();
                        (
                            EphemeralDirect::CbvShadow(shadow.clone(), address, size),
                            Some(shadow),
                            CBV_KIND_SHADOW,
                        )
                    }
                }
                ShadowSource::Found(shadow) => {
                    if in_place {
                        let is_primary = session.views.note_in_place_shadow(&shadow, address, cur_sg, recording, list);
                        if is_primary {
                            (
                                EphemeralDirect::CbvInPlacePrimary(size),
                                None,
                                CBV_KIND_IN_PLACE | CBV_KIND_IS_PRIMARY,
                            )
                        } else {
                            (EphemeralDirect::CbvInPlace(size), Some(shadow), CBV_KIND_IN_PLACE)
                        }
                    } else {
                        session.views.remember_recent_shadow(&shadow, address, cur_sg);
                        (
                            EphemeralDirect::CbvShadow(shadow.clone(), address, size),
                            Some(shadow),
                            CBV_KIND_SHADOW,
                        )
                    }
                }
            };
            if shadows.is_enabled() {
                if let Some(s) = mru_shadow.as_ref().or(session.views.primary_in_place.as_ref()) {
                    shadows.note(s);
                } else {
                    shadows.mark_strict();
                }
            }
            let is_primary_cbv = (mru_kind & CBV_KIND_IS_PRIMARY) != 0;
            if gpu_done && let Some(ref entry) = self.gpu_reloc {
                let views = &mut *session.views;
                if let Some(s) = mru_shadow.as_ref().or(views.primary_in_place.as_ref()) {
                    views.gpu_reloc_tls.remember_resident(
                        entry,
                        self.id,
                        s,
                        address,
                        is_primary_cbv,
                        cur_sg,
                        in_place.then_some((recording, write_epoch)),
                        (!in_place).then_some((
                            recording,
                            write_epoch,
                            wgen_u32,
                            address,
                            address.saturating_add(u64::from(size)),
                        )),
                    );
                }
            }
            session.views.store_cbv_slot(
                set,
                CbvMruEntry {
                    key,
                    ready_recording: if is_primary_cbv { 0 } else { recording },
                    address,
                    gpu,
                    shadow: mru_shadow,
                    checked_sg: cur_sg,
                    ready_epoch: if is_primary_cbv { 0 } else { write_epoch_u32 },
                    ready_wgen: if in_place { 0 } else { wgen_u32 },
                    cbv_size: size,
                    twin_bytes: bytes_u32,
                    main_cbv_blocks,
                    kind: mru_kind,
                },
            );
            return res;
        }

        // `kind_bits == super::PLACED` (caller already verified `allow_placed_srv && needs_read`).
        if !has_twins {
            return EphemeralDirect::Fallback;
        }
        // Zero-`shadow::find`, zero-`placed_mru`, zero-lock fast path when `VICTORY_GPU_DESC_RELOC=1`.
        let mut pre_decoded_placed: Option<(u64, super::PlacedBufMeta)> = None;
        if gpu_reloc_on {
            if !super::is_placed_buffer_srv_words(words) {
                return EphemeralDirect::Fallback;
            }
            let Some((address, meta)) = super::inline_placed_buffer_meta(words) else {
                return EphemeralDirect::Fallback;
            };
            if self.try_gpu_reloc_placed_zero_find(
                session,
                list,
                amd,
                address,
                meta,
                index,
                recording,
                write_epoch,
                table_sec_dirty,
                batch,
                shadows,
            ) {
                return EphemeralDirect::PlacedSrv;
            }
            pre_decoded_placed = Some((address, meta));
        }
        let set = ListViews::placed_set(key);
        let base = set * PLACED_MRU_WAYS;
        if let Some(hit_way) = plru8_find(&session.views.placed_keys[set], key) {
            let slot_idx = base + hit_way;
            let (is_primary, in_place) = {
                let entry = &session.views.placed_mru[slot_idx];
                (entry.is_primary(), (entry.len_u32 & PLACED_LEN_IN_PLACE) != 0)
            };
            let hit_ok = if is_primary {
                if session.views.primary_in_place.is_none() {
                    session.views.clear_placed_slot(set, hit_way);
                    false
                } else if session.views.primary_checked_sg != cur_sg
                    && session.views.primary_in_place.as_ref().is_some_and(|p| p.is_removed())
                {
                    session.views.clear_ephemeral_mru();
                    false
                } else {
                    session.views.primary_checked_sg = cur_sg;
                    if session.views.primary_kept_rec != recording
                        || session.views.primary_kept_epoch != write_epoch
                    {
                        if let Some(ref primary) = session.views.primary_in_place {
                            list.keep_in_place(primary);
                        }
                        session.views.primary_kept_rec = recording;
                        session.views.primary_kept_epoch = write_epoch;
                    }
                    true
                }
            } else if in_place {
                let valid = {
                    let entry = &mut session.views.placed_mru[slot_idx];
                    if entry.shadow.is_none() {
                        false
                    } else if entry.checked_sg != cur_sg
                        && entry.shadow.as_ref().is_some_and(|s| s.is_removed())
                    {
                        false
                    } else {
                        entry.checked_sg = cur_sg;
                        if entry.ready_recording != recording || entry.ready_epoch != write_epoch_u32 {
                            if let Some(ref shadow) = entry.shadow {
                                list.keep_in_place(shadow);
                            }
                            entry.ready_recording = recording;
                            entry.ready_epoch = write_epoch_u32;
                        }
                        true
                    }
                };
                if !valid {
                    session.views.clear_placed_slot(set, hit_way);
                }
                valid
            } else {
                let valid = {
                    let entry = &mut session.views.placed_mru[slot_idx];
                    if entry.shadow.is_none() {
                        false
                    } else if entry.checked_sg != cur_sg
                        && entry.shadow.as_ref().is_some_and(|s| s.is_removed())
                    {
                        false
                    } else {
                        entry.checked_sg = cur_sg;
                        if entry.ready_recording != recording || entry.ready_epoch != write_epoch_u32 {
                            if let Some(ref shadow) = entry.shadow {
                                shadow.refresh(list, entry.address, u64::from(entry.len_u32 & PLACED_LEN_MASK));
                            }
                            entry.ready_recording = recording;
                            entry.ready_epoch = write_epoch_u32;
                        }
                        true
                    }
                };
                if !valid {
                    session.views.clear_placed_slot(set, hit_way);
                }
                valid
            };
            if hit_ok {
                let views = &mut *session.views;
                let entry = &views.placed_mru[slot_idx];
                let q = entry.main_rec_q;
                let gpu_done = gpu_reloc_on && {
                    let s_opt = if is_primary {
                        views.primary_in_place.as_ref()
                    } else {
                        entry.shadow.as_ref()
                    };
                    self.try_gpu_reloc_placed_srv(
                        &mut views.gpu_reloc_tls,
                        s_opt,
                        entry.address,
                        q[0],
                        q[1] as u32,
                        amd.driver.raw_4b_ok,
                        index,
                        batch,
                    )
                };
                if gpu_done
                    && let Some(ref reloc_entry) = self.gpu_reloc
                    && let Some(s_ref) = if is_primary {
                        views.primary_in_place.as_ref()
                    } else {
                        entry.shadow.as_ref()
                    }
                {
                    let vlen = u64::from(entry.len_u32 & PLACED_LEN_MASK);
                    views.gpu_reloc_tls.remember_resident(
                        reloc_entry,
                        self.id,
                        s_ref,
                        entry.address,
                        is_primary,
                        cur_sg,
                        in_place.then_some((recording, write_epoch)),
                        (!in_place).then_some((
                            recording,
                            write_epoch,
                            0,
                            entry.address,
                            entry.address.saturating_add(vlen),
                        )),
                    );
                }
                if !gpu_done {
                    batch.push_amd_pair_qwords(self, index, q[0], q[1]);
                }
                if table_sec_dirty {
                    self.clear_sec_if_dirty(amd, index);
                }
                batch.push_twin_set(self, index);
                session.views.placed_lru[set] = plru8_touch(session.views.placed_lru[set], hit_way);
                session.views.bump_eph(2);
                if shadows.is_enabled() {
                    if is_primary {
                        if let Some(ref primary) = session.views.primary_in_place {
                            shadows.note(primary);
                        } else {
                            shadows.mark_strict();
                        }
                    } else if let Some(ref s) = session.views.placed_mru[slot_idx].shadow {
                        shadows.note(s);
                    } else {
                        shadows.mark_strict();
                    }
                }
                return EphemeralDirect::PlacedSrv;
            }
        }
        // Lock-free bitset guard on `placed_mru` miss: placed *textures* (~20k/f)
        // must exit BEFORE `inline_placed_buffer_meta(words)` so their shape IDs
        // never thrash the 4,096-slot `TLS_VIEWS` cache or acquire `VIEWS` `RwLock::read()`.
        let (address, meta) = match pre_decoded_placed {
            Some(decoded) => decoded,
            None => {
                if !super::is_placed_buffer_srv_words(words) {
                    return EphemeralDirect::Fallback;
                }
                let Some(decoded) = super::inline_placed_buffer_meta(words) else {
                    return EphemeralDirect::Fallback;
                };
                decoded
            }
        };
        session.views.bump_eph(3);
        enum PlacedShadowSource {
            Fast(FastShadowHit),
            Found(std::sync::Arc<crate::shadow::Shadow>),
        }
        let cur_b_gen = crate::shadow::buffers_changed();
        let source = match session.views.lookup_recent_shadow(address, meta.buf_len, cur_b_gen, cur_sg) {
            Some(hit) => PlacedShadowSource::Fast(hit),
            None => {
                let Some(shadow) = crate::shadow::find(address, meta.buf_len) else {
                    return EphemeralDirect::Fallback;
                };
                PlacedShadowSource::Found(shadow)
            }
        };
        let shadow_ref: &crate::shadow::Shadow = match &source {
            PlacedShadowSource::Fast(hit) => session.views.fast_shadow_ref(*hit),
            PlacedShadowSource::Found(s) => s,
        };
        let Some(start) = address.checked_add(meta.start_off) else {
            return EphemeralDirect::Fallback;
        };
        if shadow_ref.offset_in(start).is_none() {
            return EphemeralDirect::Fallback;
        }
        let offset = shadow_ref.offset(address);
        let Some(byte_off) = offset.checked_add(meta.start_off) else {
            return EphemeralDirect::Fallback;
        };
        if amd.driver.raw_4b_ok {
            if byte_off & 3 != 0 {
                return EphemeralDirect::Fallback;
            }
        } else {
            if view_bytes()
                && off_elements(byte_off, meta.stride, meta.is_raw, u64::from(meta.elem_bytes), true)
            {
                return EphemeralDirect::Fallback;
            }
            if (meta.is_raw && offset & 3 != 0) || byte_off & 15 != 0 {
                return EphemeralDirect::Fallback;
            }
        }
        let width = shadow_ref.width();
        if !byte_off.checked_add(meta.view_len).is_some_and(|end| end <= width) {
            return EphemeralDirect::Fallback;
        }
        let main_gpu = shadow_ref.buffer_gpu() + byte_off;
        if main_gpu >> 48 != 0 {
            return EphemeralDirect::Fallback;
        }
        let main_bytes = meta.view_len as u32;
        let view_len = meta.view_len;
        let in_place = shadow_ref.in_place();
        let main_rec_q = [main_gpu, u64::from(main_bytes) | (u64::from(amd.driver.raw_srv_flags) << 32)];
        // `PlacedBufMeta` + alignment + `byte_off + view_len <= width`
        // prove the raw twin descriptor is identical to `main_rec`.
        let gpu_done = gpu_reloc_on
            && match &source {
                PlacedShadowSource::Fast(hit) => {
                    let (s_arc, tls) = session.views.fast_shadow_arc_and_reloc_tls(*hit);
                    self.try_gpu_reloc_placed_srv(
                        tls,
                        Some(s_arc),
                        start,
                        main_gpu,
                        main_bytes,
                        amd.driver.raw_4b_ok,
                        index,
                        batch,
                    )
                }
                PlacedShadowSource::Found(s_arc) => self.try_gpu_reloc_placed_srv(
                    &mut session.views.gpu_reloc_tls,
                    Some(s_arc),
                    start,
                    main_gpu,
                    main_bytes,
                    amd.driver.raw_4b_ok,
                    index,
                    batch,
                ),
            };
        if !gpu_done {
            batch.push_amd_pair_qwords(self, index, main_rec_q[0], main_rec_q[1]);
        }
        if table_sec_dirty {
            self.clear_sec_if_dirty(amd, index);
        }
        batch.push_twin_set(self, index);
        let (is_primary, mru_shadow) = match source {
            PlacedShadowSource::Fast(FastShadowHit::Primary) => {
                if session.views.primary_kept_rec != recording
                    || session.views.primary_kept_epoch != write_epoch
                {
                    if let Some(ref primary) = session.views.primary_in_place {
                        list.keep_in_place(primary);
                    }
                    session.views.primary_kept_rec = recording;
                    session.views.primary_kept_epoch = write_epoch;
                }
                if shadows.is_enabled() {
                    if let Some(ref primary) = session.views.primary_in_place {
                        shadows.note(primary);
                    } else {
                        shadows.mark_strict();
                    }
                }
                (true, None)
            }
            PlacedShadowSource::Fast(hit) => {
                if in_place {
                    let s_ref = session.views.keep_fast_in_place_ref(hit, list, recording, write_epoch);
                    if shadows.is_enabled() {
                        shadows.note(s_ref);
                    }
                    let mru = (view_len <= u64::from(PLACED_LEN_MASK)).then(|| s_ref.clone());
                    (false, mru)
                } else {
                    let s_ref = session.views.fast_shadow_arc(hit);
                    s_ref.refresh(list, start, view_len);
                    if shadows.is_enabled() {
                        shadows.note(s_ref);
                    }
                    let mru = (view_len <= u64::from(PLACED_LEN_MASK)).then(|| s_ref.clone());
                    (false, mru)
                }
            }
            PlacedShadowSource::Found(shadow) => {
                if shadows.is_enabled() {
                    shadows.note(&shadow);
                }
                if in_place {
                    let is_primary = session.views.note_in_place_shadow(&shadow, address, cur_sg, recording, list);
                    (is_primary, if is_primary { None } else { Some(shadow) })
                } else {
                    session.views.remember_recent_shadow(&shadow, address, cur_sg);
                    shadow.refresh(list, start, view_len);
                    (false, Some(shadow))
                }
            }
        };
        if gpu_done && let Some(ref reloc_entry) = self.gpu_reloc {
            let views = &mut *session.views;
            if let Some(s_ref) = mru_shadow
                .as_ref()
                .or(if is_primary { views.primary_in_place.as_ref() } else { None })
            {
                let refreshed = (!in_place).then(|| {
                    let view_end = start.saturating_add(view_len);
                    let (s_start, s_len) = s_ref.span();
                    let s_end = s_start.saturating_add(s_len);
                    let (lo, hi) = if s_ref.watched_known() {
                        (
                            (start & !4095).max(s_start),
                            view_end.next_multiple_of(4096).min(s_end).max(view_end),
                        )
                    } else {
                        (start, view_end)
                    };
                    (recording, write_epoch, 0u32, lo, hi)
                });
                views.gpu_reloc_tls.remember_resident(
                    reloc_entry,
                    self.id,
                    s_ref,
                    address,
                    is_primary,
                    cur_sg,
                    in_place.then_some((recording, write_epoch)),
                    refreshed,
                );
            }
        }
        if view_len <= u64::from(PLACED_LEN_MASK) {
            let len_u32 = (view_len as u32)
                | if in_place { PLACED_LEN_IN_PLACE } else { 0 }
                | if is_primary { PLACED_LEN_IS_PRIMARY } else { 0 };
            session.views.store_placed_slot(
                set,
                PlacedMruEntry {
                    key,
                    address: start,
                    ready_recording: recording,
                    shadow: mru_shadow,
                    main_rec_q,
                    checked_sg: cur_sg,
                    ready_epoch: write_epoch_u32,
                    len_u32,
                },
            );
        }
        EphemeralDirect::PlacedSrv
    }

    /// Ensures slot `index` reflects the record at `handle` without constructing
    /// or cloning a 120-byte `View` on the quick hit path.
    #[inline]
    pub(crate) fn mirror_ensure(&self, index: u32, handle: u64, for_draw: bool) {
        if index >= self.count && index < self.title_count {
            return;
        }
        if index < self.count {
            // SAFETY: the handle is a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag == VIEW_TAG
                && quick_mirror()
                && self
                    .quick
                    .get(index as usize)
                    .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
                && super::is_view_live(i, generation)
            {
                return;
            }
            if tag != VIEW_TAG && !for_draw && self.made.get(index) == Some(0) {
                return;
            }
        }
        let _ = self.mirror(index, handle, for_draw);
    }

    /// Batched [`HostHeap::mirror_ensure`] for `sync_heaps`: routes the ~90%
    /// null-clearing transitions (`tag != VIEW_TAG`) through `make_null_into`
    /// into `batch` so GPU-BAR `main_rec` and `twin_rec` flush contiguously via
    /// AVX2 instead of interleaving unbatched 32B writes per slot.
    #[inline]
    pub(crate) fn mirror_ensure_batched(&self, index: u32, handle: u64, batch: &mut CopyBatch) {
        if index >= self.count && index < self.title_count {
            return;
        }
        if index < self.count {
            // SAFETY: the handle is a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag == VIEW_TAG
                && quick_mirror()
                && self
                    .quick
                    .get(index as usize)
                    .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
                && super::is_view_live(i, generation)
            {
                return;
            }
            if tag != VIEW_TAG {
                if self.made.get(index) == Some(0) {
                    return;
                }
                let _held = self.made.lock(index);
                if self.made.get(index).unwrap_or(0) != 0 {
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    self.make_null_into(index, batch, true, true);
                    let _ = self.note_buffer(index, None, false);
                }
                return;
            }
        }
        let _ = self.mirror(index, handle, false);
    }

    #[inline]
    fn has_twin_slot(&self, index: u32) -> bool {
        index < self.twin_count
    }

    #[inline]
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    fn twin_is_set(&self, index: u32) -> bool {
        twin_mask_get(&self.twins, self.twin_count, index)
    }

    #[inline]
    fn mark_twin_set(&self, index: u32) {
        twin_mask_set(&self.twins, self.twin_count, index);
    }

    #[inline]
    fn take_twin_set(&self, index: u32) -> bool {
        twin_mask_take(&self.twins, self.twin_count, index)
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        self.has_twin_slot(index).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    #[inline]
    fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if self.has_twin_slot(index) {
            self.put_twin(index);
            self.mark_twin_set(index);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    #[inline]
    fn clear_twin(&self, index: u32) {
        if self.take_twin_set(index) {
            if let Some(amd) = self.amd_direct {
                // SAFETY: `self.raw + index < total`, verified linear `amd.rec_base`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        amd.driver.null_raw_rec.as_ptr(),
                        (amd.rec_base + (self.raw + index) as usize * 32) as *mut u8,
                        32,
                    );
                }
            } else {
                null_buffer_view(self.at(self.raw + index));
                self.put(self.raw + index);
            }
        }
    }

    /// Batched [`clear_twin`] into `batch` (stages null raw descriptor for
    /// WC-coalesced flush when `amd_direct` is active).
    #[inline]
    fn clear_twin_into(&self, index: u32, batch: &mut CopyBatch, table_twins_dirty: bool) {
        if index >= self.twin_count {
            return;
        }
        let was_pending = batch.clear_pending_twin_set(index);
        let need_clear = was_pending
            || (table_twins_dirty && twin_mask_get(&self.twins, self.twin_count, index));
        if need_clear {
            if !was_pending {
                batch.push_twin_clear(self, index);
            }
            if let Some(amd) = self.amd_direct {
                batch.push_amd_twin_bytes(self, self.raw + index, amd.driver.null_raw_rec);
            } else if let Some(src) = staged_null_handle(0) {
                batch.push_twin(self, self.raw + index, src);
            } else {
                null_buffer_view(self.at(self.raw + index));
                self.put(self.raw + index);
            }
        }
    }

    #[inline]
    fn set_kept_bit(&self, index: u32, present: bool) {
        let wi = (index as usize) >> 6;
        if let Some(w) = self.kept_bits.get(wi) {
            let bit = 1u64 << (index & 63);
            if present {
                if w.load(std::sync::atomic::Ordering::Relaxed) & bit == 0 {
                    w.fetch_or(bit, std::sync::atomic::Ordering::Release);
                }
            } else if w.load(std::sync::atomic::Ordering::Relaxed) & bit != 0
                && (self.kept[index as usize]
                    .ptr
                    .load(std::sync::atomic::Ordering::Acquire)
                    & !KeptSlot::LOCK_BIT)
                    == 0
            {
                w.fetch_and(!bit, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's), avoiding
    /// COM `AddRef`/`Release` and locks when the slot already holds the
    /// exact same live resource (or `None`).
    fn keep_ref(&self, index: u32, resource: Option<&ID3D12Resource>) {
        if resource.is_none() {
            let wi = (index as usize) >> 6;
            if let Some(w) = self.kept_bits.get(wi)
                && (w.load(std::sync::atomic::Ordering::Acquire) & (1u64 << (index & 63))) == 0
            {
                return;
            }
        }
        let Some(entry) = self.kept.get(index as usize) else {
            return;
        };
        let has_res = resource.is_some();
        if let Some(old) = entry.swap_ref(resource) {
            crate::host::retire_resource(old);
        }
        self.set_kept_bit(index, has_res);
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        let Some(entry) = self.kept.get(index as usize) else {
            return;
        };
        let has_res = resource.is_some();
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = entry.swap_owned(resource) {
            crate::host::retire_resource(old);
        }
        self.set_kept_bit(index, has_res);
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept.get(index as usize)?.get_cloned()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        if !offset.is_multiple_of(16) || len < 4 {
            self.null_raw_at(index);
            return;
        }
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.keep_ref(index, Some(buffer));
    }

    /// Like [`HostHeap::raw_at`], writing directly to AMD GPU-BAR when available.
    pub(crate) fn raw_at_gpu(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        offset: u64,
        len: u64,
    ) {
        if !offset.is_multiple_of(16) || len < 4 {
            self.null_raw_at(index);
            return;
        }
        if let Some(amd) = self.amd_direct
            && gpu >> 48 == 0
            && let Some(bytes) = u32::try_from((len / 4).clamp(1, u64::from(u32::MAX)) * 4).ok()
        {
            let rec = make_amd_buffer_rec(gpu, bytes, amd.driver.raw_srv_flags);
            // SAFETY: startup-verified linear AMD descriptor array in `HostHeap`.
            unsafe {
                std::ptr::copy_nonoverlapping(rec.as_ptr(), (amd.rec_base + index as usize * 32) as *mut u8, 32);
            }
            self.clear_sec_if_dirty(amd, index);
            self.clear_twin_direct(index);
            // Dynamic `root_srv_table` slots (`index >= self.count`) are already
            // pinned for the command list's GPU lifetime by `s.refresh(list, ...)`.
            if index < self.count {
                self.keep_ref(index, Some(buffer));
            }
            return;
        }
        self.raw_at(index, buffer, offset, len);
    }

    #[inline]
    fn clear_twin_direct(&self, index: u32) {
        if self.take_twin_set(index) {
            if let Some(amd) = self.amd_direct {
                let dst = (self.raw + index) as usize;
                // SAFETY: twin half `sec_base` is permanently zero from startup.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        amd.driver.null_raw_rec.as_ptr(),
                        (amd.rec_base + dst * 32) as *mut u8,
                        32,
                    );
                }
            } else {
                null_buffer_view(self.at(self.raw + index));
                self.put(self.raw + index);
            }
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        if let Some(amd) = self.amd_direct {
            // SAFETY: startup-verified linear AMD descriptor array in `HostHeap`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    amd.driver.null_raw_rec.as_ptr(),
                    (amd.rec_base + index as usize * 32) as *mut u8,
                    32,
                );
            }
            self.clear_sec_if_dirty(amd, index);
            self.clear_twin_direct(index);
            self.keep_ref(index, None);
            return;
        }
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        if !offset.is_multiple_of(16) || len < 4 {
            self.null_raw_uav_at(index);
            return;
        }
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        // SAFETY: a live buffer that holds the range.
        let offset = gpu.saturating_sub(unsafe { buffer.GetGPUVirtualAddress() });
        self.constant_at_known(index, buffer, gpu, offset, size);
    }

    /// [`HostHeap::constant_at`] when the byte `offset` inside `buffer` is already known,
    /// avoiding a redundant `GetGPUVirtualAddress()` COM call per slot.
    pub(crate) fn constant_at_known(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, offset: u64, size: u32) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.at(index))
        };
        self.put(index);
        // A program that reads it as raw bytes reads its twin.
        let twin = self.twin(index).filter(|_| desc.SizeInBytes > 0);
        if let Some(twin) = twin {
            let first = offset / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a slot of our heaps.
            unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), twin) };
        }
        self.twin_made(index, twin.is_some());
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        self.keep_ref(index, holds.then_some(buffer));
    }

    /// Renderer port 5 (`crate::port_cbv`): makes slot `index` (a dynamic
    /// one) show the constant buffer of `size` bytes at `gpu` of `buffer`
    /// with nothing copied: its raw twin a raw view of those bytes, which
    /// translated shaders read; the slot itself a constant buffer view where
    /// 256-byte aligned. Whether the twin was made (`false`: caller copies).
    #[allow(dead_code)]
    pub(crate) fn constant_raw_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) -> bool {
        // SAFETY: a live buffer.
        let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
        let Some(offset) = gpu.checked_sub(base) else {
            return false;
        };
        self.constant_raw_at_known(index, buffer, gpu, offset, width, size)
    }

    /// [`HostHeap::constant_raw_at`] with pre-cached `offset` and `width` from `Shadow`,
    /// avoiding 2 COM calls per constant buffer (~46,000/frame).
    pub(crate) fn constant_raw_at_known(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        offset: u64,
        width: u64,
        size: u32,
    ) -> bool {
        let Some(host) = host() else { return false };
        let Some(twin) = self.twin(index) else { return false };
        if offset >= width {
            return false;
        }
        let bytes = u64::from(constant_bytes(size)).min(width - offset) & !3;
        if bytes == 0 {
            return false;
        }
        // With `VICTORY_PORT_CBV=1`, translated shaders read table CBVs through
        // the raw twin; only populate the primary CBV slot when 256-byte aligned
        // (unaligned CBVs cannot be bound as a D3D12 CBV anyway).
        let cbv_size = if gpu.is_multiple_of(256) {
            constant_bytes(size).min(((width - offset) & !255) as u32)
        } else {
            0
        };
        if let Some(amd) = self.amd_direct
            && (if amd.driver.raw_4b_ok { offset.is_multiple_of(4) } else { crate::port_cbv::raw_ok(offset) })
            && gpu >> 48 == 0
            && let Ok(bytes_u32) = u32::try_from(bytes)
            && (cbv_size == 0 || amd.driver.cbv_flags.is_some())
        {
            if let Some((stride_hi, cbv_flags)) = (cbv_size > 0).then_some(amd.driver.cbv_flags).flatten() {
                let main_rec = make_amd_buffer_rec(gpu | stride_hi, cbv_size / 16, cbv_flags);
                // SAFETY: verified linear `amd.rec_base` and `index < count + dynamic`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        main_rec.as_ptr(),
                        (amd.rec_base + index as usize * 32) as *mut u8,
                        32,
                    );
                }
                self.clear_sec_if_dirty(amd, index);
            }
            let twin_rec = make_amd_buffer_rec(gpu, bytes_u32, amd.driver.raw_srv_flags);
            // SAFETY: verified linear `amd.rec_base` and `self.raw + index < total`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    twin_rec.as_ptr(),
                    (amd.rec_base + (self.raw + index) as usize * 32) as *mut u8,
                    32,
                );
            }
            self.twin_made(index, true);
            self.keep_ref(index, Some(buffer));
            return true;
        }
        if !crate::port_cbv::raw_ok(offset) {
            return false;
        }
        let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: (bytes / 4) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: slots of our heaps; the ranges lie in the live buffer.
        unsafe {
            if cbv_size > 0 {
                let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: gpu,
                    SizeInBytes: cbv_size,
                };
                host.device.CreateConstantBufferView(Some(&cbv), self.at(index));
                self.put(index);
            }
            host.device.CreateShaderResourceView(buffer, Some(&raw), twin);
        }
        self.twin_made(index, true);
        self.keep_ref(index, Some(buffer));
        true
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.copy_to(index, 0);
        if self.amd_direct.is_some() {
            self.mark_sec_dirty(index);
        }
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    fn copy_to(&self, to: u32, which: u32) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// Drains up to `budget` (`0` = unlimited) non-tabled slots that have waited
    /// long enough at `frame` ([`HostHeap::copied_wait`]), returning
    /// `(slots_to_mirror, skipped_tabled_count)`.
    ///
    /// Excess expired slots remain at the front of `self.waiting` for the next
    /// `sync_heaps` pass so fast-driving streaming bursts spread smoothly across
    /// frames without dropping bindless texture or buffer discovery.
    pub(crate) fn copied_before_budgeted(
        &self,
        frame: u64,
        mirrored_count: u32,
        budget: usize,
    ) -> (Vec<u32>, u64) {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        let mut tabled = 0u64;
        let effective_budget = if budget == 0 {
            usize::MAX
        } else {
            let expired_total: usize = waiting
                .iter()
                .take_while(|(written, _)| written + COPIED_GRACE <= frame)
                .map(|(_, s)| s.len())
                .sum();
            if expired_total > 4096 {
                budget.saturating_mul(2)
            } else {
                budget
            }
        };
        while waiting
            .front()
            .is_some_and(|(written, _)| written + COPIED_GRACE <= frame)
        {
            if out.len() >= effective_budget {
                break;
            }
            let front = waiting.front_mut().unwrap();
            let slots = &mut front.1;
            let mut pop_front = true;
            while let Some(index) = slots.pop() {
                if index >= mirrored_count || self.copied_tabled(index, frame) {
                    tabled += 1;
                    continue;
                }
                out.push(index);
                if out.len() >= effective_budget {
                    pop_front = slots.is_empty();
                    break;
                }
            }
            if pop_front {
                waiting.pop_front();
            }
        }
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        (out, tabled)
    }

    /// Lock-free check whether title slot `index` still holds `expected_key`,
    /// its host descriptor is already mirrored to `expected_key`, and the
    /// underlying view entry is still live. Allows `heap_buffer_pass` to skip
    /// `mirror()` and `buffer_copy()` on unchanged slots.
    #[inline]
    pub(crate) fn quick_record_matches(&self, index: u32, handle: u64, expected_key: u64) -> bool {
        if expected_key == 0 || !quick_mirror() {
            return false;
        }
        // SAFETY: `handle` is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG {
            return false;
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        key == expected_key
            && self
                .quick
                .get(index as usize)
                .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && super::is_record_live(i, generation)
    }

    /// Lock-free check that host slot `index` already holds the view described
    /// by title record `words` (single atomic load).
    #[inline]
    pub(crate) fn is_quick_made(&self, index: u32, words: [u32; 3]) -> bool {
        if index >= self.count || words[0] != VIEW_TAG || !quick_mirror() {
            return false;
        }
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        self.quick
            .get(index as usize)
            .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            if index < self.title_count {
                // Expected transient Zone-2 slot skipped by Zone 0+1 compaction
                // (`VICTORY_HEAP_COMPACT=1`): draws snapshot Zone-2 tables into
                // dynamic slots via `TableGroup::needs_snapshot`.
                return None;
            }
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        if tag != VIEW_TAG && !for_draw && self.made.get(index) == Some(0) {
            return None;
        }
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        if shown != key {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer(index, Some(&view), for_draw);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.defer_until_use() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let eligible = kin.kept(keep_shown());
                    // Never drop an already-resident Same/Moved/Sized texture to NULL
                    // (pitch-black) on a transient `!room_lately()` dip — keeping the
                    // existing GPU texture costs zero extra VRAM.
                    let room_ok = matches!(kin, Kin::Moved | Kin::Sized) || crate::resource::room_lately();
                    let kept = room_ok && eligible;
                    if !room_ok && eligible {
                        TEX_HEALTH[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            // A texture made while lists sent before it may still run: those
            // read this slot by index, and must not find it ([`show_new_later`]).
            // The slot shows what it showed (or the neutral texture), and the
            // new view when they have all run.
            if !later
                && !self.sampler
                && show_new_later()
                && is_texture_view(&view)
                && let Some(after) = begun_before(&view)
            {
                // Asked again (each draw that reads the slot, each pass)
                // while it waits: nothing more to do.
                let own = (std::ptr::from_ref(self) as usize, index, key);
                if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                let old = view_at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| {
                    let k = kin(&old, &view);
                    match k {
                        Kin::Same | Kin::Moved | Kin::Sized => k.kept(keep_shown()),
                        _ => crate::resource::room_lately() && k.kept(keep_shown()),
                    }
                });
                if shown == 0 || !kept {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, new texture");
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.keep(index, kept);
                }
                let late = Some(crate::frame::current());
                let flip = Flip { after, heap: std::ptr::from_ref(self) as usize, index, handle, key, late, asked: crate::host::now_ms() };
                FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
                NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            if later && shown == 0 {
                // Slot already holds a null view (`made == 0`) with no resource
                // kept; skip redundant null descriptor creation, copy, and keep.
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            let kept = if later {
                None
            } else {
                make_twinned(&view, self.at(index), self.twin(index))
            };
            if kept.is_none() && !self.sampler {
                if let Some(amd) = self.amd_direct
                    && let Some(null_rec) = amd_null_rec_for(&amd.driver, &view)
                {
                    // SAFETY: `index < self.count`, verified linear `amd.rec_base`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            null_rec.as_ptr(),
                            (amd.rec_base + index as usize * 32) as *mut u8,
                            32,
                        );
                    }
                    self.clear_sec_if_dirty(amd, index);
                    self.clear_twin_direct(index);
                } else {
                    null_for(&view, self.at(index));
                    self.put(index);
                    self.twin_made(index, false);
                }
            } else {
                if kept.is_some() || !self.sampler {
                    self.put(index);
                }
                self.twin_made(index, kept.is_some() && twinned(&view));
            }
            if let Some(res) = kept.flatten() {
                self.keep(index, Some(res));
            } else {
                self.keep_ref(index, None);
            }
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            self.unmake_stale(index, stale);
        }
        Some(view)
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.fingerprint != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// Pre-decodes immutable placed-buffer SRV shape words once per `shape_id`,
/// keeping only views eligible for the zero-COM AMD direct raw fast path.
pub(crate) fn placed_buf_meta_from_words(
    buf_len: u64,
    words10: &[u32; 10],
) -> Option<super::PlacedBufMeta> {
    if buf_len == 0 {
        return None;
    }
    let desc = srv_desc(words10);
    // SAFETY: a buffer view's union member.
    let own = unsafe { desc.Anonymous.Buffer };
    let unit = element_size(&desc);
    if unit == 0 || own.NumElements == 0 {
        return None;
    }
    let start_off = own.FirstElement.checked_mul(unit)?;
    let view_len = u64::from(own.NumElements).checked_mul(unit)?;
    if view_len == 0 || view_len % 4 != 0 || u32::try_from(view_len).is_err() {
        return None;
    }
    let is_raw = own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if is_raw {
        if desc.Format != DXGI_FORMAT_R32_TYPELESS || own.StructureByteStride != 0 {
            return None;
        }
        let elem_bytes = crate::resource::element(desc.Format.0 as u32)
            .map_or(0, |(b, _)| b as u32);
        Some(super::PlacedBufMeta {
            buf_len,
            start_off,
            view_len,
            stride: 0,
            elem_bytes,
            is_raw: true,
        })
    } else if desc.Format == DXGI_FORMAT_UNKNOWN && own.StructureByteStride > 0 {
        Some(super::PlacedBufMeta {
            buf_len,
            start_off,
            view_len,
            stride: own.StructureByteStride,
            elem_bytes: 0,
            is_raw: false,
        })
    } else {
        None
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// Enters the title address of `view` (0 for none, or a view that is no
/// buffer's or structure's) at title slot `index` of the view addresses
/// after the strides in the mapping at `data`
/// (`victory_shader::emit::VIEW_ADDRESSES`): shaders that pick a view at a
/// computed index and read its address as a pointer read it there.
fn write_view_address_raw(data: usize, index: u32, address: u64) {
    use victory_shader::emit::{SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
    if index >= SLOT_STRIDES_COUNT {
        return;
    }
    let at = (data + VIEW_ADDRESSES as usize) as *mut u32;
    // SAFETY: inside the mapping (`SLOT_STRIDES_BYTES`); shaders read it
    // while we write (each dword is one the slot had or has).
    unsafe {
        at.add(2 * index as usize).write_volatile(address as u32);
        at.add(2 * index as usize + 1).write_volatile((address >> 32) as u32);
    }
}

#[cfg(test)]
fn write_view_address(data: usize, index: u32, view: Option<&View>) {
    write_view_address_raw(data, index, view.and_then(view_address).unwrap_or(0));
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return move_amd_mode() != 0 && move_amd(at, start, bytes, by);
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// Whether a raw view that [`move_raw`] refuses is moved in the record its
/// descriptor points at (`VICTORY_RAW_MOVE_AMD`; off by default):
/// 0 not, 1 the record alone, 2 the descriptor's last word with it.
fn move_amd_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_RAW_MOVE_AMD").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Since the last frame line: raw twins [`move_amd`] moved, and those its guard refused.
pub(crate) static AMD_MOVES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn probe_words(at: usize) -> Option<String> {
    let mut held = [0u8; 32];
    if !crate::host::read_into(at as *const u8, &mut held) {
        return None;
    }
    let w = |i: usize| u64::from_le_bytes(held[8 * i..8 * i + 8].try_into().unwrap_or_default());
    Some(format!("{:#018x} {:#018x} {:#018x} {:#018x}", w(0), w(1), w(2), w(3)))
}

fn amd_entry(at: usize) -> Option<(usize, u64)> {
    let mut held = [0u8; 32];
    if !crate::host::read_into(at as *const u8, &mut held) {
        return None;
    }
    let word = |i: usize| u64::from_le_bytes(held[8 * i..8 * i + 8].try_into().unwrap_or_default());
    let (record, second) = (word(0) as usize, word(1) as usize);
    let span = record.checked_sub(at)?;
    (span >= 32 && span <= 1 << 28 && span.is_multiple_of(32) && second.checked_sub(record) == Some(span))
        .then_some((record, word(3)))
}

fn amd_record(record: usize) -> Option<(u64, u32, u32)> {
    let mut held = [0u8; 32];
    if !crate::host::read_into(record as *const u8, &mut held) || held[16..] != [0u8; 16] {
        return None;
    }
    let dword = |i: usize| u32::from_le_bytes(held[4 * i..4 * i + 4].try_into().unwrap_or_default());
    Some((u64::from(dword(0)) | u64::from(dword(1)) << 32, dword(2), dword(3)))
}

fn amd_writable(record: usize, at: usize) -> bool {
    thread_local! {
        static KNOWN: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let known = |from: usize, len: usize| {
        let page = from >> 12;
        if (from + len - 1) >> 12 != page {
            return false;
        }
        KNOWN.with_borrow_mut(|pages| {
            if pages.contains(&page) {
                return true;
            }
            let writable = crate::inplace::private_whole(from, len);
            if writable {
                if pages.len() >= 256 {
                    pages.clear();
                }
                pages.push(page);
            }
            writable
        })
    };
    known(record, 12) && known(at + 24, 8)
}

fn amd_move(at: usize, start: u64, bytes: u32, by: u32, flags: Option<u32>) -> Option<u32> {
    if by == 0 || by >= 16 || by >= bytes || start >> 48 != 0 || !start.is_multiple_of(16) {
        return None;
    }
    let (record, last) = amd_entry(at)?;
    let (address, size, found) = amd_record(record)?;
    let mut second = [0u8; 32];
    if !crate::host::read_into((2 * record - at) as *const u8, &mut second) || second != [0u8; 32] {
        return None;
    }
    if address != start || size != bytes || !last.is_multiple_of(32) || flags.is_some_and(|flags| flags != found) {
        return None;
    }
    if !amd_writable(record, at) {
        return None;
    }
    let with_last = move_amd_mode() == 2;
    let (moved, left) = (start + u64::from(by), bytes - by);
    let word = if with_last { last + 2 * u64::from(by) } else { last };
    // SAFETY: 12 bytes of the record and (mode 2) 8 of the descriptor, both
    // of the slot at `at`, in a non-shader-visible heap; verified private RW.
    unsafe {
        (record as *mut u64).write_unaligned(moved);
        ((record + 8) as *mut u32).write_unaligned(left);
        if with_last {
            ((at + 24) as *mut u64).write_unaligned(word);
        }
    }
    (amd_record(record) == Some((moved, left, found)) && amd_entry(at) == Some((record, word))).then_some(found)
}

fn amd_check() -> Option<u32> {
    let host = host()?;
    let (buffer, _) = host.shared_buffer(1 << 16)?;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| -> Option<ID3D12DescriptorHeap> {
        // SAFETY: plain heap creation.
        unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: 8,
                Flags: flags,
                NodeMask: 0,
            })
        }
        .ok()
    };
    let (beside, seen) = (
        heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?,
        heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?,
    );
    // SAFETY: plain queries of live objects.
    let (step, from, to, base) = unsafe {
        (
            host.device.GetDescriptorHandleIncrementSize(kind) as usize,
            beside.GetCPUDescriptorHandleForHeapStart().ptr,
            seen.GetCPUDescriptorHandleForHeapStart().ptr,
            buffer.GetGPUVirtualAddress(),
        )
    };
    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from + 3 * step };
    let shown = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: to + slot * step };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 8,
                NumElements: 100,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    let (start, bytes) = (base + 32, 400u32);
    let record_of = |slot: usize| {
        let at = shown(slot).ptr;
        amd_entry(at)
            .and_then(|(record, _)| amd_record(record))
            .or_else(|| {
                // On AMD RDNA2 (`amdxc64`), a shader-visible descriptor heap's CPU
                // handle holds `[record_ptr, second_ptr, ...]` pointing into a
                // GPU-BAR allocation (on newer Agility SDK `second_ptr` may sit
                // either above or below `record_ptr`).
                let mut held = [0u8; 16];
                if !crate::host::read_into(at as *const u8, &mut held) {
                    return None;
                }
                let record = u64::from_le_bytes(held[0..8].try_into().ok()?) as usize;
                let second = u64::from_le_bytes(held[8..16].try_into().ok()?) as usize;
                (record != 0
                    && record.is_multiple_of(32)
                    && second != 0
                    && second.is_multiple_of(32))
                .then(|| amd_record(record))
                .flatten()
            })
            .or_else(|| amd_record(at))
    };
    let said = |what: &str| {
        tracing::info!(
            "raw views moved in the card's record (VICTORY_RAW_MOVE_AMD={}): {what}. \
             The view asked for: address {start:#x}, {bytes} bytes, 32 into its buffer at {base:#x}; \
             its descriptor now: {}; behind its first word: {}; copied as made: {}; and moved: {}",
            move_amd_mode(),
            probe_words(at.ptr).unwrap_or_else(|| "not read".into()),
            amd_entry(at.ptr).and_then(|(record, _)| probe_words(record)).unwrap_or_else(|| "not read".into()),
            probe_words(shown(0).ptr).unwrap_or_else(|| "not read".into()),
            probe_words(shown(1).ptr).unwrap_or_else(|| "not read".into()),
        );
    };
    // SAFETY: live buffer and slots of our own heaps.
    unsafe {
        host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
        host.device.CopyDescriptorsSimple(1, shown(0), at, kind);
    }
    let made = amd_entry(at.ptr).and_then(|(record, _)| amd_record(record));
    let Some((_, _, flags)) = made.filter(|&(address, size, _)| address == start && size == bytes) else {
        said("off, this card's descriptor is not laid out as expected");
        return None;
    };
    if record_of(0) != made {
        said("off, the shader-visible heap does not show the record as the CPU heap has it");
        return None;
    }
    if amd_move(at.ptr, start, bytes, 8, None) != Some(flags) {
        said("off, the guard refused our test view");
        return None;
    }
    // SAFETY: as above.
    unsafe { host.device.CopyDescriptorsSimple(1, shown(1), at, kind) };
    if record_of(1) != Some((start + 8, bytes - 8, flags)) {
        said("off, a moved view copied into the shader-visible heap is not shown moved");
        return None;
    }
    said("on, a view of our own moved on by 8 bytes is shown so in a shader-visible heap");
    Some(flags)
}

fn move_amd(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    static CHECKED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let Some(flags) = *CHECKED.get_or_init(amd_check) else {
        return false;
    };
    let moved = amd_move(at.ptr, start, bytes, by, Some(flags)).is_some();
    AMD_MOVES[usize::from(!moved)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    moved
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<(Kept, [Option<std::sync::Arc<crate::shadow::Shadow>>; 2])> {
    let mut shadow = crate::shadow::find(address, len)?;
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    let mut parent = None;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        parent = Some(shadow);
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = {
                unsafe {
                    host.device
                        .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                }
                shadow.buffer_gpu() + first * 4
            };
            if by > 0 && !(is_cpu_staged_slot(twin) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some((Some(shadow.buffer.clone()), [Some(shadow), parent]))
}

/// Content-deduplicated buffer SRV builder for [`ListViews`]: checks
/// `views.buf_content` by `(shadow_id, first, format, count, stride_flags)`
/// before calling `CreateShaderResourceView` or advancing `views.next_slot`,
/// eliminating duplicate D3D12 SRV builds when the title writes fresh
/// `(i, generation)` records for the same buffer view across passes/frames.
/// Texture SRV creator for `ListViews`: deduplicates identical
/// `(texture_ptr, desc_words, first_shown, copy.base, prefilled)` across fresh
/// descriptor keys in `views.tex_content` and consumes only 1 slot per unique view.
fn texture_srv_in_views(
    resource: crate::object::This,
    copy: &crate::resource::HostTexture,
    desc_words: &Option<[u32; 10]>,
    cur_te: u64,
    views: &mut ListViews,
    slot_of: &impl Fn(u32) -> D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(u32, Kept)> {
    use windows::core::Interface;
    if views.tex_content_epoch != cur_te {
        views.tex_content.clear();
        views.tex_content_epoch = cur_te;
    }
    let first = crate::resource::first_shown(resource).unwrap_or(0);
    let prefilled = copy.prefilled.load(std::sync::atomic::Ordering::Relaxed);
    let content_key: TexContentKey = (
        copy.texture.as_raw() as usize,
        *desc_words,
        first,
        copy.base,
        prefilled,
    );
    if let Some(&cached_at) = views.tex_content.get(&content_key) {
        views.local_content_hits += 1;
        return Some((cached_at, Some(copy.texture.clone())));
    }
    let host = host()?;
    let own_format = DXGI_FORMAT(copy.desc_format());
    let own_mips = u32::from(copy.desc_mips());
    let mut desc = desc_words.as_ref().map(srv_desc);
    if !fits_known(copy.flags(), own_format, desc.as_mut().map(|d| &mut d.Format), false) {
        return None;
    }
    if first > 0 {
        let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: own_format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        crate::tiles::show_from(desc.get_or_insert(whole), first, own_mips);
    }
    if copy.base > 0
        && let Some(desc) = &mut desc
    {
        from_base(desc, copy.base, own_mips);
    }
    if prefilled > 0
        && let Some(desc) = &mut desc
    {
        show_prefilled(desc, prefilled);
    }
    let at = views.next_slot;
    // SAFETY: a live texture and a slot of `views.heap`.
    unsafe {
        host.device.CreateShaderResourceView(
            &copy.texture,
            desc.as_ref().map(std::ptr::from_ref),
            slot_of(at),
        );
    }
    views.next_slot = at + 1;
    views.tex_content.insert(content_key, at);
    Some((at, Some(copy.texture.clone())))
}

#[allow(clippy::too_many_arguments)]
fn buffer_srv_in_views(
    address: u64,
    len: u64,
    d: &[u32; 10],
    at: u32,
    slot_of: &impl Fn(u32) -> D3D12_CPU_DESCRIPTOR_HANDLE,
    lv_amd: Option<(usize, usize, u32)>,
    pre_shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    remember_in: Option<(&mut ListViews, u32)>,
) -> Option<(u32, bool, Kept, [Option<std::sync::Arc<crate::shadow::Shadow>>; 2], Option<ReadTarget>)> {
    let mut desc = srv_desc(d);
    let mut shadow = match pre_shadow {
        Some(s) => s,
        None => {
            let s = crate::shadow::find(address, len)?;
            if let Some((views, cur_sg)) = remember_in {
                views.remember_recent_shadow(&s, address, cur_sg);
            }
            s
        }
    };
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let view_len = u64::from(own.NumElements) * unit;
    let kind = (
        own.StructureByteStride,
        own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
        desc.Format.0 as u32,
    );
    let home = view_home(shadow.clone(), start, view_len, kind);
    let mut parent = None;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        parent = Some(shadow);
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    let main_h = slot_of(at);
    let base_gpu = shadow.buffer_gpu();
    let main_wrote_direct = if raw
        && desc.Format == DXGI_FORMAT_R32_TYPELESS
        && let Some((lv_rec, lv_sec, raw_flags)) = lv_amd
        && let main_gpu = base_gpu + first * 4
        && main_gpu >> 48 == 0
        && let Ok(main_bytes) = u32::try_from(u64::from(count) * 4)
    {
        // SAFETY: startup-verified linear AMD descriptor arrays in `ListViews`.
        unsafe {
            write_amd_buffer_desc(
                lv_rec + at as usize * 32,
                lv_sec + at as usize * 32,
                main_gpu,
                main_bytes,
                raw_flags,
            );
        }
        true
    } else {
        false
    };
    if !main_wrote_direct {
        // SAFETY: a live buffer and a slot of `views.heap`.
        unsafe {
            host.device
                .CreateShaderResourceView(&shadow.buffer, Some(&desc), main_h);
        }
    }
    let mut twin_same = false;
    let twin_h = slot_of(at + 1);
    if let Some((twin_first, twin_count, by)) = twin_window(desc.Format, first, count, stride, raw, width) {
        if raw && by == 0 && twin_first == first && twin_count == count {
            twin_same = true;
        } else if let Some((lv_rec, lv_sec, raw_flags)) = lv_amd
            && let twin_gpu = base_gpu + twin_first * 4 + u64::from(by)
            && twin_gpu >> 48 == 0
            && let Some(twin_total) = u32::try_from(u64::from(twin_count) * 4).ok()
            && let Some(twin_bytes) = twin_total.checked_sub(by)
            && twin_bytes > 0
        {
            // SAFETY: startup-verified linear AMD descriptor arrays in `ListViews`.
            // Handles both aligned (`by == 0`) and unaligned (`by > 0`) raw twins
            // directly in 1 write without `CreateShaderResourceView` or `move_amd`.
            unsafe {
                write_amd_buffer_desc(
                    lv_rec + (at + 1) as usize * 32,
                    lv_sec + (at + 1) as usize * 32,
                    twin_gpu,
                    twin_bytes,
                    raw_flags,
                );
            }
        } else {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: twin_first,
                NumElements: twin_count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of `views.heap`.
            let start_gpu = {
                unsafe {
                    host.device
                        .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin_h);
                }
                base_gpu + twin_first * 4
            };
            if by > 0 && !(is_cpu_staged_slot(twin_h) && move_raw(twin_h, start_gpu, twin_count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin_h);
            }
        }
    } else {
        null_buffer_view(twin_h);
    }
    let rt = if view_len > 0 {
        Some(ReadTarget::Buffer {
            shadow: shadow.clone(),
            address: start,
            len: view_len,
        })
    } else {
        Some(ReadTarget::None)
    };
    Some((at, twin_same, Some(shadow.buffer.clone()), [Some(shadow), parent], rt))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<(Kept, [Option<std::sync::Arc<crate::shadow::Shadow>>; 2])> {
    let mut shadow = crate::shadow::find(address, len)?;
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    let mut address = address;
    let mut parent = None;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        parent = Some(shadow);
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = {
                unsafe {
                    host.device
                        .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                }
                shadow.buffer_gpu() + first * 4
            };
            if by > 0 && !(is_cpu_staged_slot(twin) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some((Some(shadow.buffer.clone()), [Some(shadow), parent]))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
/// Whether the host can store to a typed unordered access view in `format`.
fn typed_store(format: u32) -> bool {
    static SEEN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = seen.iter().find(|&&(f, _)| f == format) {
        return ok;
    }
    let Some(host) = host() else {
        return false;
    };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: plain feature query on a live device.
    let ok = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    }
    .is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0;
    seen.push((format, ok));
    ok
}

fn fits(texture: &ID3D12Resource, format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    fits_known(d.Flags.0 as u32, d.Format, format, unordered)
}

fn fits_known(flags: u32, own_format: DXGI_FORMAT, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32 != 0
    } else {
        flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 as u32 == 0
    };
    let own = own_format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    // A typed unordered view in a format the host cannot store to (such as
    // B5G5R5A1_UNORM on some drivers) removes the device when made: keep the
    // slot null instead. Check the format the view is actually made in.
    let made_format = if view == 0 || !typeless { own } else { view };
    if unordered && !(view == 0 && typeless) && !typed_store(made_format) {
        once!(view = made_format, own, "an unordered view in a format the host cannot store");
        return false;
    }
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = own_format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = own_format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Renderer port 5 ([`crate::port_cbv`]): the constant buffer of `size` bytes
/// at `gpu` of `buffer` as a constant buffer view at `at` where it can be (on
/// 256 bytes; else a null one) and a raw view of its bytes at `twin`, which
/// translated shaders read. `false` (nothing made): not on 16 bytes.
fn constant_twinned(
    buffer: &ID3D12Resource,
    gpu: u64,
    size: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> bool {
    let Some(host) = host() else { return false };
    // SAFETY: a live buffer.
    let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
    let Some(offset) = gpu.checked_sub(base).filter(|&o| o < width && crate::port_cbv::raw_ok(o)) else {
        return false;
    };
    let room = width - offset;
    let cbv = if gpu.is_multiple_of(256) && room >= 256 {
        D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size).min((room & !255) as u32),
        }
    } else {
        D3D12_CONSTANT_BUFFER_VIEW_DESC::default()
    };
    let bytes = u64::from(constant_bytes(size)).min(room) & !3;
    // SAFETY: slots of our heaps; the ranges lie in the live buffer.
    crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_CBV);
    unsafe {
        host.device.CreateConstantBufferView(Some(&cbv), at);
        if let Some(twin) = twin {
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: offset / 4,
                        NumElements: (bytes / 4) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            if bytes == 0 {
                null_buffer_view(twin);
            } else {
                crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_SRV);
                host.device.CreateShaderResourceView(buffer, Some(&raw), twin);
            }
            crate::port_cbv::twinned();
        }
    }
    true
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    make_twinned_with_shadows(view, at, twin).map(|(kept, _)| kept)
}

fn make_twinned_with_shadows(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<(Kept, [Option<std::sync::Arc<crate::shadow::Shadow>>; 2])> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if crate::port_cbv::on() {
                // Renderer port 5: shaders read constant buffers as raw bytes
                // through the twin; a constant buffer view there would be read
                // raw, with no end on AMD.
                return constant_twinned(&shadow.buffer, gpu, size, at, twin)
                    .then(|| (Some(shadow.buffer.clone()), [Some(shadow), None]));
            }
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some((Some(shadow.buffer.clone()), [Some(shadow), None]))
        }
        View::Shader(resource, desc) => {
            if let Some(d_words) = desc
                && d_words[1] == RTAS_VIEW_DIM
                && dxr_supported_host()
            {
                let xbox_va = u64::from(d_words[4]) | (u64::from(d_words[5]) << 32);
                let pc_gpuva = if crate::rtas::rt_mode().uses_dxr() {
                    crate::rtas::lookup_pc_tlas_gpuva(xbox_va)
                } else {
                    0
                };
                write_rtas_srv_at(device, pc_gpuva, at);
                return Some((None, [None, None]));
            }
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let own_format = DXGI_FORMAT(copy.desc_format());
                let own_mips = u32::from(copy.desc_mips());
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits_known(copy.flags(), own_format, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own_format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, own_mips);
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    from_base(desc, copy.base, own_mips);
                }
                // Made whole from the store: all its levels.
                let prefilled = copy.prefilled.load(std::sync::atomic::Ordering::Relaxed);
                if prefilled > 0
                    && let Some(desc) = &mut desc
                {
                    show_prefilled(desc, prefilled);
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some((Some(texture.clone()), [None, None]))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, twin)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some((Some(texture.clone()), [None, None]))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, [None, None]))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words, crate::sampler::aniso_point_mip(device));
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, [None, None]))
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at).map(|kept| (kept, [None, None]));
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if address != 0 {
                    if *unordered {
                        once!(address, ?resource, ?desc, "could not resolve placed texture UAV");
                    } else {
                        once!(address, ?resource, ?desc, "could not resolve placed texture SRV");
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin)
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin)
            }
        }
    }
}

/// The view `desc` of a host copy whose levels below `levels` the store
/// filled (`crate::texstore`): from level 0, if it showed from one of them.
fn show_prefilled(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, levels: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: the member its dimension says.
    let t = unsafe { &mut desc.Anonymous.Texture2D };
    if t.MostDetailedMip == 0 || t.MostDetailedMip > levels {
        return;
    }
    if t.MipLevels != u32::MAX {
        t.MipLevels += t.MostDetailedMip;
    }
    t.MostDetailedMip = 0;
    t.ResourceMinLODClamp = 0.0;
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32, own_mips: u32) {
    let clamp_mips = |most: &mut u32, levels: &mut u32, lod: &mut f32| {
        let lost = base.saturating_sub(*most);
        *most = most.saturating_sub(base);
        if own_mips > 0 {
            *most = (*most).min(own_mips - 1);
        }
        if *levels != u32::MAX {
            *levels = levels.saturating_sub(lost).max(1);
            if own_mips > 0 {
                *levels = (*levels).min(own_mips.saturating_sub(*most)).max(1);
            }
        }
        *lod = (*lod - base as f32).max(0.0);
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2D };
            clamp_mips(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2DArray };
            clamp_mips(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        _ => {}
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed`]); `bits` is room. False when a page
    /// of them could not be read: those before it are done, the others
    /// stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `count` records last seen from slot `first` on (fewer where the
    /// heap ends).
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has any of
    /// these slots.
    pub(crate) unsafe fn seen(&self, first: u32, count: usize) -> &[u8] {
        let at = (first as usize * self.step).min(self.len);
        let len = (count * self.step).min(self.len - at);
        // SAFETY: within the records held; the caller's slots alone.
        unsafe { std::slice::from_raw_parts(self.at.add(at), len) }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// Resolve both view types through the same placed resource. UAV words use
/// a different union layout and must never be interpreted as SRV mip limits.
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(unordered, resource, desc) = view else {
        return None;
    };
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let allow_uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
    if resource[0] == BUFFER || address == 0 || (*unordered && resource[12] & allow_uav == 0) {
        return None;
    }
    let texture = crate::resource::texture_at(address, resource)? as usize;
    let words = Some(desc[..10].try_into().ok()?);
    if *unordered {
        Some(View::Unordered(texture, 0, words))
    } else {
        crate::resource::want_level(texture as crate::object::This, crate::resource::first_mip(desc));
        Some(View::Shader(texture, words))
    }
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Ray-tracing acceleration structure (`ViewDimension == 11`): emit a legal
        // null RTAS SRV (`Location = 0`), never a null 2D texture.
        View::Shader(_, Some(desc)) if desc[1] == RTAS_VIEW_DIM => {
            if dxr_supported_host() {
                write_rtas_srv_at(&host.device, 0, at);
                return;
            }
            return null_view(at);
        }
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// `VICTORY_NULL_COPIED=1` (ported from eikkapine/victory-amd PR #74 and extended
/// to cover `null_like` texture dimensions `2..=10`): null descriptors are created
/// once in a non-shader-visible CPU heap and copied with `CopyDescriptorsSimple`
/// instead of calling `CreateShaderResourceView(null)` on every slot.
fn null_copied() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NULL_COPIED").is_some_and(|v| v == "1"))
}

/// Pre-built null descriptors in a leaked CPU-only heap:
/// slot 0 = raw buffer, slots 1..=9 = texture dimensions `2..=10` (slot 3 = 2D).
fn staged_nulls() -> Option<(usize, usize)> {
    static NULLS: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *NULLS.get_or_init(|| {
        let host = host()?;
        // SAFETY: plain 10-slot CPU heap creation; kept alive for the process.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 10,
                    ..Default::default()
                })
                .ok()?;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            make_null_buffer_view(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start });
            for dim in 2u32..=10 {
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + (dim as usize - 1) * step };
                if dim == 4 {
                    make_null_view(h);
                } else {
                    make_null_like_dim(dim, h);
                }
            }
            std::mem::forget(heap);
            Some((start, step))
        }
    })
}

/// Returns the pre-built CPU descriptor handle for `slot_idx` when `VICTORY_NULL_COPIED=1`.
#[inline]
fn staged_null_handle(slot_idx: usize) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    if !null_copied() {
        return None;
    }
    let (start, step) = staged_nulls()?;
    Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + slot_idx * step })
}

/// Copies a pre-built null descriptor (`slot_idx`: 0 = raw buffer, 1..=9 = dim 2..=10) to `at`.
#[inline]
fn copy_null_slot(at: D3D12_CPU_DESCRIPTOR_HANDLE, slot_idx: usize) -> bool {
    let (Some(host), Some(from)) = (host(), staged_null_handle(slot_idx)) else {
        return false;
    };
    // SAFETY: valid destination slot and kept CPU staging null descriptor.
    unsafe { host.device.CopyDescriptorsSimple(1, at, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    true
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if copy_null_slot(at, 0) {
        return;
    }
    make_null_buffer_view(at);
}

fn make_null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if words[1] == RTAS_VIEW_DIM
        && dxr_supported_host()
        && let Some(host) = host()
    {
        write_rtas_srv_at(&host.device, 0, at);
        return;
    }
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    if copy_null_slot(at, words[1] as usize - 1) {
        return;
    }
    make_null_like_dim(words[1], at);
}

fn make_null_like_dim(dim: u32, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = dim;
    match dim {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if copy_null_slot(at, 3) {
        return;
    }
    make_null_view(at);
}

fn make_null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Raw views (constant buffers are made raw too) start on 16 bytes of
    /// their host copy, other views on their element: the host refuses a
    /// raw view 4, 8 or 12 bytes past a 16-byte boundary and removes the
    /// device (`DXGI_ERROR_INVALID_CALL`).
    #[test]
    fn raw_views_start_on_16_bytes_of_their_copy() {
        let uav = |format, stride, flags| {
            View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]))
        };
        let srv = |flags| View::Shader(0, Some([0, 1, 5768, 0, 0, 0, 64, 0, flags, 0]));
        for (view, raw) in [
            (uav(0, 0, 1), true),
            (srv(1), true),
            (View::Constant(0x1008, 256), true),
            (uav(12, 0, 0), false),
            (uav(0, 16, 0), false),
            (srv(0), false),
        ] {
            assert_eq!(view_raw(&view), raw, "{view:?}");
        }
        assert_eq!(copy_alignment(4, true), 16);
        assert_eq!(copy_alignment(4, false), 4);
        assert_eq!(copy_alignment(12, false), 12);
        assert_eq!(copy_alignment(32, true), 32);
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 2, 16, 0, true, 128));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 4, 16, 0, true, 128));
    }

    #[test]
    fn typed_store_checks_host_uav_format_support() {
        let Some(host) = host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_B5G5R5A1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid test resource query.
        if unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut tex,
            )
        }
        .is_ok()
        {
            let tex = tex.unwrap();
            let mut f = DXGI_FORMAT_B5G5R5A1_UNORM;
            let expected = typed_store(DXGI_FORMAT_B5G5R5A1_UNORM.0 as u32);
            assert_eq!(fits(&tex, Some(&mut f), true), expected);
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        }
    }

    /// Every host sampler heap backs all 2,048 hardware descriptors and
    /// reserves slot 2,047 as a null sentinel so `umin(index, 2047)` in
    /// `victory-shader` never reads past smaller title sampler heaps.
    #[test]
    fn sampler_heaps_back_2048_slots_and_reserve_null_sentinel() {
        let Some(small) = HostHeap::new(true, 16) else { return };
        // SAFETY: live heap query.
        assert_eq!(unsafe { small.heap.GetDesc().NumDescriptors }, 2048);
        assert_eq!(small.count, 16);
        let Some(full) = HostHeap::new(true, 2048) else { return };
        // SAFETY: live heap query.
        assert_eq!(unsafe { full.heap.GetDesc().NumDescriptors }, 2048);
        assert_eq!(full.count, 2047);
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            from_base(&mut desc, 3, 10);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
    }

    /// 2D textures and arrays have a neutral stand-in, others a null view.
    #[test]
    fn a_texture_not_there_yet_has_a_neutral_stand_in() {
        let Some(host) = host() else { return };
        // SAFETY: plain heap creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let view = |dimension| View::Shader(0, Some([98, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
            assert!(neutral_for(&view(4), at).is_some());
            assert!(neutral_for(&view(5), at).is_some());
            assert!(neutral_for(&view(9), at).is_none());
            assert!(neutral_for(&view(8), at).is_none());
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn placed_texture_uav_writes_reach_the_readable_resource() {
        let Some(host) = host() else {
            eprintln!("skipping placed texture readback: no D3D12 device");
            return;
        };
        // The placed-resource registry retains this allocation for the run.
        let backing = Box::leak(Box::new([0u32; 64 * 64]));
        let address = backing.as_ptr() as u64;
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 42, 1, 0, 0, 4, 0];
        let placed = |write: bool, address: u64| {
            let mut words = [0; 16];
            words[0] = 42; // R32_UINT
            words[1] = 4; // TEXTURE2D
            if !write {
                words[2] = 5768;
                words[5] = 1;
            }
            words[10] = address as u32;
            words[11] = (address >> 32) as u32;
            View::Placed(write, resource, words)
        };
        assert!(placed_texture(&placed(true, 0)).is_none());
        assert!(placed_texture(&placed(false, 0)).is_none());
        let writable = placed(true, address);
        let readable = placed(false, address);
        let View::Placed(_, mut read_only, words) = writable.clone() else { unreachable!() };
        read_only[12] = 0;
        assert!(placed_texture(&View::Placed(true, read_only, words)).is_none());
        assert!(!writable.defer_until_use());
        assert!(readable.defer_until_use());
        let heap = HostHeap::new(false, 2).unwrap();
        // D3D12 clears need a CPU-only descriptor as well as the visible one.
        // SAFETY: both descriptors name the same live texture. The readback
        // is mapped only after the list has finished.
        unsafe {
            let cpu: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            }).unwrap();
            let handle = cpu.GetCPUDescriptorHandleForHeapStart();
            let written = make(&writable, handle).unwrap().unwrap();
            let mut slot = [0u64; 4];
            let slot = slot.as_mut_ptr() as u64;
            crate::descriptor::create_placed_uav(std::ptr::null(), &resource, &words, slot);
            heap.mirror(0, slot, false);
            assert_eq!(heap.shows(0, &written), Some(true));
            let read = make(&readable, heap.cpu(1)).unwrap().unwrap();
            assert_eq!(written, read);
            let list = host.new_list().unwrap();
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let cmds = &list.list;
            cmds.ResourceBarrier(&[crate::host::transition(&written, D3D12_RESOURCE_STATE_COMMON, uav)]);
            cmds.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            let value = 0x735a_981d;
            cmds.ClearUnorderedAccessViewUint(heap.gpu_handle(0), handle, &written, &[value; 4], &[]);
            cmds.ResourceBarrier(&[crate::host::transition(&read, uav, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let (buffer, footprint) = crate::capture::read_back(&host.device, cmds, &read).unwrap();
            list.close();
            host.execute(&[&list]);
            host.device.GetDeviceRemovedReason().unwrap();
            let mut data = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut data)).unwrap();
            for row in 0..64 {
                let offset = footprint.Offset as usize + row * footprint.Footprint.RowPitch as usize;
                let start = data.cast::<u8>().add(offset).cast::<u32>();
                assert!(std::slice::from_raw_parts(start, 64).iter().all(|&pixel| pixel == value));
            }
            buffer.Unmap(0, None);
        }
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A texture filled with less than was mapped is looked at again, but
    /// not for ever: memory that is shown and cannot be read ends it, and a
    /// filling that got everything starts the count anew.
    #[test]
    fn a_short_filling_is_looked_at_again_a_few_times() {
        // An address no other test names.
        let start = 0x7fee_1234_0000u64;
        let pending = || super::SHORT.lock().unwrap().0.remove(&start);
        for _ in 0..super::SHORT_IN_A_ROW {
            super::read_short(start);
            assert!(pending());
        }
        super::read_short(start);
        assert!(!pending());
        super::read_all(start);
        super::read_short(start);
        assert!(pending());
        super::read_all(start);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    #[test]
    fn ranges_that_touch_are_one() {
        let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
        join(&mut ranges);
        assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
        join(&mut ranges);
        assert_eq!(ranges.len(), 3);
    }

    /// A view's title address goes after the strides, at two dwords per
    /// slot; a view that is no buffer's, and none, enter 0.
    #[test]
    fn view_addresses_follow_the_strides() {
        use victory_shader::emit::{SLOT_STRIDES_BYTES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        let mut table = vec![0xdead_beefu32; SLOT_STRIDES_BYTES as usize / 4];
        let data = table.as_mut_ptr() as usize;
        // A ray-tracing structure's view: its address in words 4 and 5.
        const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        let mut desc = [0u32; 10];
        (desc[1], desc[4], desc[5]) = (STRUCTURE, 0x1234_5600, 0x42);
        let view = View::Shader(0, Some(desc));
        assert_eq!(view_address(&view), Some(0x42_1234_5600));
        write_view_address(data, 7, Some(&view));
        write_view_address(data, 8, None);
        write_view_address(data, SLOT_STRIDES_COUNT - 1, Some(&view));
        // Past the table: nothing written.
        write_view_address(data, SLOT_STRIDES_COUNT, Some(&view));
        let at = VIEW_ADDRESSES as usize / 4;
        assert_eq!(table[at + 14..at + 18], [0x1234_5600, 0x42, 0, 0]);
        assert_eq!(table[at + 12..at + 14], [0xdead_beef; 2], "slot 6 untouched");
        let last = at + 2 * (SLOT_STRIDES_COUNT as usize - 1);
        assert_eq!(table[last..], [0x1234_5600, 0x42]);
        assert_eq!(table[..at].iter().filter(|&&w| w != 0xdead_beef).count(), 0, "the strides untouched");
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
    }

    /// What may stand for a texture that is not there yet: one of its kind in
    /// another place or size; another one only if asked; nothing a shader
    /// cannot read in its place.
    #[test]
    fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut twice = texture;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = texture;
        square[6] = 512;
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
            assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
        }
    }

    /// A constant buffer view larger than the host takes is cut to what it
    /// takes: the device, which such a view removes, stays.
    #[test]
    fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // SAFETY: a plain device query.
        let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
        // Made first: an allocation that fails on a removed device must not
        // end the test early.
        let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for size in [969_472u32, 896_256] {
            assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
            assert!(alive(), "a view of {size} bytes");
        }
        // SAFETY: a live upload buffer.
        heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472);
        assert!(alive(), "a view of the list's own memory");
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The raw twin of a view shows the same bytes: typed and structured ones
    /// that begin on 16 bytes, whole dwords, none past the buffer.
    #[test]
    fn raw_twins_show_the_views_bytes() {
        let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
        assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
        // the last dword would reach past the buffer
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
        assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
        assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
        // where no raw view begins: from the 16 bytes below
        assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
    }

    /// What a slot is made as is made beside the heap and copied in whole: the
    /// slot's descriptor is the one the view has, and each thread makes its
    /// own.
    #[test]
    fn views_are_made_beside_the_heap_and_copied_in() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
            return;
        };
        assert_ne!(a.ptr, b.ptr);
        assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let index = heap.dynamic(1).unwrap();
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        // Descriptors are the driver's own: a copy holds the bytes made
        // beside the heap (WARP's point to an object of their own, made anew
        // each time), or those of the same view made in place (AMD's name
        // the slot they are in, and change as they are copied in).
        let copied_as_made = |made_in_place: &dyn Fn()| {
            let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
            made_in_place();
            slot == beside || slot == bytes(heap.cpu(index))
        };
        heap.raw_at(index, &buffer, 64, 1024);
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 64 / 4,
                    NumElements: 1024 / 4,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        let raw = || unsafe { host.device.CreateShaderResourceView(&buffer, Some(&desc), heap.cpu(index)) };
        assert!(copied_as_made(&raw), "copied as it was made");
        heap.null_raw_at(index);
        assert!(copied_as_made(&|| null_buffer_view(heap.cpu(index))), "another view since, copied as it was made");
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A raw view moved on by some dwords says so in its descriptor, on a
    /// card whose descriptors are what we take them for; on another nothing
    /// is changed.
    #[test]
    fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
        let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 8,
                    NumElements: 100,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: this thread's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
            buffer.GetGPUVirtualAddress() + 32
        };
        let words = || {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let before = words();
        assert!(!move_raw(at, start + 16, 400, 8), "another address");
        assert!(!move_raw(at, start, 404, 8), "another size");
        assert!(!move_raw(at, start, 400, 400), "nothing left");
        assert_eq!(words(), before);
        if move_raw(at, start, 400, 8) {
            let moved = words();
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            assert_eq!(words(), before);
        }
    }

    /// Views that begin where no host view can: raw ones off 16 bytes,
    /// structured ones off their elements (and off 16 bytes, where they are
    /// made raw), typed ones off theirs.
    #[test]
    fn views_off_their_elements_are_told() {
        // the colour table bakes' parameter block: raw, 8 bytes into its window
        assert!(off_elements(8, 0, true, 4, true));
        assert!(!off_elements(0, 0, true, 4, true));
        assert!(!off_elements(48, 0, true, 4, true));
        // 456-byte elements: at one of them, on 16 bytes, at neither
        assert!(!off_elements(456, 456, false, 0, true));
        assert!(!off_elements(32, 456, false, 0, true));
        assert!(off_elements(100, 456, false, 0, true));
        // A typed view of 12-byte elements on 16 bytes and not on an element.
        assert!(off_elements(23_702_896, 0, false, 12, true));
        assert!(!off_elements(48, 0, false, 12, true));
        assert!(!off_elements(12, 0, false, 4, true));
        assert!(off_elements(12, 0, false, 8, true));
        // With no raw twin, a structured view is read as raw at its own slot.
        assert!(off_elements(56, 56, false, 0, false));
        assert!(!off_elements(56, 56, false, 0, true));
        assert!(!off_elements(112, 56, false, 0, false));
    }

    /// Such a view is made on a copy of its own bytes, and that copy is the one
    /// brought up to date for it; another's is its buffer's.
    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let memory = vec![0u64; 1 << 13];
        let start = (memory.as_ptr() as u64).next_multiple_of(4096);
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Memory placed at `address`, seen as the title passes it: raw, 32
        // dwords, or four 456-byte elements.
        let view = |address: u64, raw: bool| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            let words = if raw {
                [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
            } else {
                [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
            let v = view(start + off, raw);
            assert_eq!(width(&v), len.next_multiple_of(256));
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
        }
        // Register the backing range so the host copy starts at `start`,
        // independent of the loose memory window that contains the allocation.
        let mut v = view(start, false);
        let View::Placed(_, _, desc) = &mut v else { unreachable!() };
        desc[4] = 1; // FirstElement, at byte offset 456 in the copy
        desc[6] = 3; // NumElements
        let key = start as usize;
        crate::shadow::register(key, start, 4 * 456);
        let made = make(&v, at);
        let refreshed = buffer_copy(&v);
        crate::shadow::unregister(key, start);
        let made = made.expect("a view").expect("a buffer");
        let (copy, address, bytes) = refreshed.unwrap();
        assert_eq!((address, bytes), (start + 456, 3 * 456));
        assert_eq!(made, copy.buffer, "the descriptor and refresh share a copy");
        if victory_shader::emit::raw_views() == 0 {
            assert_eq!(copy.span(), (address, bytes));
            eprintln!("the structured slot without a raw twin uses a view-relative copy");
        } else {
            assert_eq!(copy.span(), (start, 4 * 456));
        }
        for (off, raw) in [(16, true), (32, false)] {
            let v = view(start + off, raw);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    #[test]
    fn a_descriptor_rewrite_clears_periodic_texture_rechecks() {
        let mut queue = TextureQueue::default();
        queue.written(1, 1, 1, false);
        let write = queue.due(1, 1)[0].1;
        let checked = TextureRecheck {
            address: 0x10000,
            bytes: 0x2000,
            fingerprint: 1,
            unchanged_looks: 4,
            uploaded: 1,
            changed_in_place: true,
        };
        queue.recheck(1, write, 401, checked);
        assert!(queue.due(400, 1).is_empty());
        assert_eq!(queue.due(401, 1), [(1, write)]);
        assert_eq!(queue.checked(1, write), Some(checked));

        queue.written(1, 402, 402, false);
        let new_write = queue.due(402, 1)[0].1;
        queue.recheck(1, write, 801, checked);
        assert_eq!(queue.due(402, 1), [(1, new_write)]);
        assert_eq!(queue.checked(1, new_write), None);
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// Small Scarlett textures (`256B_*` / `LINEAR`, 256-byte aligned) packed
    /// directly adjacent (`old_end == start`) within 4 KiB of each other do not
    /// overlap and must never evict each other under `Rule::Start`.
    #[test]
    fn packed_small_adjacent_textures_do_not_evict_each_other() {
        let mut spans = Spans::default();
        let base = 0x5_5589_7200u64;
        // 2,560-byte adjacent textures (exact pattern from open-world log).
        for i in 0..8u64 {
            let start = base + i * 0xa00;
            assert!(spans.note(100 + i as u32, start, start + 0xa00, true).is_empty());
        }
        // 256-byte adjacent textures.
        let tiny = 0x6_4308_cb00u64;
        for i in 0..16u64 {
            let start = tiny + i * 0x100;
            assert!(spans.note(200 + i as u32, start, start + 0x100, true).is_empty());
        }
        assert_eq!(spans.by_slot.len(), 24);
        // Replacing one tiny texture at its exact start with a different size evicts only it.
        assert_eq!(spans.note(300, tiny + 0x300, tiny + 0x380, true), [203]);
        assert_eq!(spans.by_slot.len(), 24);
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A write of no placed texture view forgets the slot in the spans
    /// whether it goes by their lock or not (`spans_quick`): slots that are
    /// in them stay marked, also one another's view made stale.
    #[test]
    fn writes_of_other_views_leave_the_spans_as_under_their_lock() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let marked = |slot: u32| heap.spanned.all(u64::MAX).contains(&slot);
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        assert!(marked(1) && !marked(2));
        // Slot 1 made stale by slot 2: out of `by_slot`, still in `first`.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert!(marked(1) && marked(2));
        assert!(heap.placed.lock().unwrap().first.contains_key(&1));
        // Written with no view: forgotten, under the lock, and unmarked.
        assert!(heap.note_buffer(1, None, false).is_empty());
        assert!(!marked(1) && !heap.placed.lock().unwrap().first.contains_key(&1));
        // A slot never in the spans: nothing there to change.
        assert!(heap.note_buffer(3, None, false).is_empty());
        assert!(heap.note_buffer(2, None, false).is_empty());
        let spans = heap.placed.lock().unwrap();
        assert!(spans.by_slot.is_empty() && spans.by_start.is_empty() && spans.first.is_empty());
        assert!(heap.spanned.all(u64::MAX).is_empty());
    }

    #[test]
    fn a_set_of_slots_holds_what_was_put_in() {
        let set = Slots::new(200);
        for slot in [199, 0, 64, 63, 130, 64] {
            set.put(slot);
        }
        assert_eq!(set.all(u64::MAX), [0, 63, 64, 130, 199]);
        assert_eq!(set.part::<2>(0), [0, 64, 130]);
        assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
        assert_eq!(set.take(), [0, 63, 130, 199]);
        assert!(set.take().is_empty());
    }

    #[test]
    fn spread_scan_visits_each_live_slot_in_its_original_part() {
        let set = Slots::new(201);
        let live: Vec<u32> = (0..201).filter(|slot| slot % 5 != 2).collect();
        for &slot in &live {
            set.put(slot);
        }
        for part in 0..16 {
            let expected: Vec<_> = live.iter().copied().filter(|slot| slot % 16 == part).collect();
            assert_eq!(set.part::<16>(part), expected);
        }
        assert!(set.part::<16>(16).is_empty());
        assert_eq!(set.take(), live);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(left, 2);
        heap.release(right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    #[test]
    fn dynamic_bits_handle_word_boundaries() {
        let mut bits = DynamicBits::new(200);
        // Take 0..63, leaving 63..200 free.
        bits.set_range(0, 63);
        // Run crossing word boundary 63..66 (3 slots).
        let at = bits.find_run(0, 3).unwrap();
        assert_eq!(at, 63);
        bits.set_range(at, 3);
        // Take 66..198, leaving 198..200 free (2 slots).
        bits.set_range(66, 132);
        assert_eq!(bits.find_run(66, 3), None);
        assert_eq!(bits.find_run(66, 2), Some(198));
        // Release 60..68 (8 slots) across word boundary and verify count.
        let freed = bits.clear_range(60, 68);
        assert_eq!(freed, 8);
        assert_eq!(bits.find_run(190, 8), Some(60));
        // Double-clear returns 0.
        assert_eq!(bits.clear_range(60, 68), 0);
    }
}

/// Stack-allocated batch of `(dst_slot, src_handle)` descriptor copies for a
/// dynamic table, flushed as contiguous `CopyDescriptors` runs. Uses
/// `MaybeUninit` so creating a batch per table does zero stack `memset`.
/// In `amd_direct` mode, both `amd_main` and `amd_twin` stage 32-byte hardware
/// descriptors in L1d so `flush` streams `amd_main` then `amd_twin` via single
/// batched AVX2 WC passes without interleaving WC stores with MRU/shadow loads.
/// 32-byte-aligned Struct-of-Arrays staging buffer for AMD direct GPU-BAR
/// descriptor writes (`amd_main` and `amd_twin`): eliminates 4B/slot padding
/// from AoS `(u32, [u8; 32])`, enables aligned 32B AVX2 loads, and unifies
/// `CBV` + `PlacedSrv` + `Texture` + `Null` into one contiguous 64B WC stream.
#[repr(align(32))]
struct AmdRecBuf {
    data: [std::mem::MaybeUninit<[u8; 32]>; CopyBatch::CAP],
    dst: [std::mem::MaybeUninit<u32>; CopyBatch::CAP],
    len: usize,
    /// True while every pushed slot satisfies `dst[i] == dst[0] + i`, enabling
    /// 64B-aligned 4×32B unrolled contiguous WC GPU-BAR streaming without per-slot
    /// destination lookups.
    contiguous: bool,
}

impl AmdRecBuf {
    #[inline]
    fn new() -> Self {
        Self {
            data: [const { std::mem::MaybeUninit::uninit() }; CopyBatch::CAP],
            dst: [const { std::mem::MaybeUninit::uninit() }; CopyBatch::CAP],
            len: 0,
            contiguous: true,
        }
    }

    #[inline(always)]
    fn note_dst(&mut self, idx: usize, dst: u32) {
        if idx > 0 {
            // SAFETY: `idx - 1` was written on the preceding push.
            let prev = unsafe { self.dst[idx - 1].assume_init() };
            if dst != prev.wrapping_add(1) {
                self.contiguous = false;
            }
        }
        self.dst[idx].write(dst);
    }

    #[inline(always)]
    fn push_qwords(&mut self, dst: u32, q0: u64, q1: u64) {
        debug_assert!(self.len < CopyBatch::CAP);
        let idx = self.len;
        self.note_dst(idx, dst);
        // SAFETY: `self.data[idx]` is 32-byte aligned (`#[repr(align(32))]`).
        unsafe {
            let p = self.data[idx].as_mut_ptr().cast::<u64>();
            p.write(q0);
            p.add(1).write(q1);
            p.add(2).write(0);
            p.add(3).write(0);
        }
        self.len = idx + 1;
    }

    #[inline(always)]
    fn push_bytes(&mut self, dst: u32, rec: [u8; 32]) {
        debug_assert!(self.len < CopyBatch::CAP);
        let idx = self.len;
        self.note_dst(idx, dst);
        self.data[idx].write(rec);
        self.len = idx + 1;
    }

    #[inline(always)]
    unsafe fn push_from(&mut self, dst: u32, src_rec: usize) {
        debug_assert!(self.len < CopyBatch::CAP);
        let idx = self.len;
        self.note_dst(idx, dst);
        // SAFETY: `src_rec` is a valid 32B CPU descriptor slot and `self.data[idx]` is valid.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src_rec as *const u8,
                self.data[idx].as_mut_ptr().cast::<u8>(),
                32,
            );
        }
        self.len = idx + 1;
    }

    #[inline]
    fn flush_to(&mut self, rec_base: usize) {
        let len = self.len;
        if len == 0 {
            return;
        }
        let contiguous = self.contiguous;
        // SAFETY: indices `0..len` were initialized via `push_*`.
        let dsts: &[u32] = unsafe { std::slice::from_raw_parts(self.dst.as_ptr().cast(), len) };
        let recs: &[[u8; 32]] = unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast(), len) };
        CopyBatch::flush_amd_soa(rec_base, dsts, recs, contiguous);
        self.len = 0;
        self.contiguous = true;
    }
}

pub(crate) struct CopyBatch {
    amd_main: AmdRecBuf,
    amd_twin: AmdRecBuf,
    reloc_slots: [std::mem::MaybeUninit<crate::gpu_desc_reloc::XboxDescSlot>; Self::CAP],
    reloc_len: usize,
    main: [std::mem::MaybeUninit<(u32, D3D12_CPU_DESCRIPTOR_HANDLE)>; Self::CAP],
    main_len: usize,
    twins: [std::mem::MaybeUninit<(u32, D3D12_CPU_DESCRIPTOR_HANDLE)>; Self::CAP],
    twin_len: usize,
    twin_set_words: [(u32, u64); 4],
    twin_set_len: usize,
    twin_clear_words: [(u32, u64); 4],
    twin_clear_len: usize,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fast() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0); // 0 = uninit, 1 = no, 2 = yes
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    let yes = std::arch::is_x86_feature_detected!("avx2");
    STATE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
    yes
}

/// Env toggle (`VICTORY_SLICE4_SOA=0|1`, default `1`) for 64B paired AVX2 WC
/// coalescing in `CopyBatch::flush_amd_soa`; `=0` uses single-slot 32B streams.
#[cfg(target_arch = "x86_64")]
#[inline]
fn slice4_soa_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SLICE4_SOA").is_none_or(|v| v != "0"))
}

impl CopyBatch {
    const CAP: usize = 64;

    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            amd_main: AmdRecBuf::new(),
            amd_twin: AmdRecBuf::new(),
            reloc_slots: [const { std::mem::MaybeUninit::uninit() }; Self::CAP],
            reloc_len: 0,
            main: [const { std::mem::MaybeUninit::uninit() }; Self::CAP],
            main_len: 0,
            twins: [const { std::mem::MaybeUninit::uninit() }; Self::CAP],
            twin_len: 0,
            twin_set_words: [(0, 0); 4],
            twin_set_len: 0,
            twin_clear_words: [(0, 0); 4],
            twin_clear_len: 0,
        }
    }

    /// Buffers one GPU-relocatable 32-byte `XboxDescSlot` in this table's stack-local batch
    /// (`[XboxDescSlot; 64]`), flushing ONCE per table via `RelocBatchRing::enqueue_batch`
    /// (cutting `RwLock::read()` + CAS ops by 10x-32x).
    #[inline(always)]
    fn push_gpu_reloc(&mut self, heap: &HostHeap, slot: crate::gpu_desc_reloc::XboxDescSlot) {
        if self.reloc_len == Self::CAP {
            self.flush_gpu_reloc(heap);
        }
        self.reloc_slots[self.reloc_len].write(slot);
        self.reloc_len += 1;
    }

    #[inline]
    fn flush_gpu_reloc(&mut self, heap: &HostHeap) {
        let len = self.reloc_len;
        if len == 0 {
            return;
        }
        self.reloc_len = 0;
        let Some(ref entry) = heap.gpu_reloc else {
            return;
        };
        // SAFETY: indices `0..len` were initialized via `push_gpu_reloc`.
        let slice: &[crate::gpu_desc_reloc::XboxDescSlot] =
            unsafe { std::slice::from_raw_parts(self.reloc_slots.as_ptr().cast(), len) };
        if entry.engine.enqueue_batch(slice).is_none() {
            // Emergency ring-full fallback: write directly to CPU BAR so zero descriptors are lost.
            let native_cbv_256 = !crate::port_cbv::on() && crate::port_cbv::native_256_on();
            entry.flush_slice_cpu_fallback(slice, true, native_cbv_256);
            GPU_RELOC_CPU_FALLBACKS.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[inline]
    fn main_slice(&self) -> &[(u32, D3D12_CPU_DESCRIPTOR_HANDLE)] {
        // SAFETY: indices `0..self.main_len` were initialized via `.write(...)`.
        unsafe { std::slice::from_raw_parts(self.main.as_ptr().cast(), self.main_len) }
    }

    #[inline]
    fn twin_slice(&self) -> &[(u32, D3D12_CPU_DESCRIPTOR_HANDLE)] {
        // SAFETY: indices `0..self.twin_len` were initialized via `.write(...)`.
        unsafe { std::slice::from_raw_parts(self.twins.as_ptr().cast(), self.twin_len) }
    }

    #[inline]
    fn push_main(&mut self, heap: &HostHeap, dst: u32, src: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if self.main_len == Self::CAP {
            heap.copy_runs(self.main_slice());
            self.main_len = 0;
        }
        self.main[self.main_len].write((dst, src));
        self.main_len += 1;
    }

    #[inline]
    fn push_twin(&mut self, heap: &HostHeap, dst: u32, src: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if self.twin_len == Self::CAP {
            heap.copy_runs(self.twin_slice());
            self.twin_len = 0;
        }
        self.twins[self.twin_len].write((dst, src));
        self.twin_len += 1;
    }

    /// Streams a strictly contiguous run of 32B-aligned SoA descriptors to GPU-BAR,
    /// aligning an odd starting slot to a 64B WC cache-line boundary and then emitting
    /// unrolled 128B (2 full 64B WC cache lines) / 64B non-temporal bursts.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn flush_amd_soa_avx2_contig(rec_base: usize, first_dst: u32, recs: &[[u8; 32]]) {
        use std::arch::x86_64::{__m256i, _mm256_load_si256, _mm256_stream_si256};
        let len = recs.len();
        let mut src = recs.as_ptr().cast::<__m256i>();
        let mut dst = (rec_base + first_dst as usize * 32) as *mut __m256i;
        let mut rem = len;
        if rem > 0 && ((dst as usize) & 63) != 0 {
            // Align `dst` to a 64B WC cache-line boundary so subsequent pairs fill whole lines.
            // SAFETY: `src` and `dst` are 32B-aligned and `rem >= 1`.
            unsafe {
                let v0 = _mm256_load_si256(src);
                _mm256_stream_si256(dst, v0);
                src = src.add(1);
                dst = dst.add(1);
            }
            rem -= 1;
        }
        while rem >= 4 {
            // SAFETY: `src` and `dst` are 32B-aligned (`dst` is 64B-aligned) and `rem >= 4`.
            unsafe {
                let v0 = _mm256_load_si256(src);
                let v1 = _mm256_load_si256(src.add(1));
                let v2 = _mm256_load_si256(src.add(2));
                let v3 = _mm256_load_si256(src.add(3));
                _mm256_stream_si256(dst, v0);
                _mm256_stream_si256(dst.add(1), v1);
                _mm256_stream_si256(dst.add(2), v2);
                _mm256_stream_si256(dst.add(3), v3);
                src = src.add(4);
                dst = dst.add(4);
            }
            rem -= 4;
        }
        if rem >= 2 {
            // SAFETY: `src` and `dst` are 32B-aligned (`dst` is 64B-aligned) and `rem >= 2`.
            unsafe {
                let v0 = _mm256_load_si256(src);
                let v1 = _mm256_load_si256(src.add(1));
                _mm256_stream_si256(dst, v0);
                _mm256_stream_si256(dst.add(1), v1);
                src = src.add(2);
                dst = dst.add(2);
            }
            rem -= 2;
        }
        if rem == 1 {
            // SAFETY: `src` and `dst` are 32B-aligned and `rem == 1`.
            unsafe {
                let v0 = _mm256_load_si256(src);
                _mm256_stream_si256(dst, v0);
            }
        }
    }

    /// Streams sparse/gapped 32B-aligned SoA descriptors to GPU-BAR using aligned
    /// AVX2 loads and 64-byte paired non-temporal WC stores on 64B-aligned slot pairs.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn flush_amd_soa_avx2(rec_base: usize, dsts: &[u32], recs: &[[u8; 32]]) {
        use std::arch::x86_64::{__m256i, _mm256_load_si256, _mm256_stream_si256};
        let len = dsts.len();
        let mut i = 0usize;
        while i < len {
            let d0 = dsts[i];
            let p_addr = rec_base + d0 as usize * 32;
            if i + 1 < len && dsts[i + 1] == d0 + 1 && (p_addr & 63) == 0 {
                // 64B-aligned contiguous pair: emit one full 64-byte WC cache-line burst.
                // SAFETY: `recs` is 32B-aligned (`AmdRecBuf`) and `p_addr` is 64B-aligned.
                unsafe {
                    let v0 = _mm256_load_si256(recs.as_ptr().add(i).cast::<__m256i>());
                    let v1 = _mm256_load_si256(recs.as_ptr().add(i + 1).cast::<__m256i>());
                    let p = p_addr as *mut __m256i;
                    _mm256_stream_si256(p, v0);
                    _mm256_stream_si256(p.add(1), v1);
                }
                i += 2;
            } else {
                // SAFETY: `recs` and `rec_base` are 32B-aligned.
                unsafe {
                    let v0 = _mm256_load_si256(recs.as_ptr().add(i).cast::<__m256i>());
                    _mm256_stream_si256(p_addr as *mut __m256i, v0);
                }
                i += 1;
            }
        }
    }

    /// Streams 32B-aligned SoA descriptors to GPU-BAR one 32-byte slot at a time
    /// (`VICTORY_SLICE4_SOA=0` fallback, matching W30 single-slot WC streaming).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn flush_amd_soa_avx2_single(rec_base: usize, dsts: &[u32], recs: &[[u8; 32]]) {
        use std::arch::x86_64::{__m256i, _mm256_load_si256, _mm256_stream_si256};
        for (&dst, rec) in dsts.iter().zip(recs.iter()) {
            // SAFETY: `recs` and `rec_base` are 32B-aligned.
            unsafe {
                let v = _mm256_load_si256(rec.as_ptr().cast::<__m256i>());
                _mm256_stream_si256((rec_base + dst as usize * 32) as *mut __m256i, v);
            }
        }
    }

    #[inline]
    fn flush_amd_soa(rec_base: usize, dsts: &[u32], recs: &[[u8; 32]], contiguous: bool) {
        #[cfg(target_arch = "x86_64")]
        if rec_base.is_multiple_of(32)
            && (recs.as_ptr() as usize).is_multiple_of(32)
            && has_avx2_fast()
        {
            if slice4_soa_on() {
                if contiguous {
                    // SAFETY: runtime verified AVX2, 32B alignment, and `dsts[i] == dsts[0] + i`.
                    unsafe { Self::flush_amd_soa_avx2_contig(rec_base, dsts[0], recs) };
                } else {
                    // SAFETY: runtime verified AVX2 and 32-byte alignment of `rec_base` and `recs`.
                    unsafe { Self::flush_amd_soa_avx2(rec_base, dsts, recs) };
                }
            } else {
                // SAFETY: runtime verified AVX2 and 32-byte alignment of `rec_base` and `recs`.
                unsafe { Self::flush_amd_soa_avx2_single(rec_base, dsts, recs) };
            }
            return;
        }
        for (&dst, rec) in dsts.iter().zip(recs.iter()) {
            // SAFETY: `rec_base + dst * 32` is a verified 32-byte GPU-BAR slot.
            unsafe {
                std::ptr::copy_nonoverlapping(rec.as_ptr(), (rec_base + dst as usize * 32) as *mut u8, 32);
            }
        }
    }

    #[inline]
    fn flush_amd_main(&mut self, heap: &HostHeap) {
        if self.amd_main.len > 0 {
            if let Some(amd) = heap.amd_direct {
                self.amd_main.flush_to(amd.rec_base);
            } else {
                self.amd_main.len = 0;
            }
        }
    }

    #[inline]
    fn flush_amd_twin(&mut self, heap: &HostHeap) {
        if self.amd_twin.len > 0 {
            if let Some(amd) = heap.amd_direct {
                self.amd_twin.flush_to(amd.rec_base);
            } else {
                self.amd_twin.len = 0;
            }
        }
    }

    #[inline(always)]
    fn push_amd_main_qwords(&mut self, heap: &HostHeap, dst: u32, q0: u64, q1: u64) {
        if self.amd_main.len == Self::CAP {
            self.flush_amd_main(heap);
        }
        self.amd_main.push_qwords(dst, q0, q1);
    }

    #[inline(always)]
    fn push_amd_twin_qwords(&mut self, heap: &HostHeap, dst: u32, q0: u64, q1: u64) {
        if self.amd_twin.len == Self::CAP {
            self.flush_amd_twin(heap);
        }
        self.amd_twin.push_qwords(dst, q0, q1);
    }

    #[inline(always)]
    fn push_amd_main_bytes(&mut self, heap: &HostHeap, dst: u32, rec: [u8; 32]) {
        if self.amd_main.len == Self::CAP {
            self.flush_amd_main(heap);
        }
        self.amd_main.push_bytes(dst, rec);
    }

    #[inline(always)]
    fn push_amd_main_from(&mut self, heap: &HostHeap, dst: u32, src_rec: usize) {
        if self.amd_main.len == Self::CAP {
            self.flush_amd_main(heap);
        }
        // SAFETY: `src_rec` is a valid 32-byte CPU `ListViews` descriptor slot.
        unsafe { self.amd_main.push_from(dst, src_rec) };
    }

    #[inline(always)]
    fn push_amd_twin_bytes(&mut self, heap: &HostHeap, dst: u32, rec: [u8; 32]) {
        if self.amd_twin.len == Self::CAP {
            self.flush_amd_twin(heap);
        }
        self.amd_twin.push_bytes(dst, rec);
    }

    #[inline(always)]
    fn push_amd_twin_from(&mut self, heap: &HostHeap, dst: u32, src_rec: usize) {
        if self.amd_twin.len == Self::CAP {
            self.flush_amd_twin(heap);
        }
        // SAFETY: `src_rec` is a valid 32-byte CPU `ListViews` descriptor slot.
        unsafe { self.amd_twin.push_from(dst, src_rec) };
    }

    /// Paired 16B descriptor write for `PlacedSrv` (`main_rec == twin_rec`,
    /// upper 16 bytes zero) staged directly into `amd_main` and `amd_twin` in
    /// ascending slot order so mixed CBV/PlacedSrv/Texture tables coalesce into
    /// contiguous 64B GPU-BAR WC bursts.
    #[inline(always)]
    fn push_amd_pair_qwords(&mut self, heap: &HostHeap, index: u32, q0: u64, q1: u64) {
        self.push_amd_main_qwords(heap, index, q0, q1);
        self.push_amd_twin_qwords(heap, heap.raw + index, q0, q1);
    }

    #[inline]
    fn push_twin_set(&mut self, heap: &HostHeap, index: u32) {
        if index >= heap.twin_count {
            return;
        }
        if self.twin_clear_len != 0 {
            self.clear_pending_twin_clear(index);
        }
        let wi = index >> 6;
        let bit = 1u64 << (index & 63);
        if let Some(last) = self.twin_set_words[..self.twin_set_len].last_mut()
            && last.0 == wi
        {
            last.1 |= bit;
            return;
        }
        for entry in &mut self.twin_set_words[..self.twin_set_len] {
            if entry.0 == wi {
                entry.1 |= bit;
                return;
            }
        }
        if self.twin_set_len == self.twin_set_words.len() {
            self.flush_twin_sets(heap);
        }
        self.twin_set_words[self.twin_set_len] = (wi, bit);
        self.twin_set_len += 1;
    }

    #[inline]
    fn push_twin_clear(&mut self, heap: &HostHeap, index: u32) {
        if index >= heap.twin_count {
            return;
        }
        let wi = index >> 6;
        let bit = 1u64 << (index & 63);
        if let Some(last) = self.twin_clear_words[..self.twin_clear_len].last_mut()
            && last.0 == wi
        {
            last.1 |= bit;
            return;
        }
        for entry in &mut self.twin_clear_words[..self.twin_clear_len] {
            if entry.0 == wi {
                entry.1 |= bit;
                return;
            }
        }
        if self.twin_clear_len == self.twin_clear_words.len() {
            self.flush_twin_clears(heap);
        }
        self.twin_clear_words[self.twin_clear_len] = (wi, bit);
        self.twin_clear_len += 1;
    }

    #[inline]
    fn clear_pending_twin_set(&mut self, index: u32) -> bool {
        let wi = index >> 6;
        let bit = 1u64 << (index & 63);
        for entry in &mut self.twin_set_words[..self.twin_set_len] {
            if entry.0 == wi && (entry.1 & bit) != 0 {
                entry.1 &= !bit;
                return true;
            }
        }
        false
    }

    #[inline]
    fn clear_pending_twin_clear(&mut self, index: u32) -> bool {
        let wi = index >> 6;
        let bit = 1u64 << (index & 63);
        for entry in &mut self.twin_clear_words[..self.twin_clear_len] {
            if entry.0 == wi && (entry.1 & bit) != 0 {
                entry.1 &= !bit;
                return true;
            }
        }
        false
    }

    #[inline]
    fn flush_twin_sets(&mut self, heap: &HostHeap) {
        for &(wi, mask) in &self.twin_set_words[..self.twin_set_len] {
            if mask == 0 {
                continue;
            }
            if let Some(word) = heap.twins.get(wi as usize)
                && (word.load(std::sync::atomic::Ordering::Relaxed) & mask) != mask
            {
                word.fetch_or(mask, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.twin_set_len = 0;
    }

    #[inline]
    fn flush_twin_clears(&mut self, heap: &HostHeap) {
        for &(wi, mask) in &self.twin_clear_words[..self.twin_clear_len] {
            if mask == 0 {
                continue;
            }
            if let Some(word) = heap.twins.get(wi as usize)
                && (word.load(std::sync::atomic::Ordering::Relaxed) & mask) != 0
            {
                word.fetch_and(!mask, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.twin_clear_len = 0;
    }

    fn flush(&mut self, heap: &HostHeap) {
        self.flush_gpu_reloc(heap);
        self.flush_amd_main(heap);
        self.flush_amd_twin(heap);
        if self.main_len > 0 {
            heap.copy_runs(self.main_slice());
            self.main_len = 0;
        }
        if self.twin_len > 0 {
            heap.copy_runs(self.twin_slice());
            self.twin_len = 0;
        }
        self.flush_twin_sets(heap);
        self.flush_twin_clears(heap);
    }
}

/// Pre-resolved read/write target for `draw::readable_target`, cached on
/// [`ListView`] and `FreshTable` so hits skip `View::clone`, `placed_texture`
/// locks, and redundant `shadow::find` lookups.
#[derive(Clone)]
pub(crate) enum ReadTarget {
    None,
    Buffer {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    TextureSrv {
        resource: usize,
        first_mip: u32,
    },
    TextureUav {
        resource: usize,
    },
}

/// Borrowed view of [`ReadTarget`] returned by [`CachedReadTargets::get`] with
/// zero `Arc<Shadow>` clone/drop atomics.
#[derive(Clone, Copy)]
pub(crate) enum ReadTargetRef<'a> {
    None,
    Buffer {
        shadow: &'a std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    TextureSrv {
        resource: usize,
        first_mip: u32,
    },
    TextureUav {
        resource: usize,
    },
}

impl ReadTarget {
    #[inline]
    pub(crate) fn as_ref(&self) -> ReadTargetRef<'_> {
        match self {
            Self::None => ReadTargetRef::None,
            Self::Buffer { shadow, address, len } => ReadTargetRef::Buffer {
                shadow,
                address: *address,
                len: *len,
            },
            Self::TextureSrv { resource, first_mip } => ReadTargetRef::TextureSrv {
                resource: *resource,
                first_mip: *first_mip,
            },
            Self::TextureUav { resource } => ReadTargetRef::TextureUav { resource: *resource },
        }
    }
}

pub(crate) fn resolve_read_target(view: &View) -> ReadTarget {
    let placed = placed_texture(view);
    let v = placed.as_ref().unwrap_or(view);
    if let Some((shadow, address, len)) = buffer_copy(v) {
        return ReadTarget::Buffer { shadow, address, len };
    }
    match v {
        View::Shader(resource, desc) => {
            let first_mip = match (&placed, desc) {
                (Some(_), Some(d)) => crate::resource::first_mip(d),
                _ => 0,
            };
            ReadTarget::TextureSrv {
                resource: *resource,
                first_mip,
            }
        }
        View::Unordered(resource, _, _) => ReadTarget::TextureUav { resource: *resource },
        _ => ReadTarget::None,
    }
}

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed_into`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// True if this descriptor is a DXR RTAS SRV (`ViewDimension == 11`).
    pub(crate) rtas: bool,
    /// Stage (`compute == true` vs graphics `false`) that last stamped `ready`.
    pub(crate) ready_compute: bool,
    /// `0`: not a direct CBV; `1`: in-place CBV; `2`: card-backed shadow CBV
    /// (needs page-coalesced refresh once per epoch/write-gen).
    pub(crate) cbv_direct: u8,
    pub(crate) cbv_size: u32,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

struct ListView {
    /// Stored only for texture views (used to rebuild on `tex_epoch` change).
    view: Option<View>,
    /// Descriptor slot for the main view (slot 0 = permanent null CBV).
    main_at: u32,
    /// Descriptor slot for the raw twin (may equal `main_at` when `twin_same`).
    twin_at: u32,
    twin: bool,
    /// True only when this entry's secondary AMD descriptor (`lv_sec[main_at]`) is non-zero.
    has_sec: bool,
    kept: Kept,
    /// Buffer shadow(s) backing this cached descriptor (`[shadow, optional parent]`)
    /// so hits verify per-shadow `is_removed()` without wiping the whole cache.
    shadows: [Option<std::sync::Arc<crate::shadow::Shadow>>; 2],
    cbv_shadow: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u32)>,
    read_target: ReadTarget,
    listed: Listed,
    listed_recording: u64,
    tex_epoch: u64,
    /// `rtas::tlas_view_epoch()` captured before `lookup_pc_tlas_gpuva` for RTAS SRVs.
    tlas_epoch: u64,
    /// Last `shadow::buffers_removed()` generation this entry was verified against.
    checked_sg: u64,
    /// Last `descriptor::forget_gen()` generation this entry was verified against.
    checked_fg: u64,
}

impl ListView {
    #[inline]
    fn has_removed_shadow(&self) -> bool {
        self.shadows.iter().flatten().any(|s| s.is_removed())
    }
}

/// `[hits, misses, clears, content_hits, cbv_wraps]`
pub(crate) static LIST_VIEWS_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// `[cbv_hit, cbv_miss, placed_hit, placed_miss]`
pub(crate) static EPHEMERAL_MRU_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn list_views_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_VIEWS_FRAME").is_none_or(|v| v != "0"))
}

/// Per-thread batched counters for `note_buffer` (`PLACED_TEXTURE_SLOTS`,
/// `OBJECT_TEXTURE_SLOTS`, `SPANS_QUICK[0]`, `SPANS_QUICK[1]`) to avoid
/// cross-core `lock xadd` contention across `victory-thin` and `sync_heaps`.
#[inline]
fn note_buffer_stat_bump(idx: usize) {
    thread_local! {
        static LOCAL: std::cell::Cell<[u64; 5]> = const { std::cell::Cell::new([0; 5]) };
    }
    LOCAL.with(|c| {
        let mut v = c.get();
        v[idx] += 1;
        v[4] += 1;
        if v[4] >= 256 {
            use std::sync::atomic::Ordering::Relaxed;
            if v[0] != 0 {
                PLACED_TEXTURE_SLOTS.fetch_add(v[0], Relaxed);
            }
            if v[1] != 0 {
                OBJECT_TEXTURE_SLOTS.fetch_add(v[1], Relaxed);
            }
            if v[2] != 0 {
                SPANS_QUICK[0].fetch_add(v[2], Relaxed);
            }
            if v[3] != 0 {
                SPANS_QUICK[1].fetch_add(v[3], Relaxed);
            }
            v = [0; 5];
        }
        c.set(v);
    });
}

/// The descriptors a thread keeps warm across lists and frames
/// (`VICTORY_LIST_VIEWS_FRAME=1`), validated per-entry via lock-free
/// `is_view_live` and per-shadow `is_removed()`, with an L1 direct-mapped
/// `fast` front cache.
/// Per-table active borrow of this thread's [`ListViews`] cache.
pub(crate) struct ListViewsSession<'a> {
    views: &'a mut ListViews,
    recording: u64,
    cur_sg: u64,
    cur_fg: u64,
    cur_drain: u64,
    keep_across: bool,
}

/// Deduplicating collector for up to 8 weak `Shadow` references backing a cached
/// descriptor table (`FrameTableCache`), checking raw `Arc::as_ptr` BEFORE calling
/// `Arc::downgrade` so repeated slots referencing the same `primary_in_place` shadow
/// incur zero cross-core atomic RMW traffic.
pub(crate) const MAX_TABLE_SHADOWS: usize = 16;

pub(crate) struct TableShadowCollector {
    weaks: [Option<std::sync::Weak<crate::shadow::Shadow>>; MAX_TABLE_SHADOWS],
    ptrs: [*const crate::shadow::Shadow; MAX_TABLE_SHADOWS],
    len: u8,
    strict: bool,
    enabled: bool,
}

impl TableShadowCollector {
    #[inline]
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            weaks: [const { None }; MAX_TABLE_SHADOWS],
            ptrs: [std::ptr::null(); MAX_TABLE_SHADOWS],
            len: 0,
            strict: false,
            enabled,
        }
    }

    #[inline(always)]
    pub(crate) fn note(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        if !self.enabled || self.strict {
            return;
        }
        let ptr = std::sync::Arc::as_ptr(shadow);
        let len = self.len as usize;
        if len > 0 && self.ptrs[0] == ptr {
            return;
        }
        for i in 1..len {
            if self.ptrs[i] == ptr {
                return;
            }
        }
        if len < MAX_TABLE_SHADOWS {
            self.ptrs[len] = ptr;
            self.weaks[len] = Some(std::sync::Arc::downgrade(shadow));
            self.len = (len + 1) as u8;
        } else {
            self.strict = true;
        }
    }

    #[inline(always)]
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline(always)]
    pub(crate) fn mark_strict(&mut self) {
        if self.enabled {
            self.strict = true;
        }
    }

    #[inline]
    pub(crate) fn is_strict(&self) -> bool {
        self.strict
    }

    #[inline]
    pub(crate) fn weaks(&self) -> &[Option<std::sync::Weak<crate::shadow::Shadow>>] {
        &self.weaks[..self.len as usize]
    }

    #[inline]
    pub(crate) fn weaks_mut(&mut self) -> &mut [Option<std::sync::Weak<crate::shadow::Shadow>>] {
        &mut self.weaks[..self.len as usize]
    }
}

impl ListViewsSession<'_> {
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn make_listed_into(
        &mut self,
        heap: &HostHeap,
        list: &crate::host::HostList,
        words: [u32; 3],
        index: u32,
        epoch: u64,
        tested_depth: usize,
        compute: bool,
        kind_override: Option<victory_shader::native::ResourceType>,
        is_selected: bool,
        keep_in_heap: bool,
        table_sec_dirty: bool,
        table_twins_dirty: bool,
        batch: &mut CopyBatch,
    ) -> Option<(usize, Listed, Option<ReadTarget>)> {
        heap.make_listed_in_session(
            self,
            list,
            words,
            index,
            epoch,
            tested_depth,
            compute,
            kind_override,
            is_selected,
            keep_in_heap,
            table_sec_dirty,
            table_twins_dirty,
            batch,
        )
    }

    #[inline]
    pub(crate) fn note_listed_at(&mut self, idx: usize, listed: Listed) {
        if let Some(entry) = self.views.entries.get_mut(idx) {
            entry.listed = listed;
        }
    }

    #[inline]
    pub(crate) fn cbv_shadow_at(&self, idx: usize) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u32)> {
        self.views.entries.get(idx)?.cbv_shadow.clone()
    }

    /// Raw pointer identity of this worker's current `primary_in_place` shadow (`0` if none).
    #[inline]
    pub(crate) fn primary_in_place_ptr(&self) -> usize {
        self.views
            .primary_in_place
            .as_ref()
            .map_or(0, |p| std::sync::Arc::as_ptr(p) as usize)
    }

    /// Collects deduplicated weak handles for all buffer `Shadow`s backing `ListViews`
    /// entry `idx` into `shadows` without eager `Arc::downgrade` on duplicates.
    /// Returns `true` if at least one backing shadow was present on `idx`.
    #[inline]
    pub(crate) fn collect_entry_shadows(
        &self,
        idx: usize,
        shadows: &mut TableShadowCollector,
    ) -> bool {
        let Some(e) = self.views.entries.get(idx) else {
            return false;
        };
        let mut any = false;
        if let Some(ref s) = e.shadows[0] {
            shadows.note(s);
            any = true;
        }
        if let Some(ref s) = e.shadows[1] {
            shadows.note(s);
            any = true;
        }
        if let Some((ref s, _, _)) = e.cbv_shadow {
            shadows.note(s);
            any = true;
        }
        any
    }

    /// Issues a non-blocking L1/L2 software prefetch for the 64B `placed_keys`
    /// or `cbv_keys` directory cache line of the upcoming descriptor slot while
    /// the current slot executes, hiding L2/L3 miss latency across 5–6 workers.
    #[inline(always)]
    pub(crate) fn prefetch_slot_words(&self, words: [u32; 3]) {
        #[cfg(target_arch = "x86_64")]
        if words[0] == super::VIEW_TAG {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let kind = words[2] >> super::KIND_SHIFT;
            let key = ListViews::key(words);
            if kind == super::PLACED {
                let set = ListViews::placed_set(key);
                // SAFETY: `set < PLACED_MRU_SETS`; `_mm_prefetch` is a pure hint.
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(
                        self.views.placed_keys.as_ptr().add(set).cast::<i8>(),
                    );
                }
            } else if kind == super::CONSTANT {
                let set = ListViews::cbv_set(key);
                // SAFETY: `set < CBV_MRU_SETS`; `_mm_prefetch` is a pure hint.
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(
                        self.views.cbv_keys.as_ptr().add(set).cast::<i8>(),
                    );
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = words;
    }
}

type TexContentKey = (usize, Option<[u32; 10]>, u32, u32, u32);

const PLACED_MRU_WAYS: usize = 8;
const PLACED_MRU_SET_BITS: u32 = 13;
const PLACED_MRU_SETS: usize = 1 << PLACED_MRU_SET_BITS;
const PLACED_MRU_SLOTS: usize = PLACED_MRU_SETS * PLACED_MRU_WAYS;
const PLACED_LEN_IN_PLACE: u32 = 1 << 31;
const PLACED_LEN_IS_PRIMARY: u32 = 1 << 30;
const PLACED_LEN_MASK: u32 = 0x3FFF_FFFF;
const CBV_MRU_WAYS: usize = 8;
const CBV_MRU_SET_BITS: u32 = 12;
const CBV_MRU_SETS: usize = 1 << CBV_MRU_SET_BITS;
const CBV_MRU_SLOTS: usize = CBV_MRU_SETS * CBV_MRU_WAYS;
const SLAB_SHADOW_SETS: usize = 128;
const SLAB_SHADOW_WAYS: usize = 2;
const RECENT_SHADOWS_CAP: usize = 8;
const CBV_KIND_EMPTY: u8 = 0;
const CBV_KIND_IN_PLACE: u8 = 1;
const CBV_KIND_SHADOW: u8 = 2;
const CBV_KIND_NATIVE_256: u8 = 0x40;
const CBV_KIND_IS_PRIMARY: u8 = 0x80;

/// 64-byte cache-line-aligned 8-way key directory set so every AVX2 probe loads
/// exactly one L1/L2 cache line with zero cache-line splits.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct KeySet8([u64; 8]);

const _: () = assert!(std::mem::size_of::<KeySet8>() == 64);
const _: () = assert!(std::mem::align_of::<KeySet8>() == 64);

impl std::ops::Deref for KeySet8 {
    type Target = [u64; 8];
    #[inline(always)]
    fn deref(&self) -> &[u64; 8] {
        &self.0
    }
}

impl std::ops::DerefMut for KeySet8 {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u64; 8] {
        &mut self.0
    }
}

const PLRU8_AND: [u8; 8] = [
    0xFF,
    !0b000_1000,
    !0b000_0010,
    !0b001_0010,
    !0b000_0001,
    !0b010_0001,
    !0b000_0101,
    !0b100_0101,
];
const PLRU8_OR: [u8; 8] = [
    0b000_1011,
    0b000_0011,
    0b001_0001,
    0b000_0001,
    0b010_0100,
    0b000_0100,
    0b100_0000,
    0,
];

const PLRU8_VICTIM_LUT: [u8; 128] = {
    let mut lut = [0u8; 128];
    let mut b = 0usize;
    while b < 128 {
        lut[b] = if (b & 1) == 0 {
            if (b & 2) == 0 {
                ((b >> 3) & 1) as u8
            } else {
                2 + ((b >> 4) & 1) as u8
            }
        } else if (b & 4) == 0 {
            4 + ((b >> 5) & 1) as u8
        } else {
            6 + ((b >> 6) & 1) as u8
        };
        b += 1;
    }
    lut
};

#[inline(always)]
fn plru8_find_scalar(keys: &[u64; 8], key: u64) -> Option<usize> {
    if keys[0] == key {
        Some(0)
    } else if keys[1] == key {
        Some(1)
    } else if keys[2] == key {
        Some(2)
    } else if keys[3] == key {
        Some(3)
    } else if keys[4] == key {
        Some(4)
    } else if keys[5] == key {
        Some(5)
    } else if keys[6] == key {
        Some(6)
    } else if keys[7] == key {
        Some(7)
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn plru8_find_avx2(keys: &[u64; 8], key: u64) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_pd, _mm256_cmpeq_epi64, _mm256_loadu_si256,
        _mm256_movemask_pd, _mm256_set1_epi64x,
    };
    let needle = _mm256_set1_epi64x(key as i64);
    let ptr = keys.as_ptr().cast::<__m256i>();
    // SAFETY: `keys` is 64 bytes (`[u64; 8]`).
    let v0 = unsafe { _mm256_loadu_si256(ptr) };
    let v1 = unsafe { _mm256_loadu_si256(ptr.add(1)) };
    let m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v0, needle))) as u32;
    let m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v1, needle))) as u32;
    let mask = m0 | (m1 << 4);
    if mask != 0 {
        Some(mask.trailing_zeros() as usize)
    } else {
        None
    }
}

/// Probes an 8-way key directory (`64 B` = one full x86 cache line) for non-zero `key`
/// using AVX2 2×4-lane `vpcmpeqq` + `vmovmskpd` (1 predictable hit/miss branch vs 8).
#[inline(always)]
fn plru8_find(keys: &[u64; 8], key: u64) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fast() {
        // SAFETY: runtime verified AVX2.
        return unsafe { plru8_find_avx2(keys, key) };
    }
    plru8_find_scalar(keys, key)
}

/// Updates 7-bit tree-PLRU state (bit 0 = root half, bits 1..2 = quarter halves,
/// bits 3..6 = leaf pairs) branchlessly after accessing `way` in `0..8`.
#[inline(always)]
fn plru8_touch(bits: u8, way: usize) -> u8 {
    let w = way & 7;
    (bits & PLRU8_AND[w]) | PLRU8_OR[w]
}

/// Selects the first empty slot (`key == 0`) or the 7-bit tree-PLRU victim way
/// using AVX2 zero-lane detection + branchless 128B victim LUT.
#[inline(always)]
fn plru8_victim(keys: &[u64; 8], bits: u8) -> usize {
    if let Some(empty) = plru8_find(keys, 0) {
        empty
    } else {
        usize::from(PLRU8_VICTIM_LUT[usize::from(bits & 0x7F)])
    }
}

#[inline]
fn twin_mask_get(words: &[std::sync::atomic::AtomicU64], count: u32, index: u32) -> bool {
    if index >= count {
        return false;
    }
    let word = words[(index as usize) >> 6].load(std::sync::atomic::Ordering::Relaxed);
    (word & (1u64 << (index & 63))) != 0
}

#[inline]
fn twin_mask_set(words: &[std::sync::atomic::AtomicU64], count: u32, index: u32) {
    if index >= count {
        return;
    }
    let slot = &words[(index as usize) >> 6];
    let bit = 1u64 << (index & 63);
    if slot.load(std::sync::atomic::Ordering::Relaxed) & bit == 0 {
        slot.fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
fn twin_mask_take(words: &[std::sync::atomic::AtomicU64], count: u32, index: u32) -> bool {
    if index >= count {
        return false;
    }
    let slot = &words[(index as usize) >> 6];
    let bit = 1u64 << (index & 63);
    if slot.load(std::sync::atomic::Ordering::Relaxed) & bit == 0 {
        return false;
    }
    (slot.fetch_and(!bit, std::sync::atomic::Ordering::Relaxed) & bit) != 0
}

#[repr(align(64))]
struct PlacedMruEntry {
    key: u64,
    address: u64,
    ready_recording: u64,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    main_rec_q: [u64; 2],
    checked_sg: u32,
    ready_epoch: u32,
    len_u32: u32,
}

const _: () = assert!(std::mem::size_of::<PlacedMruEntry>() == 64);

impl PlacedMruEntry {
    const fn empty() -> Self {
        Self {
            key: 0,
            address: 0,
            ready_recording: 0,
            shadow: None,
            main_rec_q: [0u64; 2],
            checked_sg: 0,
            ready_epoch: 0,
            len_u32: 0,
        }
    }

    #[inline(always)]
    fn is_primary(&self) -> bool {
        (self.len_u32 & PLACED_LEN_IS_PRIMARY) != 0
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.key = 0;
        self.len_u32 = 0;
        self.shadow = None;
    }
}

#[repr(align(64))]
struct CbvMruEntry {
    key: u64,
    ready_recording: u64,
    address: u64,
    gpu: u64,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    checked_sg: u32,
    ready_epoch: u32,
    ready_wgen: u32,
    cbv_size: u32,
    twin_bytes: u32,
    main_cbv_blocks: u16,
    /// `CBV_KIND_EMPTY` = empty, `CBV_KIND_IN_PLACE` (`| CBV_KIND_IS_PRIMARY`
    /// with `shadow: None`), `CBV_KIND_SHADOW` = shadow CBV.
    kind: u8,
}

const _: () = assert!(std::mem::size_of::<CbvMruEntry>() == 64);

impl CbvMruEntry {
    const fn empty() -> Self {
        Self {
            key: 0,
            ready_recording: 0,
            address: 0,
            gpu: 0,
            shadow: None,
            checked_sg: 0,
            ready_epoch: 0,
            ready_wgen: 0,
            cbv_size: 0,
            twin_bytes: 0,
            main_cbv_blocks: 0,
            kind: CBV_KIND_EMPTY,
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.kind = CBV_KIND_EMPTY;
        self.key = 0;
        self.shadow = None;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    fn main_rec(&self, driver: &AmdDirectDriver) -> [u8; 32] {
        if self.main_cbv_blocks != 0
            && let Some((stride_hi, cbv_flags)) = driver.cbv_flags
        {
            make_amd_buffer_rec(
                self.gpu | stride_hi,
                u32::from(self.main_cbv_blocks),
                cbv_flags,
            )
        } else {
            driver.null_cbv_rec
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    fn twin_rec(&self, driver: &AmdDirectDriver) -> [u8; 32] {
        make_amd_buffer_rec(self.gpu, self.twin_bytes, driver.raw_srv_flags)
    }

    #[inline(always)]
    fn main_qwords(&self, driver: &AmdDirectDriver) -> Option<(u64, u64)> {
        if self.main_cbv_blocks != 0
            && let Some((stride_hi, cbv_flags)) = driver.cbv_flags
        {
            Some((
                self.gpu | stride_hi,
                u64::from(self.main_cbv_blocks) | (u64::from(cbv_flags) << 32),
            ))
        } else {
            None
        }
    }

    #[inline(always)]
    fn twin_qwords(&self, driver: &AmdDirectDriver) -> (u64, u64) {
        (
            self.gpu,
            u64::from(self.twin_bytes) | (u64::from(driver.raw_srv_flags) << 32),
        )
    }
}

struct CachedShadowSpan {
    start: u64,
    safe_end: u64,
    b_gen: u64,
    kept_rec: u64,
    kept_epoch: u64,
    checked_sg: u32,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
}

impl CachedShadowSpan {
    const fn empty() -> Self {
        Self {
            start: 0,
            safe_end: 0,
            b_gen: 0,
            kept_rec: 0,
            kept_epoch: 0,
            checked_sg: 0,
            shadow: None,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.start = 0;
        self.safe_end = 0;
        self.b_gen = 0;
        self.kept_rec = 0;
        self.kept_epoch = 0;
        self.checked_sg = 0;
        self.shadow = None;
    }
}

#[derive(Clone, Copy)]
enum FastShadowHit {
    Primary,
    Slab(u8, u8),
    Recent(u8),
}

#[inline(always)]
fn slab_shadow_set(address: u64) -> usize {
    (((address >> 21) ^ (address >> 29)) as usize) & (SLAB_SHADOW_SETS - 1)
}

const RELOC_RES_IN_PLACE: u32 = 1 << 0;
const RELOC_RES_IS_PRIMARY: u32 = 1 << 1;
const RELOC_RES_REBAR_DIRECT: u32 = 1 << 2;
const RELOC_RES_CLEAN_RO_SHADOW: u32 = 1 << 3;

#[derive(Clone, Copy)]
enum RelocResidentHit {
    Primary,
    Last,
    Page(u8),
}

/// One clean, GPU-page-table-resident Xbox VA range cached in [`GpuRelocTlsCache`]
/// so `write_ephemeral_direct` can emit `XboxDescSlot` straight into `CopyBatch`
/// with ZERO `shadow::find`, ZERO `cbv_mru`/`placed_mru`, and ZERO redundant `Shadow::refresh`.
struct GpuRelocResidentSlot {
    xbox_base: u64,
    xbox_safe_end: u64,
    xbox_len_end: u64,
    pc_gpuva_base: u64,
    bias: u64,
    shadow_id: u64,
    b_gen: u64,
    pt_epoch: u64,
    kept_rec: u64,
    kept_epoch: u64,
    refresh_rec: u64,
    refresh_epoch: u64,
    refresh_lo: u64,
    refresh_hi: u64,
    refresh_wgen: u32,
    checked_sg: u32,
    flags: u32,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
}

impl GpuRelocResidentSlot {
    const fn empty() -> Self {
        Self {
            xbox_base: 0,
            xbox_safe_end: 0,
            xbox_len_end: 0,
            pc_gpuva_base: 0,
            bias: 0,
            shadow_id: 0,
            b_gen: 0,
            pt_epoch: 0,
            kept_rec: 0,
            kept_epoch: 0,
            refresh_rec: 0,
            refresh_epoch: 0,
            refresh_lo: 0,
            refresh_hi: 0,
            refresh_wgen: 0,
            checked_sg: 0,
            flags: 0,
            shadow: None,
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.xbox_base = 0;
        self.xbox_safe_end = 0;
        self.xbox_len_end = 0;
        self.pc_gpuva_base = 0;
        self.bias = 0;
        self.shadow_id = 0;
        self.b_gen = 0;
        self.pt_epoch = 0;
        self.kept_rec = 0;
        self.kept_epoch = 0;
        self.refresh_rec = 0;
        self.refresh_epoch = 0;
        self.refresh_lo = 0;
        self.refresh_hi = 0;
        self.refresh_wgen = 0;
        self.checked_sg = 0;
        self.flags = 0;
        self.shadow = None;
    }

    #[inline(always)]
    fn matches(&self, pt_epoch: u64, cur_b_gen: u64, addr: u64, end: u64) -> bool {
        self.flags != 0
            && self.pt_epoch == pt_epoch
            && self.b_gen == cur_b_gen
            && addr >= self.xbox_base
            && end <= self.xbox_safe_end
    }
}

/// Per-thread L1 direct-mapped cache of `Shadow::id()` mappings AND clean GPU-resident
/// Xbox VA ranges (`primary` + `last` + 256-slot `(xbox_va >> 16)` page table) on `ListViews`
/// (`VICTORY_GPU_DESC_RELOC=1`), enabling zero-`shadow::find`, zero-lock, zero-BAR-write
/// descriptor batch emission in `write_ephemeral_direct`.
struct GpuRelocTlsCache {
    heap_id: u64,
    pt_epoch: u64,
    mapped_ids: [u64; Self::LEN],
    local_zero_find_hits: u32,
    primary_resident: GpuRelocResidentSlot,
    last_resident: GpuRelocResidentSlot,
    page_resident: Box<[GpuRelocResidentSlot; Self::PAGE_LEN]>,
}

impl GpuRelocTlsCache {
    const LEN: usize = 64;
    const PAGE_LEN: usize = 256;

    fn new() -> Self {
        let page_resident: Box<[GpuRelocResidentSlot]> = (0..Self::PAGE_LEN)
            .map(|_| GpuRelocResidentSlot::empty())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let page_resident: Box<[GpuRelocResidentSlot; Self::PAGE_LEN]> =
            page_resident.try_into().unwrap_or_else(|_| unreachable!());
        Self {
            heap_id: 0,
            pt_epoch: 0,
            mapped_ids: [0u64; Self::LEN],
            local_zero_find_hits: 0,
            primary_resident: GpuRelocResidentSlot::empty(),
            last_resident: GpuRelocResidentSlot::empty(),
            page_resident,
        }
    }

    #[inline(always)]
    fn bump_zero_find_hit(&mut self) {
        self.local_zero_find_hits += 1;
        if self.local_zero_find_hits >= 256 {
            self.flush_stats();
        }
    }

    #[inline]
    fn flush_stats(&mut self) {
        if self.local_zero_find_hits != 0 {
            GPU_RELOC_ZERO_FIND_HITS.fetch_add(
                u64::from(self.local_zero_find_hits),
                std::sync::atomic::Ordering::Relaxed,
            );
            self.local_zero_find_hits = 0;
        }
    }

    #[inline]
    fn clear_non_primary(&mut self) {
        self.last_resident.clear();
        for s in self.page_resident.iter_mut() {
            if s.flags != 0 {
                s.clear();
            }
        }
    }

    #[inline]
    fn clear_all(&mut self) {
        self.mapped_ids = [0u64; Self::LEN];
        self.primary_resident.clear();
        self.clear_non_primary();
    }

    #[inline(always)]
    fn remember(&mut self, heap_id: u64, pt_epoch: u64, shadow_id: u64) {
        if self.heap_id != heap_id || self.pt_epoch != pt_epoch {
            self.heap_id = heap_id;
            self.pt_epoch = pt_epoch;
            self.mapped_ids = [0u64; Self::LEN];
        }
        self.mapped_ids[(shadow_id as usize) & (Self::LEN - 1)] = shadow_id;
    }

    #[inline(always)]
    fn page_idx(xbox_va: u64) -> usize {
        ((xbox_va >> crate::gpu_desc_reloc::PAGE_SHIFT) as usize) & (Self::PAGE_LEN - 1)
    }

    #[inline(always)]
    fn lookup_resident(
        &self,
        heap_id: u64,
        pt_epoch: u64,
        cur_b_gen: u64,
        addr: u64,
        req_len: u64,
    ) -> Option<RelocResidentHit> {
        if self.heap_id != heap_id {
            return None;
        }
        let end = addr.checked_add(req_len.max(1))?;
        if self.primary_resident.matches(pt_epoch, cur_b_gen, addr, end) {
            return Some(RelocResidentHit::Primary);
        }
        if self.last_resident.matches(pt_epoch, cur_b_gen, addr, end) {
            return Some(RelocResidentHit::Last);
        }
        let idx = Self::page_idx(addr);
        if self.page_resident[idx].matches(pt_epoch, cur_b_gen, addr, end) {
            return Some(RelocResidentHit::Page(idx as u8));
        }
        None
    }

    #[inline(always)]
    fn resident_slot_mut(&mut self, hit: RelocResidentHit) -> &mut GpuRelocResidentSlot {
        match hit {
            RelocResidentHit::Primary => &mut self.primary_resident,
            RelocResidentHit::Last => &mut self.last_resident,
            RelocResidentHit::Page(idx) => &mut self.page_resident[usize::from(idx)],
        }
    }

    /// Populates `primary_resident` (if `is_primary`) or `last_resident` + `page_resident`
    /// AND the shared lock-free `GpuPtResidentTable` for a clean shadow already verified mapped
    /// in `GpuPageTable`.
    #[allow(clippy::too_many_arguments)]
    fn remember_resident(
        &mut self,
        entry: &GpuRelocHeapEntry,
        heap_id: u64,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        hit_va: u64,
        is_primary: bool,
        cur_sg: u32,
        kept: Option<(u64, u64)>,
        refreshed: Option<(u64, u64, u32, u64, u64)>,
    ) {
        let in_place = shadow.in_place();
        let clean_ro = !in_place && (shadow.carded() || shadow.is_rebar_slice() || shadow.is_mapped_bar());
        if !in_place && !clean_ro {
            return;
        }
        let Some((span_start, safe_end, b_gen)) = shadow.buffer_safe_span() else {
            return;
        };
        let (s_start, s_len) = shadow.span();
        if span_start != s_start || s_len == 0 {
            return;
        }
        let Some(len_end) = s_start.checked_add(s_len) else {
            return;
        };
        let bias = shadow.offset(s_start);
        let width = shadow.width();
        let Some(width_end) = s_start.checked_add(width.saturating_sub(bias)) else {
            return;
        };
        let xbox_safe_end = safe_end.min(len_end).min(width_end);
        if xbox_safe_end <= s_start {
            return;
        }
        let pc_gpuva_base = shadow.gpu(s_start);
        if (pc_gpuva_base >> 48) != 0
            || pc_gpuva_base.checked_add(s_len).is_none_or(|e| (e >> 48) != 0)
        {
            return;
        }
        let pt_epoch = entry.pt_epoch.load(std::sync::atomic::Ordering::Acquire);
        if self.heap_id != heap_id {
            self.heap_id = heap_id;
            self.pt_epoch = pt_epoch;
            self.clear_all();
        }
        let mut flags = 0u32;
        if in_place {
            flags |= RELOC_RES_IN_PLACE;
        }
        if is_primary {
            flags |= RELOC_RES_IS_PRIMARY;
        }
        if shadow.is_rebar_direct() {
            flags |= RELOC_RES_REBAR_DIRECT;
        }
        if clean_ro {
            flags |= RELOC_RES_CLEAN_RO_SHADOW;
        }
        let sid = shadow.id();
        let rt_flags = if in_place {
            crate::gpu_desc_reloc::RESIDENT_FLAG_IN_PLACE
        } else {
            crate::gpu_desc_reloc::RESIDENT_FLAG_CLEAN_RO
        };
        entry.engine.resident_table().insert(
            hit_va,
            s_start,
            xbox_safe_end,
            pc_gpuva_base,
            sid,
            b_gen,
            rt_flags,
        );
        let (kept_rec, kept_epoch) = kept.unwrap_or((0, 0));
        let (refresh_rec, refresh_epoch, refresh_wgen, refresh_lo, refresh_hi) =
            refreshed.unwrap_or((0, 0, 0, 0, 0));
        if is_primary {
            self.primary_resident = GpuRelocResidentSlot {
                xbox_base: s_start,
                xbox_safe_end,
                xbox_len_end: len_end,
                pc_gpuva_base,
                bias,
                shadow_id: sid,
                b_gen,
                pt_epoch,
                kept_rec,
                kept_epoch,
                refresh_rec,
                refresh_epoch,
                refresh_lo,
                refresh_hi,
                refresh_wgen,
                checked_sg: cur_sg,
                flags,
                shadow: None,
            };
        } else {
            let slot = GpuRelocResidentSlot {
                xbox_base: s_start,
                xbox_safe_end,
                xbox_len_end: len_end,
                pc_gpuva_base,
                bias,
                shadow_id: sid,
                b_gen,
                pt_epoch,
                kept_rec,
                kept_epoch,
                refresh_rec,
                refresh_epoch,
                refresh_lo,
                refresh_hi,
                refresh_wgen,
                checked_sg: cur_sg,
                flags,
                shadow: Some(shadow.clone()),
            };
            let idx = Self::page_idx(hit_va);
            self.page_resident[idx] = GpuRelocResidentSlot {
                shadow: Some(shadow.clone()),
                ..slot
            };
            self.last_resident = slot;
        }
    }
}

struct ListViews {
    gpu_reloc_tls: GpuRelocTlsCache,
    recording: u64,
    shadow_gen: u64,
    drain_epoch: u64,
    ephemeral_drain_epoch: u64,
    tex_content_epoch: u64,
    /// Persistent texture/object-buffer bump slot in `[1 .. EPHEMERAL_BASE)`.
    next_slot: u32,
    /// Ephemeral `View::Constant` & `View::Placed` buffer ring slot in `[EPHEMERAL_BASE .. SLOTS)`.
    next_ephemeral: u32,
    local_hits: u32,
    local_misses: u32,
    local_content_hits: u32,
    local_eph: [u32; 4],
    local_eph_total: u32,
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    /// Startup-verified `(rec_base, sec_base, raw_srv_flags)` for direct AMD descriptor access.
    amd_direct: Option<(usize, usize, u32)>,
    /// 8-way 65536-slot L2 MRU (`64 B`/entry) with a 64B-aligned cache-line
    /// key directory (`placed_keys`, 512 KiB) for Placed buffer SRVs.
    placed_keys: Box<[KeySet8; PLACED_MRU_SETS]>,
    placed_mru: Box<[PlacedMruEntry; PLACED_MRU_SLOTS]>,
    placed_lru: Box<[u8; PLACED_MRU_SETS]>,
    /// 8-way 32768-slot L2 MRU (`64 B`/entry) with a 64B-aligned cache-line
    /// key directory (`cbv_keys`, 256 KiB) isolated for ephemeral CBVs.
    cbv_keys: Box<[KeySet8; CBV_MRU_SETS]>,
    cbv_mru: Box<[CbvMruEntry; CBV_MRU_SLOTS]>,
    cbv_lru: Box<[u8; CBV_MRU_SETS]>,
    /// Cached primary in-place shadow (e.g. `<4 GiB` 185 MiB graphics heap),
    /// validated once per `cur_sg` and pinned once per `recording`, with its
    /// `BUFFERS_CHANGED`-validated safe span `[primary_start, primary_safe_end)`.
    primary_in_place: Option<std::sync::Arc<crate::shadow::Shadow>>,
    primary_start: u64,
    primary_safe_end: u64,
    primary_b_gen: u64,
    primary_checked_sg: u32,
    primary_kept_rec: u64,
    primary_kept_epoch: u64,
    /// 256-slot (128 sets × 2 ways) 2-MiB slab-indexed validated `BUFFERS`
    /// shadow cache covering hot `gpu_arena` slabs in O(1) without global
    /// `BUFFERS` `RwLock` acquisitions on CBV/Placed MRU misses.
    slab_shadows: Box<[[CachedShadowSpan; SLAB_SHADOW_WAYS]; SLAB_SHADOW_SETS]>,
    slab_lru: [u8; SLAB_SHADOW_SETS],
    /// 8-slot recent validated `BUFFERS` shadow fallback cache checked after
    /// `primary_in_place` + `slab_shadows` and BEFORE `shadow::find`.
    recent_shadows: [CachedShadowSpan; RECENT_SHADOWS_CAP],
    recent_len: u8,
    recent_next: u8,
    fast: Box<[(u64, u32); 16384]>,
    index: std::collections::HashMap<u64, u32, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    tex_content: std::collections::HashMap<TexContentKey, u32, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    ephemeral_keys: Vec<u64>,
    free_entries: Vec<u32>,
    entries: Vec<ListView>,
}

impl ListViews {
    const SLOTS: u32 = 65_536;
    /// Dedicated upper 32,768-slot ring for ephemeral per-frame `View::Constant`
    /// and `View::Placed` buffer descriptors so they wrap independently without
    /// wiping warm textures and static objects in `[1 .. EPHEMERAL_BASE)`.
    const EPHEMERAL_BASE: u32 = 32_768;

    #[inline]
    fn alloc_entry(&mut self, entry: ListView) -> u32 {
        if let Some(idx) = self.free_entries.pop() {
            self.entries[idx as usize] = entry;
            idx
        } else {
            let idx = self.entries.len() as u32;
            self.entries.push(entry);
            idx
        }
    }

    #[inline]
    fn flush_stats(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.local_hits != 0 {
            LIST_VIEWS_STATS[0].fetch_add(u64::from(self.local_hits), Relaxed);
            self.local_hits = 0;
        }
        if self.local_misses != 0 {
            LIST_VIEWS_STATS[1].fetch_add(u64::from(self.local_misses), Relaxed);
            self.local_misses = 0;
        }
        if self.local_content_hits != 0 {
            LIST_VIEWS_STATS[3].fetch_add(u64::from(self.local_content_hits), Relaxed);
            self.local_content_hits = 0;
        }
        for (i, v) in self.local_eph.iter_mut().enumerate() {
            if *v != 0 {
                EPHEMERAL_MRU_STATS[i].fetch_add(u64::from(*v), Relaxed);
                *v = 0;
            }
        }
        self.local_eph_total = 0;
        self.gpu_reloc_tls.flush_stats();
    }

    #[inline(always)]
    fn bump_eph(&mut self, idx: usize) {
        self.local_eph[idx] += 1;
        self.local_eph_total += 1;
        if self.local_eph_total >= 256 {
            self.flush_stats();
        }
    }

    #[inline]
    fn bump_hit(&mut self) {
        self.local_hits += 1;
        if self.local_hits + self.local_misses >= 256 {
            self.flush_stats();
        }
    }

    #[inline]
    fn bump_miss(&mut self) {
        self.local_misses += 1;
        if self.local_hits + self.local_misses >= 256 {
            self.flush_stats();
        }
    }

    #[inline]
    fn key(words: [u32; 3]) -> u64 {
        u64::from(words[1]) | (u64::from(words[2]) << 32)
    }

    #[inline]
    fn fast_slot(key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50) as usize
    }

    #[inline]
    fn placed_set(key: u64) -> usize {
        ((key ^ (key >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - PLACED_MRU_SET_BITS)) as usize
    }

    #[inline]
    fn cbv_set(key: u64) -> usize {
        ((key ^ (key >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - CBV_MRU_SET_BITS)) as usize
    }

    #[inline(always)]
    fn clear_placed_slot(&mut self, set: usize, way: usize) {
        self.placed_keys[set][way] = 0;
        self.placed_mru[set * PLACED_MRU_WAYS + way].clear();
    }

    #[inline(always)]
    fn store_placed_slot(&mut self, set: usize, entry: PlacedMruEntry) {
        let victim = plru8_victim(&self.placed_keys[set], self.placed_lru[set]);
        self.placed_keys[set][victim] = entry.key;
        self.placed_mru[set * PLACED_MRU_WAYS + victim] = entry;
        self.placed_lru[set] = plru8_touch(self.placed_lru[set], victim);
    }

    #[inline(always)]
    fn clear_cbv_slot(&mut self, set: usize, way: usize) {
        self.cbv_keys[set][way] = 0;
        self.cbv_mru[set * CBV_MRU_WAYS + way].clear();
    }

    #[inline(always)]
    fn store_cbv_slot(&mut self, set: usize, entry: CbvMruEntry) {
        let victim = plru8_victim(&self.cbv_keys[set], self.cbv_lru[set]);
        self.cbv_keys[set][victim] = entry.key;
        self.cbv_mru[set * CBV_MRU_WAYS + victim] = entry;
        self.cbv_lru[set] = plru8_touch(self.cbv_lru[set], victim);
    }

    #[inline(always)]
    fn fast_shadow_ref(&self, hit: FastShadowHit) -> &crate::shadow::Shadow {
        match hit {
            FastShadowHit::Primary => self.primary_in_place.as_deref().unwrap(),
            FastShadowHit::Slab(s, w) => self.slab_shadows[usize::from(s)][usize::from(w)].shadow.as_deref().unwrap(),
            FastShadowHit::Recent(i) => self.recent_shadows[usize::from(i)].shadow.as_deref().unwrap(),
        }
    }

    #[inline(always)]
    fn fast_shadow_arc(&self, hit: FastShadowHit) -> &std::sync::Arc<crate::shadow::Shadow> {
        match hit {
            FastShadowHit::Primary => self.primary_in_place.as_ref().unwrap(),
            FastShadowHit::Slab(s, w) => self.slab_shadows[usize::from(s)][usize::from(w)].shadow.as_ref().unwrap(),
            FastShadowHit::Recent(i) => self.recent_shadows[usize::from(i)].shadow.as_ref().unwrap(),
        }
    }

    #[inline(always)]
    fn fast_shadow_arc_and_reloc_tls(
        &mut self,
        hit: FastShadowHit,
    ) -> (&std::sync::Arc<crate::shadow::Shadow>, &mut GpuRelocTlsCache) {
        let s = match hit {
            FastShadowHit::Primary => self.primary_in_place.as_ref().unwrap(),
            FastShadowHit::Slab(s, w) => self.slab_shadows[usize::from(s)][usize::from(w)].shadow.as_ref().unwrap(),
            FastShadowHit::Recent(i) => self.recent_shadows[usize::from(i)].shadow.as_ref().unwrap(),
        };
        (s, &mut self.gpu_reloc_tls)
    }

    #[inline]
    fn keep_fast_in_place_ref(
        &mut self,
        hit: FastShadowHit,
        list: &crate::host::HostList,
        recording: u64,
        list_epoch: u64,
    ) -> &std::sync::Arc<crate::shadow::Shadow> {
        let slot = match hit {
            FastShadowHit::Slab(s, w) => &mut self.slab_shadows[usize::from(s)][usize::from(w)],
            FastShadowHit::Recent(i) => &mut self.recent_shadows[usize::from(i)],
            FastShadowHit::Primary => return self.primary_in_place.as_ref().unwrap(),
        };
        let s_ref = slot.shadow.as_ref().unwrap();
        if slot.kept_rec != recording || slot.kept_epoch != list_epoch {
            list.keep_in_place(s_ref);
            slot.kept_rec = recording;
            slot.kept_epoch = list_epoch;
        }
        slot.shadow.as_ref().unwrap()
    }

    #[inline]
    fn keep_fast_in_place_and_clone(
        &mut self,
        hit: FastShadowHit,
        list: &crate::host::HostList,
        recording: u64,
        list_epoch: u64,
    ) -> std::sync::Arc<crate::shadow::Shadow> {
        self.keep_fast_in_place_ref(hit, list, recording, list_epoch).clone()
    }

    /// Checks `primary_in_place`, then the 256-slot 2-MiB slab-indexed cache
    /// (`slab_shadows`), then occupied `recent_shadows[0..recent_len]` for
    /// `[address, address + len)` validated against `cur_b_gen` (`shadow::buffers_changed()`)
    /// and `cur_sg` (`!is_removed()`).
    #[inline]
    fn lookup_recent_shadow(
        &mut self,
        address: u64,
        len: u64,
        cur_b_gen: u64,
        cur_sg: u32,
    ) -> Option<FastShadowHit> {
        let end = address.checked_add(len.max(1))?;
        if self.primary_b_gen == cur_b_gen
            && address >= self.primary_start
            && end <= self.primary_safe_end
            && self.primary_in_place.is_some()
        {
            if self.primary_checked_sg != cur_sg {
                if self.primary_in_place.as_ref().is_some_and(|p| p.is_removed()) {
                    self.clear_ephemeral_mru();
                    return None;
                }
                self.primary_checked_sg = cur_sg;
            }
            return Some(FastShadowHit::Primary);
        }
        let s_set = slab_shadow_set(address);
        let ways = &mut self.slab_shadows[s_set];
        for w in 0..SLAB_SHADOW_WAYS {
            let slot = &mut ways[w];
            if slot.b_gen == cur_b_gen
                && address >= slot.start
                && end <= slot.safe_end
                && slot.shadow.is_some()
            {
                if slot.checked_sg != cur_sg {
                    if slot.shadow.as_ref().is_some_and(|s| s.is_removed()) {
                        slot.clear();
                        continue;
                    }
                    slot.checked_sg = cur_sg;
                }
                self.slab_lru[s_set] = (w ^ 1) as u8;
                return Some(FastShadowHit::Slab(s_set as u8, w as u8));
            }
        }
        let n = usize::from(self.recent_len);
        for i in 0..n {
            let slot = &mut self.recent_shadows[i];
            if slot.b_gen == cur_b_gen
                && address >= slot.start
                && end <= slot.safe_end
                && slot.shadow.is_some()
            {
                if slot.checked_sg != cur_sg {
                    if slot.shadow.as_ref().is_some_and(|s| s.is_removed()) {
                        slot.clear();
                        return None;
                    }
                    slot.checked_sg = cur_sg;
                }
                return Some(FastShadowHit::Recent(i as u8));
            }
        }
        None
    }

    fn remember_recent_span(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        hit_addr: u64,
        start: u64,
        safe_end: u64,
        b_gen: u64,
        cur_sg: u32,
        kept: Option<(u64, u64)>,
    ) {
        let (kept_rec, kept_epoch) = kept.unwrap_or((0, 0));
        let s_set = slab_shadow_set(hit_addr);
        let ways = &mut self.slab_shadows[s_set];
        for w in 0..SLAB_SHADOW_WAYS {
            if ways[w].shadow.as_ref().is_some_and(|s| std::sync::Arc::ptr_eq(s, shadow)) {
                ways[w].start = start;
                ways[w].safe_end = safe_end;
                ways[w].b_gen = b_gen;
                ways[w].checked_sg = cur_sg;
                if let Some((kr, ke)) = kept {
                    ways[w].kept_rec = kr;
                    ways[w].kept_epoch = ke;
                }
                self.slab_lru[s_set] = (w ^ 1) as u8;
                return;
            }
        }
        let victim = if ways[0].shadow.is_none() {
            0
        } else if ways[1].shadow.is_none() {
            1
        } else {
            usize::from(self.slab_lru[s_set] & 1)
        };
        ways[victim] = CachedShadowSpan {
            start,
            safe_end,
            b_gen,
            kept_rec,
            kept_epoch,
            checked_sg: cur_sg,
            shadow: Some(shadow.clone()),
        };
        self.slab_lru[s_set] = (victim ^ 1) as u8;
        let n = usize::from(self.recent_len);
        for slot in &mut self.recent_shadows[..n] {
            if slot.shadow.as_ref().is_some_and(|s| std::sync::Arc::ptr_eq(s, shadow)) {
                slot.start = start;
                slot.safe_end = safe_end;
                slot.b_gen = b_gen;
                slot.checked_sg = cur_sg;
                if let Some((kr, ke)) = kept {
                    slot.kept_rec = kr;
                    slot.kept_epoch = ke;
                }
                return;
            }
        }
        let idx = (self.recent_next as usize) % self.recent_shadows.len();
        self.recent_next = self.recent_next.wrapping_add(1);
        self.recent_len = self.recent_len.max((idx + 1) as u8);
        self.recent_shadows[idx] = CachedShadowSpan {
            start,
            safe_end,
            b_gen,
            kept_rec,
            kept_epoch,
            checked_sg: cur_sg,
            shadow: Some(shadow.clone()),
        };
    }

    fn remember_recent_shadow(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        hit_addr: u64,
        cur_sg: u32,
    ) {
        if shadow.is_removed() {
            return;
        }
        if let Some(ref primary) = self.primary_in_place
            && std::sync::Arc::ptr_eq(primary, shadow)
        {
            if let Some((start, safe_end, b_gen)) = shadow.buffer_safe_span() {
                self.primary_start = start;
                self.primary_safe_end = safe_end;
                self.primary_b_gen = b_gen;
                self.primary_checked_sg = cur_sg;
            }
            return;
        }
        if let Some((start, safe_end, b_gen)) = shadow.buffer_safe_span() {
            self.remember_recent_span(shadow, hit_addr, start, safe_end, b_gen, cur_sg, None);
        }
    }

    /// Updates `primary_in_place` / `slab_shadows` / `recent_shadows` for a newly-`find`-resolved
    /// `in_place` shadow and pins it on `list`. Returns `true` iff `shadow` is
    /// `self.primary_in_place` (so the caller stores `IS_PRIMARY` + `shadow: None`).
    fn note_in_place_shadow(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        hit_addr: u64,
        cur_sg: u32,
        recording: u64,
        list: &crate::host::HostList,
    ) -> bool {
        if let Some(ref primary) = self.primary_in_place
            && std::sync::Arc::ptr_eq(primary, shadow)
        {
            if let Some((start, safe_end, b_gen)) = shadow.buffer_safe_span() {
                self.primary_start = start;
                self.primary_safe_end = safe_end;
                self.primary_b_gen = b_gen;
            }
            self.primary_checked_sg = cur_sg;
            let write_epoch = list.write_epoch();
            if self.primary_kept_rec != recording || self.primary_kept_epoch != write_epoch {
                list.keep_in_place(primary);
                self.primary_kept_rec = recording;
                self.primary_kept_epoch = write_epoch;
            }
            return true;
        }
        let write_epoch = list.write_epoch();
        if !shadow.is_removed()
            && let Some((start, safe_end, b_gen)) = shadow.buffer_safe_span()
        {
            let promote = match self.primary_in_place {
                None => true,
                Some(ref old) => shadow.width() > old.width().saturating_mul(4),
            };
            if promote {
                if self.primary_in_place.is_some() {
                    self.clear_ephemeral_mru();
                }
                self.primary_in_place = Some(shadow.clone());
                self.primary_start = start;
                self.primary_safe_end = safe_end;
                self.primary_b_gen = b_gen;
                self.primary_checked_sg = cur_sg;
                self.primary_kept_rec = recording;
                self.primary_kept_epoch = write_epoch;
                list.keep_in_place(shadow);
                return true;
            }
            list.keep_in_place(shadow);
            self.remember_recent_span(
                shadow,
                hit_addr,
                start,
                safe_end,
                b_gen,
                cur_sg,
                Some((recording, write_epoch)),
            );
            return false;
        }
        list.keep_in_place(shadow);
        false
    }

    /// Drops only non-primary MRU entries (`shadow: Some(...)`), `slab_shadows`,
    /// and `recent_shadows` on periodic drain clears so idle `Shadow`s release
    /// their `Arc` refs immediately while `IS_PRIMARY` entries (which hold zero
    /// `Arc` refs) stay warm whenever `primary_in_place` is still live.
    fn clear_non_primary_ephemeral_mru(&mut self) {
        if self.primary_in_place.as_ref().is_some_and(|p| p.is_removed()) {
            self.clear_ephemeral_mru();
            return;
        }
        for (set, keys) in self.placed_keys.iter_mut().enumerate() {
            let base = set * PLACED_MRU_WAYS;
            for (way, k) in keys.iter_mut().enumerate() {
                if *k != 0 && !self.placed_mru[base + way].is_primary() {
                    *k = 0;
                    self.placed_mru[base + way].clear();
                }
            }
        }
        for (set, keys) in self.cbv_keys.iter_mut().enumerate() {
            let base = set * CBV_MRU_WAYS;
            for (way, k) in keys.iter_mut().enumerate() {
                if *k != 0 && (self.cbv_mru[base + way].kind & CBV_KIND_IS_PRIMARY) == 0 {
                    *k = 0;
                    self.cbv_mru[base + way].clear();
                }
            }
        }
        for ways in self.slab_shadows.iter_mut() {
            for s in ways.iter_mut() {
                if s.shadow.is_some() {
                    s.clear();
                }
            }
        }
        self.slab_lru.fill(0);
        for s in &mut self.recent_shadows[..usize::from(self.recent_len)] {
            s.clear();
        }
        self.recent_len = 0;
        self.recent_next = 0;
        self.gpu_reloc_tls.clear_non_primary();
    }

    fn clear_ephemeral_mru(&mut self) {
        for (set, keys) in self.placed_keys.iter_mut().enumerate() {
            let base = set * PLACED_MRU_WAYS;
            for (way, k) in keys.iter_mut().enumerate() {
                if *k != 0 {
                    *k = 0;
                    self.placed_mru[base + way].clear();
                }
            }
        }
        self.placed_lru.fill(0);
        for (set, keys) in self.cbv_keys.iter_mut().enumerate() {
            let base = set * CBV_MRU_WAYS;
            for (way, k) in keys.iter_mut().enumerate() {
                if *k != 0 {
                    *k = 0;
                    self.cbv_mru[base + way].clear();
                }
            }
        }
        self.cbv_lru.fill(0);
        self.primary_in_place = None;
        self.primary_start = 0;
        self.primary_safe_end = 0;
        self.primary_b_gen = 0;
        self.primary_checked_sg = 0;
        self.primary_kept_rec = 0;
        self.primary_kept_epoch = 0;
        for ways in self.slab_shadows.iter_mut() {
            for s in ways.iter_mut() {
                if s.shadow.is_some() {
                    s.clear();
                }
            }
        }
        self.slab_lru.fill(0);
        for s in &mut self.recent_shadows[..usize::from(self.recent_len)] {
            s.clear();
        }
        self.recent_len = 0;
        self.recent_next = 0;
        self.gpu_reloc_tls.clear_all();
    }

    #[inline]
    fn lookup(&mut self, key: u64) -> Option<u32> {
        let s = Self::fast_slot(key);
        let (fk, fi) = self.fast[s];
        if fi != u32::MAX && fk == key {
            return Some(fi);
        }
        let &idx = self.index.get(&key)?;
        self.fast[s] = (key, idx);
        Some(idx)
    }

    #[inline]
    fn lookup_ref(&self, key: u64) -> Option<u32> {
        let s = Self::fast_slot(key);
        let (fk, fi) = self.fast[s];
        if fi != u32::MAX && fk == key {
            return Some(fi);
        }
        self.index.get(&key).copied()
    }

    #[inline]
    fn insert(&mut self, key: u64, idx: u32) {
        self.index.insert(key, idx);
        self.fast[Self::fast_slot(key)] = (key, idx);
    }

    #[inline]
    fn remove_entry(&mut self, key: u64) {
        self.remove_entry_inner(key, true);
    }

    /// Evicts a texture entry whose `tex_epoch` fell behind without bumping
    /// `LIST_VIEWS_LOCAL_GEN`: every `FrameTableEntry` with `tex_mask != 0`
    /// already rejects stale `tex_epoch` individually, and `e.kept` is retired
    /// via `host::retire_resource`, so non-texture tables stay hot instead of
    /// wiping `FrameTableCache` dozens of times per frame.
    #[inline]
    fn remove_entry_tex_stale(&mut self, key: u64) {
        self.remove_entry_inner(key, false);
    }

    #[inline]
    fn remove_entry_inner(&mut self, key: u64, bump_local_gen: bool) {
        let s = Self::fast_slot(key);
        if self.fast[s].0 == key {
            self.fast[s] = (0, u32::MAX);
        }
        if let Some(idx) = self.index.remove(&key) {
            let e = &mut self.entries[idx as usize];
            if e.listed.texture {
                // Prevent pointer ABA if the freed texture's `ID3D12Resource*` is reused.
                self.tex_content.clear();
            }
            if let Some(kept) = e.kept.take() {
                crate::host::retire_resource(kept);
            }
            e.shadows = [None, None];
            e.cbv_shadow = None;
            e.read_target = ReadTarget::None;
            self.free_entries.push(idx);
            if bump_local_gen {
                bump_list_views_local_gen();
            }
        }
    }

    /// Reclaims only the upper ephemeral ring `[EPHEMERAL_BASE .. SLOTS)`, keeping
    /// all persistent texture and static-object descriptors warm in `[1 .. EPHEMERAL_BASE)`.
    fn wrap_ephemeral_ring(&mut self) {
        bump_list_views_local_gen();
        self.flush_stats();
        self.next_ephemeral = Self::EPHEMERAL_BASE;
        let mut old_refs = Vec::new();
        for key in self.ephemeral_keys.drain(..) {
            let s = Self::fast_slot(key);
            if self.fast[s].0 == key {
                self.fast[s] = (0, u32::MAX);
            }
            if let Some(idx) = self.index.remove(&key) {
                let e = &mut self.entries[idx as usize];
                let kept = e.kept.take();
                let shadows = std::mem::take(&mut e.shadows);
                let cbv = e.cbv_shadow.take();
                e.read_target = ReadTarget::None;
                if kept.is_some() || shadows[0].is_some() || shadows[1].is_some() || cbv.is_some() {
                    old_refs.push((kept, shadows, cbv));
                }
                self.free_entries.push(idx);
            }
        }
        if !old_refs.is_empty() {
            crate::host::retire(old_refs);
        }
        LIST_VIEWS_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn clear_preserving_capacity(&mut self, cur_sg: u64, cur_drain: u64, defer_drop: bool) {
        bump_list_views_local_gen();
        self.flush_stats();
        let sg_changed = self.shadow_gen != cur_sg;
        self.shadow_gen = cur_sg;
        self.drain_epoch = cur_drain;
        if sg_changed {
            self.clear_non_primary_ephemeral_mru();
        }
        // Slot 0 holds the permanent pre-made null CBV descriptor.
        self.next_slot = 1;
        self.next_ephemeral = Self::EPHEMERAL_BASE;
        self.fast.fill((0, u32::MAX));
        self.index.clear();
        self.tex_content.clear();
        self.ephemeral_keys.clear();
        self.free_entries.clear();
        if !self.entries.is_empty() {
            if defer_drop {
                let mut old_refs = Vec::with_capacity(self.entries.len());
                for mut e in self.entries.drain(..) {
                    let kept = e.kept.take();
                    let shadows = std::mem::take(&mut e.shadows);
                    let cbv = e.cbv_shadow.take();
                    e.read_target = ReadTarget::None;
                    if kept.is_some() || shadows[0].is_some() || shadows[1].is_some() || cbv.is_some() {
                        old_refs.push((kept, shadows, cbv));
                    }
                }
                if !old_refs.is_empty() {
                    crate::host::retire(old_refs);
                }
            } else {
                // Pressure drain: drop CPU-only staging refs immediately (in-flight
                // command lists hold their own `HostHeap::keep_ref` / `HostList::keep`
                // COM refs) so `resource::let_go_idle` and `shadow::let_go_idle` see
                // `strong_count == 1` without waiting for `bury_lag`.
                self.gpu_reloc_tls.clear_non_primary();
                self.entries.clear();
            }
        }
    }

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            // Pre-populate slot 0 with a permanent null CBV descriptor so unaligned
            // `View::Constant` records never spend a `CreateConstantBufferView` call.
            let null_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            host.device.CreateConstantBufferView(
                Some(&null_cbv),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start },
            );
            LIST_VIEWS_RANGE.with(|r| r.set((start, start + step * Self::SLOTS as usize)));
            let amd_direct = amd_direct_driver().and_then(|driver| {
                let last = (Self::SLOTS as usize) - 1;
                let (rec, sec) = amd_linear_bases(start, step, &[0, 1, Self::EPHEMERAL_BASE as usize, last])?;
                Some((rec, sec, driver.raw_srv_flags))
            });
            Some(ListViews {
                gpu_reloc_tls: GpuRelocTlsCache::new(),
                recording: 0,
                shadow_gen: 0,
                drain_epoch: 0,
                ephemeral_drain_epoch: 0,
                tex_content_epoch: texture_view_epoch(),
                next_slot: 1,
                next_ephemeral: Self::EPHEMERAL_BASE,
                local_hits: 0,
                local_misses: 0,
                local_content_hits: 0,
                local_eph: [0; 4],
                local_eph_total: 0,
                heap,
                step,
                start,
                amd_direct,
                placed_keys: vec![KeySet8([0u64; PLACED_MRU_WAYS]); PLACED_MRU_SETS]
                    .into_boxed_slice()
                    .try_into()
                    .ok()
                    .unwrap(),
                placed_mru: (0..PLACED_MRU_SLOTS)
                    .map(|_| PlacedMruEntry::empty())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
                    .try_into()
                    .ok()
                    .unwrap(),
                placed_lru: vec![0u8; PLACED_MRU_SETS].into_boxed_slice().try_into().unwrap(),
                cbv_keys: vec![KeySet8([0u64; CBV_MRU_WAYS]); CBV_MRU_SETS]
                    .into_boxed_slice()
                    .try_into()
                    .ok()
                    .unwrap(),
                cbv_mru: (0..CBV_MRU_SLOTS)
                    .map(|_| CbvMruEntry::empty())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
                    .try_into()
                    .ok()
                    .unwrap(),
                cbv_lru: vec![0u8; CBV_MRU_SETS].into_boxed_slice().try_into().unwrap(),
                primary_in_place: None,
                primary_start: 0,
                primary_safe_end: 0,
                primary_b_gen: 0,
                primary_checked_sg: 0,
                primary_kept_rec: 0,
                primary_kept_epoch: 0,
                slab_shadows: (0..SLAB_SHADOW_SETS)
                    .map(|_| [const { CachedShadowSpan::empty() }; SLAB_SHADOW_WAYS])
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
                    .try_into()
                    .ok()
                    .unwrap(),
                slab_lru: [0u8; SLAB_SHADOW_SETS],
                recent_shadows: [const { CachedShadowSpan::empty() }; RECENT_SHADOWS_CAP],
                recent_len: 0,
                recent_next: 0,
                fast: vec![(0, u32::MAX); 16384].into_boxed_slice().try_into().unwrap(),
                index: Default::default(),
                tex_content: Default::default(),
                ephemeral_keys: Vec::new(),
                free_entries: Vec::new(),
                entries: Vec::new(),
            })
        }
    }

    #[allow(dead_code)]
    fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
    /// `(start, end)` CPU handle range of this thread's non-shader-visible `ListViews` heap,
    /// readable without borrowing `LIST_VIEWS` so `move_raw` can safely patch unaligned raw twins
    /// built in `make_listed_into` instead of zeroing them to `null_buffer_view`.
    static LIST_VIEWS_RANGE: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// Per-thread generation bumped whenever this thread's `ListViews` drains,
    /// wraps its ephemeral ring, clears its ephemeral MRU, or removes an entry.
    static LIST_VIEWS_LOCAL_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

static LIST_VIEWS_ANY_CLEAR_GEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[inline]
fn bump_list_views_local_gen() {
    LIST_VIEWS_LOCAL_GEN.with(|g| g.set(g.get().wrapping_add(1)));
    LIST_VIEWS_ANY_CLEAR_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Global monotonic counter bumped whenever any worker thread clears or wraps
/// its `ListViews` cache, allowing cross-worker shared descriptor table entries
/// backed by `ListViews` COM refs to invalidate cleanly.
#[inline]
pub(crate) fn list_views_any_clear_gen() -> u64 {
    LIST_VIEWS_ANY_CLEAR_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// Returns `(LIST_VIEWS_DRAIN_EPOCH, EPHEMERAL_VIEWS_DRAIN_EPOCH, local_gen)`
/// for validating per-worker TLS `FrameTableCache` entries against
/// `ListViews` COM-ref retention and ephemeral ring wraps.
#[inline]
pub(crate) fn list_views_epochs() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Acquire;
    (
        LIST_VIEWS_DRAIN_EPOCH.load(Acquire),
        EPHEMERAL_VIEWS_DRAIN_EPOCH.load(Acquire),
        LIST_VIEWS_LOCAL_GEN.with(std::cell::Cell::get),
    )
}

/// Fence-gated slab of contiguous dynamic descriptor slots carved from
/// `HostHeap`'s existing dynamic range (`0 B` extra VRAM) for per-worker TLS
/// `FrameTableCache` deduplication.
///
/// Every command list (`draw::State` -> `draw::DetachedTables`) that binds a
/// cached table from this slab pins an `Arc<Zone2Slab>` until its GPU submission
/// finishes (`tables_done()`), while TLS drops its `Arc` on frame advance,
/// generation bump, or worker flush. `Drop` therefore runs only after both TLS
/// and all referencing GPU submissions have completed (zero GPU UAF even when
/// `VICTORY_BURY_LAG=0`).
pub(crate) struct Zone2Slab {
    host_id: u64,
    heap_ptr: usize,
    base: u32,
    len: u32,
    slab_gen: u64,
    retired: std::sync::atomic::AtomicBool,
    retire_fence: std::sync::atomic::AtomicU64,
    last_hit_frame: std::sync::atomic::AtomicU64,
    #[cfg(test)]
    test_release: Option<std::sync::Arc<dyn Fn(u32, u32) + Send + Sync>>,
}

impl Zone2Slab {
    #[inline]
    pub(crate) fn host_id(&self) -> u64 {
        self.host_id
    }

    #[inline]
    pub(crate) fn base(&self) -> u32 {
        self.base
    }

    #[inline]
    pub(crate) fn len(&self) -> u32 {
        self.len
    }

    #[inline]
    pub(crate) fn slab_gen(&self) -> u64 {
        self.slab_gen
    }

    /// Last frame in which any worker thread hit a cached table inside this slab.
    #[inline]
    pub(crate) fn last_hit_frame(&self) -> u64 {
        self.last_hit_frame.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Updates `last_hit_frame` monotonically without dirtying the cache line on
    /// repeated hits within the same frame.
    #[inline]
    pub(crate) fn touch_frame(&self, frame: u64) {
        let cur = self.last_hit_frame.load(std::sync::atomic::Ordering::Relaxed);
        if frame > cur {
            self.last_hit_frame
                .store(frame, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Marks this slab retired at submission watermark `fence` so no cached
    /// descriptor table entry may ever return a range from it again.
    #[inline]
    pub(crate) fn mark_retired(&self, fence: u64) {
        self.retire_fence.store(fence, std::sync::atomic::Ordering::Release);
        self.retired.store(true, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn retire_fence(&self) -> u64 {
        self.retire_fence.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(
        host_id: u64,
        base: u32,
        len: u32,
        slab_gen: u64,
        test_release: Option<std::sync::Arc<dyn Fn(u32, u32) + Send + Sync>>,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            host_id,
            heap_ptr: 0,
            base,
            len,
            slab_gen,
            retired: std::sync::atomic::AtomicBool::new(false),
            retire_fence: std::sync::atomic::AtomicU64::new(0),
            last_hit_frame: std::sync::atomic::AtomicU64::new(0),
            test_release,
        })
    }
}

impl Drop for Zone2Slab {
    fn drop(&mut self) {
        #[cfg(test)]
        if let Some(ref on_drop) = self.test_release {
            on_drop(self.base, self.len);
            return;
        }
        if self.heap_ptr != 0 && self.len > 0 {
            crate::descriptor::release_dynamic_batch(&[(self.heap_ptr, self.base, self.len)]);
        }
    }
}

/// Syncs per-list `keep_in_place` and card-backed shadow CBV page refreshes for
/// a cached descriptor table hit without rewriting GPU-BAR descriptors.
///
/// Returns `false` if any referenced shadow was removed or acquired GPU writes
/// under `shadow_mode == 2`, signaling the caller to invalidate the cached
/// entry and rebuild the table.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_cached_table_cbvs(
    list: &crate::host::HostList,
    recording: u64,
    write_epoch: u64,
    cur_sg: u32,
    wgen: u64,
    force_refresh: bool,
    uses_primary_in_place: bool,
    primary_cbv_slot: u8,
    in_place_cbv_mask: u64,
    shadow_cbv_mask: u64,
    words_at: impl Fn(u32) -> [u32; 3],
    mut on_shadow_cbv: impl FnMut(&std::sync::Arc<crate::shadow::Shadow>, u64, u32),
) -> bool {
    let write_epoch_u32 = write_epoch as u32;
    let wgen_u32 = wgen as u32;
    let smode = if shadow_cbv_mask != 0 {
        let m = crate::port_cbv::shadow_mode();
        if m == 0 && !crate::port_cbv::on() && crate::port_cbv::native_256_on() {
            native_256_shadow_mode()
        } else {
            m
        }
    } else {
        0
    };
    LIST_VIEWS.with(|cell| {
        let Ok(mut guard) = cell.try_borrow_mut() else {
            return false;
        };
        if uses_primary_in_place {
            let mut fast_ok = false;
            let mut slot_span: Option<(u64, u32)> = None;
            if let Some(views) = guard.as_mut()
                && views.primary_in_place.is_some()
            {
                let span_ok = if primary_cbv_slot < 64 {
                    let w = words_at(u32::from(primary_cbv_slot));
                    let Some((address, size)) = super::inline_constant(w) else {
                        return false;
                    };
                    slot_span = Some((address, size));
                    let end = address.saturating_add(u64::from(size));
                    address >= views.primary_start && end <= views.primary_safe_end
                } else {
                    true
                };
                if span_ok {
                    if views.primary_checked_sg != cur_sg {
                        if views.primary_in_place.as_ref().is_some_and(|p| p.is_removed()) {
                            views.clear_ephemeral_mru();
                            return false;
                        }
                        views.primary_checked_sg = cur_sg;
                    }
                    if views.primary_kept_rec != recording || views.primary_kept_epoch != write_epoch {
                        if let Some(ref primary) = views.primary_in_place {
                            list.keep_in_place(primary);
                        }
                        views.primary_kept_rec = recording;
                        views.primary_kept_epoch = write_epoch;
                    }
                    fast_ok = true;
                }
            }
            if !fast_ok {
                if primary_cbv_slot >= 64 {
                    return false;
                }
                let (address, size) = match slot_span {
                    Some(sp) => sp,
                    None => {
                        let w = words_at(u32::from(primary_cbv_slot));
                        let Some(sp) = super::inline_constant(w) else {
                            return false;
                        };
                        sp
                    }
                };
                let Some(shadow) = crate::shadow::find(address, u64::from(size)) else {
                    return false;
                };
                if !shadow.in_place() || shadow.is_removed() {
                    return false;
                }
                if let Some(views) = guard.as_mut() {
                    views.note_in_place_shadow(&shadow, address, cur_sg, recording, list);
                } else {
                    list.keep_in_place(&shadow);
                }
            }
        }
        if in_place_cbv_mask != 0 {
            let mut m = in_place_cbv_mask;
            while m != 0 {
                let k = m.trailing_zeros();
                m &= m - 1;
                let w = words_at(k);
                let key = ListViews::key(w);
                let mut pinned = false;
                if let Some(views) = guard.as_mut() {
                    let set = ListViews::cbv_set(key);
                    let base = set * CBV_MRU_WAYS;
                    if let Some(way) = plru8_find(&views.cbv_keys[set], key) {
                        let slot_idx = base + way;
                        if (views.cbv_mru[slot_idx].kind & !CBV_KIND_NATIVE_256) == CBV_KIND_IN_PLACE {
                            let removed = {
                                let mru = &mut views.cbv_mru[slot_idx];
                                if mru.checked_sg != cur_sg {
                                    if mru.shadow.as_ref().is_some_and(|s| s.is_removed()) {
                                        true
                                    } else {
                                        mru.checked_sg = cur_sg;
                                        false
                                    }
                                } else {
                                    false
                                }
                            };
                            if removed {
                                views.clear_cbv_slot(set, way);
                                return false;
                            }
                            let mru = &mut views.cbv_mru[slot_idx];
                            if let Some(ref shadow) = mru.shadow {
                                if mru.ready_recording != recording || mru.ready_epoch != write_epoch_u32 {
                                    list.keep_in_place(shadow);
                                    mru.ready_recording = recording;
                                    mru.ready_epoch = write_epoch_u32;
                                }
                                views.cbv_lru[set] = plru8_touch(views.cbv_lru[set], way);
                                pinned = true;
                            }
                        }
                    }
                }
                if !pinned {
                    let Some((address, size)) = super::inline_constant(w) else {
                        return false;
                    };
                    if let Some(views) = guard.as_mut() {
                        let cur_b_gen = crate::shadow::buffers_changed();
                        if let Some(hit) = views.lookup_recent_shadow(address, u64::from(size), cur_b_gen, cur_sg) {
                            let s_ref = views.fast_shadow_ref(hit);
                            if !s_ref.in_place() || s_ref.is_removed() {
                                return false;
                            }
                            if matches!(hit, FastShadowHit::Primary) {
                                if views.primary_kept_rec != recording || views.primary_kept_epoch != write_epoch {
                                    if let Some(ref primary) = views.primary_in_place {
                                        list.keep_in_place(primary);
                                    }
                                    views.primary_kept_rec = recording;
                                    views.primary_kept_epoch = write_epoch;
                                }
                            } else {
                                let _ = views.keep_fast_in_place_ref(hit, list, recording, write_epoch);
                            }
                            pinned = true;
                        }
                    }
                    if !pinned {
                        let Some(shadow) = crate::shadow::find(address, u64::from(size)) else {
                            return false;
                        };
                        if !shadow.in_place() || shadow.is_removed() {
                            return false;
                        }
                        if let Some(views) = guard.as_mut() {
                            let _ = views.note_in_place_shadow(&shadow, address, cur_sg, recording, list);
                        } else {
                            list.keep_in_place(&shadow);
                        }
                    }
                }
            }
        }
        if shadow_cbv_mask != 0 {
            let mut m = shadow_cbv_mask;
            while m != 0 {
                let k = m.trailing_zeros();
                m &= m - 1;
                let w = words_at(k);
                let key = ListViews::key(w);
                let mut handled = false;
                if let Some(views) = guard.as_mut() {
                    let set = ListViews::cbv_set(key);
                    let base = set * CBV_MRU_WAYS;
                    if let Some(way) = plru8_find(&views.cbv_keys[set], key) {
                        let slot_idx = base + way;
                        if (views.cbv_mru[slot_idx].kind & !CBV_KIND_NATIVE_256) == CBV_KIND_SHADOW {
                            let removed = {
                                let mru = &mut views.cbv_mru[slot_idx];
                                if mru.checked_sg != cur_sg {
                                    if mru.shadow.as_ref().is_some_and(|s| s.is_removed()) {
                                        true
                                    } else {
                                        mru.checked_sg = cur_sg;
                                        false
                                    }
                                } else {
                                    false
                                }
                            };
                            if removed {
                                views.clear_cbv_slot(set, way);
                                return false;
                            }
                            let gpu_written = {
                                let mru = &views.cbv_mru[slot_idx];
                                smode == 2
                                    && mru
                                        .shadow
                                        .as_ref()
                                        .is_some_and(|s| s.is_gpu_written_in(mru.address, u64::from(mru.cbv_size)))
                            };
                            if gpu_written {
                                views.clear_cbv_slot(set, way);
                                return false;
                            }
                            let mru = &mut views.cbv_mru[slot_idx];
                            if let Some(ref shadow) = mru.shadow {
                                if force_refresh
                                    || mru.ready_recording != recording
                                    || mru.ready_epoch != write_epoch_u32
                                    || mru.ready_wgen != wgen_u32
                                {
                                    on_shadow_cbv(shadow, mru.address, mru.cbv_size);
                                    mru.ready_recording = recording;
                                    mru.ready_epoch = write_epoch_u32;
                                    mru.ready_wgen = wgen_u32;
                                }
                                views.cbv_lru[set] = plru8_touch(views.cbv_lru[set], way);
                                handled = true;
                            }
                        }
                    }
                    if !handled && let Some(idx) = views.lookup(key) {
                        let entry = &mut views.entries[idx as usize];
                        if entry.listed.cbv_direct == 2
                            && let Some((ref shadow, address, size)) = entry.cbv_shadow
                        {
                            if shadow.is_removed()
                                || (smode == 2 && shadow.is_gpu_written_in(address, u64::from(size)))
                            {
                                return false;
                            }
                            let wgen_usize = wgen as usize;
                            if force_refresh
                                || entry.listed_recording != recording
                                || entry.listed.ready.0 != write_epoch
                                || entry.listed.ready.1 != wgen_usize
                            {
                                on_shadow_cbv(shadow, address, size);
                                entry.listed_recording = recording;
                                entry.listed.ready = (write_epoch, wgen_usize, false);
                            }
                            handled = true;
                        }
                    }
                }
                if !handled {
                    let Some((address, size)) = super::inline_constant(w) else {
                        return false;
                    };
                    let Some(shadow) = crate::shadow::find(address, u64::from(size)) else {
                        return false;
                    };
                    if shadow.is_removed() || !shadow.cbv_shadow_ok(smode, address, u64::from(size)) {
                        return false;
                    }
                    on_shadow_cbv(&shadow, address, size);
                }
            }
        }
        true
    })
}

/// True when `at` belongs to one of this thread's private CPU-only descriptor heaps
/// (`staged(false, 1)` or `ListViews`), where `move_raw` may safely patch the AMD descriptor.
#[inline]
fn is_cpu_staged_slot(at: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    if staged(false, 1).is_some_and(|s| s.ptr == at.ptr) {
        return true;
    }
    let (start, end) = LIST_VIEWS_RANGE.with(std::cell::Cell::get);
    start != 0 && at.ptr >= start && at.ptr < end
}

/// The view the record `words` names, as this thread made it for `recording`.
#[allow(dead_code)]
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        let idx = views.lookup_ref(ListViews::key(words))?;
        views.entries[idx as usize].view.clone()
    })
}

/// The card-backed shadow for a cached direct CBV record in `recording`.
#[allow(dead_code)]
pub(crate) fn listed_cbv_shadow(recording: u64, words: [u32; 3]) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u32)> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        let idx = views.lookup_ref(ListViews::key(words))?;
        views.entries[idx as usize].cbv_shadow.clone()
    })
}

pub(crate) struct CachedReadTargets<'a> {
    views: &'a mut ListViews,
    cur_fg: u64,
    cur_sg: u64,
    cur_te: u64,
}

impl CachedReadTargets<'_> {
    /// Returns a borrowed `(kind, ReadTargetRef<'_>)` for descriptor `words` if cached
    /// and live, eliminating per-slot TLS lookups, atomic epoch reads, `Arc::clone`/`drop`,
    /// and `View` builds.
    #[inline]
    pub(crate) fn get(
        &mut self,
        words: [u32; 3],
    ) -> Option<(Option<victory_shader::native::ResourceType>, ReadTargetRef<'_>)> {
        if words[0] != super::VIEW_TAG {
            return None;
        }
        let key = ListViews::key(words);
        if super::is_placed_buffer_srv_words(words) {
            let cur_sg = self.cur_sg as u32;
            let set = ListViews::placed_set(key);
            let base = set * PLACED_MRU_WAYS;
            let mut hit: Option<(usize, bool)> = None;
            if let Some(way) = plru8_find(&self.views.placed_keys[set], key) {
                let slot_idx = base + way;
                let is_primary = self.views.placed_mru[slot_idx].is_primary();
                if is_primary {
                    if self.views.primary_in_place.is_none() {
                        self.views.clear_placed_slot(set, way);
                    } else if self.views.primary_checked_sg != cur_sg
                        && self.views.primary_in_place.as_ref().is_some_and(|p| p.is_removed())
                    {
                        self.views.clear_ephemeral_mru();
                    } else {
                        self.views.primary_checked_sg = cur_sg;
                        self.views.placed_lru[set] = plru8_touch(self.views.placed_lru[set], way);
                        hit = Some((slot_idx, true));
                    }
                } else {
                    let valid = {
                        let entry = &mut self.views.placed_mru[slot_idx];
                        if entry.shadow.is_none() {
                            false
                        } else if entry.checked_sg != cur_sg
                            && entry.shadow.as_ref().is_some_and(|s| s.is_removed())
                        {
                            false
                        } else {
                            entry.checked_sg = cur_sg;
                            true
                        }
                    };
                    if valid {
                        self.views.placed_lru[set] = plru8_touch(self.views.placed_lru[set], way);
                        hit = Some((slot_idx, false));
                    } else {
                        self.views.clear_placed_slot(set, way);
                    }
                }
            }
            if let Some((slot_idx, is_primary)) = hit {
                let entry = &self.views.placed_mru[slot_idx];
                let shadow = if is_primary {
                    self.views.primary_in_place.as_ref()?
                } else {
                    entry.shadow.as_ref()?
                };
                return Some((
                    Some(victory_shader::native::ResourceType::Srv),
                    ReadTargetRef::Buffer {
                        shadow,
                        address: entry.address,
                        len: u64::from(entry.len_u32 & PLACED_LEN_MASK),
                    },
                ));
            }
        }
        let idx = self.views.lookup(key)? as usize;
        {
            let entry = &mut self.views.entries[idx];
            if entry.checked_fg != self.cur_fg {
                if !super::is_view_live(words[1], words[2]) {
                    self.views.remove_entry(key);
                    return None;
                }
                entry.checked_fg = self.cur_fg;
            }
            if entry.checked_sg != self.cur_sg {
                if entry.has_removed_shadow() {
                    self.views.remove_entry(key);
                    return None;
                }
                entry.checked_sg = self.cur_sg;
            }
            if entry.listed.texture && entry.tex_epoch != self.cur_te {
                self.views.remove_entry_tex_stale(key);
                return None;
            }
        }
        let entry = &self.views.entries[idx];
        if entry.listed.cbv_direct != 0 {
            return None;
        }
        Some((entry.listed.kind, entry.read_target.as_ref()))
    }
}

/// Runs `f` with a single table-scoped borrow of this thread's `ListViews` cache
/// (and a single load of the four validation epochs) when safe to reuse across draws.
pub(crate) fn with_cached_read_targets<R>(
    f: impl FnOnce(Option<&mut CachedReadTargets<'_>>) -> R,
) -> R {
    if !list_views() || !list_views_frame() {
        return f(None);
    }
    let cur_drain = LIST_VIEWS_DRAIN_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let cur_eph_drain = EPHEMERAL_VIEWS_DRAIN_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let cur_fg = super::forget_gen();
    let cur_sg = crate::shadow::buffers_removed();
    let cur_te = texture_view_epoch();
    LIST_VIEWS.with(|views| {
        let Ok(mut guard) = views.try_borrow_mut() else {
            return f(None);
        };
        let Some(views) = guard.as_mut() else {
            return f(None);
        };
        if views.drain_epoch != cur_drain || views.ephemeral_drain_epoch != cur_eph_drain {
            return f(None);
        }
        let mut cache = CachedReadTargets {
            views,
            cur_fg,
            cur_sg,
            cur_te,
        };
        f(Some(&mut cache))
    })
}

/// Notes what is known of the record `words` in `recording`.
#[allow(dead_code)]
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(idx) = views.lookup(ListViews::key(words))
        {
            views.entries[idx as usize].listed = listed;
        }
    });
}

/// Drops strong `Arc<Shadow>` refs held in this thread's `ephemeral_mru`
/// and applies pending `ListViews` full/ephemeral drains before a
/// `victory-list-*` worker parks so idle shadow/texture eviction sees true refcounts.
///
/// Only flushes this thread's `FrameTableCache` slabs when a global drain epoch
/// advanced, emergency/critical memory pressure is active, or the cache's frame
/// window already expired — keeping slabs warm across non-conflicting work steals.
pub(crate) fn let_go_ephemeral_mru() {
    let cur_drain = LIST_VIEWS_DRAIN_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let cur_eph_drain = EPHEMERAL_VIEWS_DRAIN_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let mut force_table_flush =
        crate::host::emergency_pressure() || crate::residency::critical_commit();
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut() {
            views.clear_ephemeral_mru();
            if views.drain_epoch != cur_drain {
                let cur_sg = crate::shadow::buffers_removed();
                views.clear_preserving_capacity(cur_sg, cur_drain, true);
                views.ephemeral_drain_epoch = cur_eph_drain;
                LIST_VIEWS_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                force_table_flush = true;
            } else if views.ephemeral_drain_epoch != cur_eph_drain {
                views.ephemeral_drain_epoch = cur_eph_drain;
                if !views.ephemeral_keys.is_empty() {
                    views.wrap_ephemeral_ring();
                    force_table_flush = true;
                }
            }
        }
    });
    crate::draw::flush_frame_table_cache_tls_if_needed(force_table_flush);
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

/// Result of direct GPU-BAR ephemeral synthesis ([`HostHeap::write_ephemeral_direct`]).
pub(crate) enum EphemeralDirect {
    CbvInPlacePrimary(u32),
    CbvInPlace(u32),
    CbvNative256Primary(u32),
    CbvNative256(u32),
    CbvShadow(std::sync::Arc<crate::shadow::Shadow>, u64, u32),
    CbvShadowReady(u32),
    NullCbv,
    PlacedSrv,
    Fallback,
}

#[derive(Clone, Copy)]
struct AmdDirectDriver {
    raw_srv_flags: u32,
    /// True when the startup `+4` byte-offset raw SRV probe succeeded cleanly on
    /// this driver/GPU (allows 4-byte-aligned direct `s#` CBV/raw/structured views).
    raw_4b_ok: bool,
    /// Optional `(word0_stride_hi_bits, word3_flags)` for 16-byte-strided CBV `s#` descriptors.
    cbv_flags: Option<(u64, u32)>,
    null_cbv_rec: [u8; 32],
    null_raw_rec: [u8; 32],
    null_view_rec: [u8; 32],
}

#[derive(Clone, Copy)]
struct AmdDirectHeap {
    rec_base: usize,
    sec_base: usize,
    driver: AmdDirectDriver,
}

fn amd_direct_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMD_DIRECT_DESC").is_none_or(|v| v != "0"))
}

fn read_32(addr: usize) -> Option<[u8; 32]> {
    let mut buf = [0u8; 32];
    crate::host::read_into(addr as *const u8, &mut buf).then_some(buf)
}

fn amd_linear_bases(start: usize, step: usize, probe_slots: &[usize]) -> Option<(usize, usize)> {
    if step != 32 || probe_slots.is_empty() {
        return None;
    }
    let e0 = read_32(start)?;
    let rec0 = u64::from_le_bytes(e0[0..8].try_into().ok()?) as usize;
    let sec0 = u64::from_le_bytes(e0[8..16].try_into().ok()?) as usize;
    if rec0 == 0 || sec0 == 0 || !rec0.is_multiple_of(16) || !sec0.is_multiple_of(16) {
        return None;
    }
    for &k in probe_slots {
        let ek = read_32(start + k * 32)?;
        let reck = u64::from_le_bytes(ek[0..8].try_into().ok()?) as usize;
        let seck = u64::from_le_bytes(ek[8..16].try_into().ok()?) as usize;
        if reck != rec0.checked_add(k * 32)? || seck != sec0.checked_add(k * 32)? {
            return None;
        }
    }
    Some((rec0, sec0))
}

#[inline(always)]
fn amd_null_rec_for<'a>(driver: &'a AmdDirectDriver, view: &View) -> Option<&'a [u8; 32]> {
    match view {
        View::Constant(..) => Some(&driver.null_cbv_rec),
        View::Placed(false, resource, _) if resource[0] == 1 => Some(&driver.null_raw_rec),
        _ => None,
    }
}

#[inline(always)]
fn make_amd_buffer_rec16(qword0: u64, word2: u32, word3: u32) -> [u8; 16] {
    let mut rec = [0u8; 16];
    rec[0..8].copy_from_slice(&qword0.to_le_bytes());
    rec[8..12].copy_from_slice(&word2.to_le_bytes());
    rec[12..16].copy_from_slice(&word3.to_le_bytes());
    rec
}

#[inline(always)]
fn expand_amd_buffer_rec(rec16: [u8; 16]) -> [u8; 32] {
    let mut rec = [0u8; 32];
    rec[0..16].copy_from_slice(&rec16);
    rec
}

#[inline(always)]
fn make_amd_buffer_rec(qword0: u64, word2: u32, word3: u32) -> [u8; 32] {
    expand_amd_buffer_rec(make_amd_buffer_rec16(qword0, word2, word3))
}

/// Effective `shadow_mode` for `VICTORY_NATIVE_CBV_256=1` (`PORT_CBV=0`):
/// defaults to `2` (carded non-GPU-written shadows eligible for direct 256B
/// single-descriptor native CBVs with 0 raw twin writes) unless `VICTORY_PORT_CBV_SHADOW`
/// explicitly overrides it (`"0"` = in-place only, `"1"` = all carded shadows).
#[inline]
fn native_256_shadow_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PORT_CBV_SHADOW").ok().as_deref() {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    })
}

/// Pure validation and AMD RDNA2 hardware `s#` encoding for the single-descriptor
/// 256B-aligned native CBV fast path (`VICTORY_NATIVE_CBV_256=1`, 0 twin writes).
///
/// Returns `Some((qword0, qword1, main_cbv_blocks))` whenever:
/// - `host_gpuva` is a valid 48-bit GPUVA aligned to 256 bytes (`(host_gpuva & 0xFF) == 0`),
/// - `aligned_size = constant_bytes(size) > 0` fits within `avail_bytes`, and
/// - verified `driver.cbv_flags` are present.
/// Returns `None` for `<256B`-aligned or out-of-bounds CBVs so callers safely fall back.
#[inline]
fn encode_native_256_cbv(
    driver: &AmdDirectDriver,
    host_gpuva: u64,
    avail_bytes: u64,
    size: u32,
) -> Option<(u64, u64, u16)> {
    if (host_gpuva >> 48) != 0 || (host_gpuva & 0xFF) != 0 {
        return None;
    }
    let aligned_size = constant_bytes(size);
    if aligned_size == 0 || u64::from(aligned_size) > avail_bytes {
        return None;
    }
    let (stride_hi, cbv_flags) = driver.cbv_flags?;
    let main_cbv_blocks = u16::try_from(aligned_size / 16).ok()?;
    Some((
        host_gpuva | stride_hi,
        u64::from(main_cbv_blocks) | (u64::from(cbv_flags) << 32),
        main_cbv_blocks,
    ))
}

#[inline(always)]
unsafe fn is_zero_32(ptr: usize) -> bool {
    // SAFETY: caller verified `ptr` is a valid 32-byte readable CPU descriptor slot.
    unsafe {
        let p = ptr as *const u64;
        (p.read_unaligned() | p.add(1).read_unaligned() | p.add(2).read_unaligned() | p.add(3).read_unaligned()) == 0
    }
}

#[inline(always)]
unsafe fn zero_amd_32(ptr: usize) {
    // SAFETY: caller verified `ptr` is a valid 32-byte writable descriptor slot.
    unsafe {
        let p = ptr as *mut u64;
        p.write_unaligned(0);
        p.add(1).write_unaligned(0);
        p.add(2).write_unaligned(0);
        p.add(3).write_unaligned(0);
    }
}

#[inline(always)]
unsafe fn write_amd_buffer_desc(rec_ptr: usize, sec_ptr: usize, gpu_addr: u64, bytes: u32, flags: u32) {
    // SAFETY: caller verified `rec_ptr` and `sec_ptr` are valid 16-byte-aligned
    // writable 32-byte descriptor slots in a live AMD descriptor heap.
    unsafe {
        let r = rec_ptr as *mut u64;
        r.write_unaligned(gpu_addr);
        r.add(1).write_unaligned(u64::from(bytes) | (u64::from(flags) << 32));
        r.add(2).write_unaligned(0);
        r.add(3).write_unaligned(0);
        zero_amd_32(sec_ptr);
    }
}

/// Strictly self-verifies AMD RDNA2 (`amdxc64`) linear descriptor layout on the
/// live D3D12 device: tests raw buffer SRV, 2D texture SRV, CBV, null views,
/// `CopyDescriptorsSimple` invariance, and direct shader-visible GPU-BAR writes.
fn amd_direct_driver() -> Option<AmdDirectDriver> {
    static DRIVER: std::sync::OnceLock<Option<AmdDirectDriver>> = std::sync::OnceLock::new();
    *DRIVER.get_or_init(|| {
        if !amd_direct_on() {
            return None;
        }
        let fail = |step: &str| -> Option<AmdDirectDriver> {
            #[cfg(test)]
            eprintln!("AMD_DIRECT_FAIL: {step}");
            tracing::warn!(step, "AMD direct GPU-BAR descriptors (VICTORY_AMD_DIRECT_DESC): probe fell back");
            None
        };
        let Some(host) = host() else {
            return fail("no_host");
        };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let step = unsafe { host.device.GetDescriptorHandleIncrementSize(kind) } as usize;
        if step != 32 {
            return fail("step_not_32");
        }
        let make_heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| -> Option<ID3D12DescriptorHeap> {
            unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: 8,
                    Flags: flags,
                    NodeMask: 0,
                })
            }
            .ok()
        };
        let Some(cpu_heap) = make_heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE) else {
            return fail("cpu_heap");
        };
        let Some(sv_heap) = make_heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) else {
            return fail("sv_heap");
        };
        let Some((buf, _)) = host.shared_buffer(1 << 16) else {
            return fail("shared_buffer");
        };
        let cpu_start = unsafe { cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let sv_start = unsafe { sv_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let base_gpu = unsafe { buf.GetGPUVirtualAddress() };
        if base_gpu >> 48 != 0 {
            return fail("gpu_va_gt_48");
        }
        let all8 = [0, 1, 2, 3, 4, 5, 6, 7];
        let Some((cpu_rec, cpu_sec)) = amd_linear_bases(cpu_start, 32, &all8) else {
            return fail("cpu_linear");
        };
        let Some((sv_rec, sv_sec)) = amd_linear_bases(sv_start, 32, &all8) else {
            return fail("sv_linear");
        };
        let cpu_h = |k: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start + k * 32 };
        let sv_h = |k: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: sv_start + k * 32 };
        let zeros = [0u8; 32];

        // 1. Verify raw buffer SRV format on two distinct (address, size) pairs.
        let make_raw = |slot: usize, first: u64, count: u32| {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: count,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            unsafe { host.device.CreateShaderResourceView(&buf, Some(&desc), cpu_h(slot)) };
        };
        make_raw(0, 8, 100);
        make_raw(1, 64, 256);
        let (Some((a0, s0, f0)), Some((a1, s1, f1))) = (amd_record(cpu_rec), amd_record(cpu_rec + 32)) else {
            return fail("raw_record_parse");
        };
        if a0 != base_gpu + 32
            || s0 != 400
            || a1 != base_gpu + 256
            || s1 != 1024
            || f0 != f1
            || read_32(cpu_sec) != Some(zeros)
            || read_32(cpu_sec + 32) != Some(zeros)
        {
            return fail("raw_record_mismatch");
        }
        let raw_srv_flags = f0;
        let Some(sv_e0_before) = read_32(sv_start) else {
            return fail("sv_e0_read");
        };
        unsafe { host.device.CopyDescriptorsSimple(1, sv_h(0), cpu_h(0), kind) };
        if read_32(sv_rec) != read_32(cpu_rec)
            || read_32(sv_sec) != Some(zeros)
            || read_32(sv_start).is_none_or(|b| b[..16] != sv_e0_before[..16])
        {
            return fail("raw_copy_mismatch");
        }

        // 2. Verify 2D texture SRV copies purely via (rec, sec) without mutating handle entry.
        let mut tex: Option<ID3D12Resource> = None;
        if unsafe {
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 4,
                    Height: 4,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex,
            )
        }
        .is_err()
        {
            return fail("tex_create");
        }
        let Some(tex) = tex else {
            return fail("tex_none");
        };
        let Some(sv_e5_before) = read_32(sv_start + 5 * 32) else {
            return fail("sv_e5_read");
        };
        unsafe {
            host.device.CreateShaderResourceView(&tex, None, cpu_h(5));
            host.device.CopyDescriptorsSimple(1, sv_h(5), cpu_h(5), kind);
        }
        if read_32(sv_rec + 5 * 32) != read_32(cpu_rec + 5 * 32)
            || read_32(sv_sec + 5 * 32) != read_32(cpu_sec + 5 * 32)
            || read_32(sv_start + 5 * 32).is_none_or(|b| b[..16] != sv_e5_before[..16])
        {
            return fail("tex_copy_mismatch");
        }

        // 3. Probe optional CBV format on two distinct 256B-aligned ranges
        //    (RDNA2 encodes 16-byte stride in bits [61:48] of qword0 and
        //    `SizeInBytes / 16` in word2).
        let cbv0 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: base_gpu + 256,
            SizeInBytes: 256,
        };
        let cbv1 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: base_gpu + 512,
            SizeInBytes: 1024,
        };
        unsafe {
            host.device.CreateConstantBufferView(Some(&cbv0), cpu_h(2));
            host.device.CreateConstantBufferView(Some(&cbv1), cpu_h(3));
            host.device.CopyDescriptorsSimple(1, sv_h(2), cpu_h(2), kind);
        }
        let cbv_flags = match (amd_record(cpu_rec + 2 * 32), amd_record(cpu_rec + 3 * 32)) {
            (Some((ca0, cs0, cf0)), Some((ca1, cs1, cf1))) => {
                let addr_mask = (1u64 << 48) - 1;
                let hi0 = ca0 & !addr_mask;
                let hi1 = ca1 & !addr_mask;
                if (ca0 & addr_mask) == base_gpu + 256
                    && (ca1 & addr_mask) == base_gpu + 512
                    && hi0 == hi1
                    && cs0 == 256 / 16
                    && cs1 == 1024 / 16
                    && cf0 == cf1
                    && read_32(cpu_sec + 2 * 32) == Some(zeros)
                    && read_32(cpu_sec + 3 * 32) == Some(zeros)
                    && read_32(sv_rec + 2 * 32) == read_32(cpu_rec + 2 * 32)
                    && read_32(sv_sec + 2 * 32) == Some(zeros)
                {
                    Some((hi0, cf0))
                } else {
                    None
                }
            }
            _ => None,
        };

        // 4. Capture verified null CBV, null raw buffer SRV, and null generic view templates
        //    (all three must have all-zero secondary descriptors in shader-visible GPU-BAR).
        let null_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
        unsafe {
            host.device.CreateConstantBufferView(Some(&null_cbv), cpu_h(4));
            host.device.CopyDescriptorsSimple(1, sv_h(4), cpu_h(4), kind);
        }
        let Some(null_cbv_rec) = read_32(sv_rec + 4 * 32) else {
            return fail("null_cbv_read");
        };
        if read_32(sv_sec + 4 * 32) != Some(zeros) {
            return fail("null_cbv_sec_nonzero");
        }
        make_null_buffer_view(cpu_h(6));
        unsafe { host.device.CopyDescriptorsSimple(1, sv_h(6), cpu_h(6), kind) };
        let Some(null_raw_rec) = read_32(sv_rec + 6 * 32) else {
            return fail("null_raw_read");
        };
        if read_32(sv_sec + 6 * 32) != Some(zeros) {
            return fail("null_raw_sec_nonzero");
        }
        make_null_view(cpu_h(7));
        unsafe { host.device.CopyDescriptorsSimple(1, sv_h(7), cpu_h(7), kind) };
        let Some(null_view_rec) = read_32(sv_rec + 7 * 32) else {
            return fail("null_view_read");
        };
        if read_32(sv_sec + 7 * 32) != Some(zeros) {
            return fail("null_view_sec_nonzero");
        }

        // 5. Verify direct CPU write into shader-visible GPU-BAR descriptor slot 4,
        //    including 4-byte-aligned base address encoding (`base_gpu + 4`, matching
        //    proven RDNA2+ `VICTORY_RAW_MOVE_AMD` hardware `s#` addressing without
        //    calling D3D12's 16B-restricted `CreateShaderResourceView(RAW)`).
        unsafe {
            write_amd_buffer_desc(sv_rec + 4 * 32, sv_sec + 4 * 32, base_gpu + 4, 512, raw_srv_flags);
        }
        let raw_4b_ok = amd_record(sv_rec + 4 * 32) == Some((base_gpu + 4, 512, raw_srv_flags))
            && read_32(sv_sec + 4 * 32) == Some(zeros);
        unsafe {
            write_amd_buffer_desc(sv_rec + 4 * 32, sv_sec + 4 * 32, base_gpu + 64, 512, raw_srv_flags);
        }
        if amd_record(sv_rec + 4 * 32) != Some((base_gpu + 64, 512, raw_srv_flags))
            || read_32(sv_sec + 4 * 32) != Some(zeros)
        {
            return fail("sv_direct_write");
        }

        tracing::info!(
            raw_flags = format_args!("{raw_srv_flags:#x}"),
            raw_4b_ok,
            cbv_flags = ?cbv_flags.map(|(hi, f)| format!("{hi:#x}/{f:#x}")),
            "AMD direct GPU-BAR descriptors (VICTORY_AMD_DIRECT_DESC=1): active"
        );
        Some(AmdDirectDriver {
            raw_srv_flags,
            raw_4b_ok,
            cbv_flags,
            null_cbv_rec,
            null_raw_rec,
            null_view_rec,
        })
    })
}

#[cfg(test)]
mod amd_direct_tests {
    use super::*;

    #[test]
    fn amd_direct_driver_probe_runs() {
        if let Some(d) = amd_direct_driver() {
            eprintln!(
                "AMD_DIRECT_ACTIVE raw_flags={:#x} cbv_flags={:?}",
                d.raw_srv_flags,
                d.cbv_flags.map(|(hi, f)| format!("{hi:#x}/{f:#x}"))
            );
            // Also verify HostHeap::new and ListViews::new pick up amd_direct cleanly.
            let h = HostHeap::new(false, 4096).expect("host view heap");
            assert!(h.has_amd_direct(), "HostHeap should activate amd_direct when driver probe passed");
            let lv = ListViews::new().expect("ListViews");
            assert!(lv.amd_direct.is_some(), "ListViews should activate amd_direct when driver probe passed");
        } else {
            eprintln!("AMD_DIRECT_FALLBACK (non-AMD or layout mismatch)");
        }
    }

    #[test]
    fn texture_queue_hot_snapshot_matches_slots_across_lifecycle() {
        let mut q = TextureQueue::default();
        q.written(10, 1, 1, false);
        q.written(20, 2, 2, false);
        q.written(30, 3, 5, false);
        q.later(10, 1, 3, 8);
        q.partly(20, 2, 4, 4096);
        q.recheck(30, 3, 4, TextureRecheck::default());
        q.written(40, 4, 4, false);
        q.done(10, 1);
        q.remove(30);
        q.changed(40, 5, 5);
        assert_eq!(q.hot.len(), q.slots.len());
        assert_eq!(q.pos.len(), q.slots.len());
        let (due, census) = TextureQueue::all_due_and_census_from_hot(&q.hot, 5, true);
        assert_eq!(census[0], 2);
        assert_eq!(census[1], 2);
        assert_eq!(census[3], 1);
        assert_eq!(TextureQueue::in_order(due, 10).len(), 2);
    }

    #[test]
    fn twin_bitset_tracks_across_word_boundaries() {
        let count = 128u32;
        let words: Box<[std::sync::atomic::AtomicU64]> = (0..(count as usize).div_ceil(64))
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        for idx in [0u32, 63, 64, 127] {
            assert!(!twin_mask_get(&words, count, idx));
            twin_mask_set(&words, count, idx);
            assert!(twin_mask_get(&words, count, idx));
        }
        assert!(!twin_mask_get(&words, count, 128));
        twin_mask_set(&words, count, 128);
        assert!(!twin_mask_take(&words, count, 128));

        assert!(twin_mask_take(&words, count, 63));
        assert!(!twin_mask_take(&words, count, 63));
        assert!(twin_mask_get(&words, count, 64));
        assert!(twin_mask_take(&words, count, 0));
        assert!(twin_mask_take(&words, count, 127));
        assert!(twin_mask_take(&words, count, 64));
    }

    #[test]
    fn ephemeral_mru_slot_and_layout() {
        assert_eq!(std::mem::size_of::<PlacedMruEntry>(), 64);
        assert_eq!(std::mem::align_of::<PlacedMruEntry>(), 64);
        assert_eq!(std::mem::size_of::<CbvMruEntry>(), 64);
        assert_eq!(std::mem::align_of::<CbvMruEntry>(), 64);
        assert_eq!(std::mem::size_of::<[u64; PLACED_MRU_WAYS]>(), 64);
        assert_eq!(std::mem::size_of::<[u64; CBV_MRU_WAYS]>(), 64);
        assert_eq!(PLACED_MRU_SLOTS, 65536);
        assert_eq!(CBV_MRU_SLOTS, 32768);
        assert_eq!(SLAB_SHADOW_SETS * SLAB_SHADOW_WAYS, 256);
        assert_eq!(RECENT_SHADOWS_CAP, 8);

        // Verify RTAS SRV detection helper.
        let rtas_v = View::Shader(0, Some([0, RTAS_VIEW_DIM, 5768, 0, 0x1000, 0, 0, 0, 0, 0]));
        let tex_v = View::Shader(0x1000, Some([28, 4, 5768, 0, 1, 0, 0, 0, 0, 0]));
        assert!(is_rtas_view(&rtas_v));
        assert!(!is_rtas_view(&tex_v));

        // Verify compact AMD buffer record expansion and CbvMruEntry inline reconstruction.
        let rec16 = make_amd_buffer_rec16(0x0000_1234_5678_9abc, 512, 0xdead_beef);
        assert_eq!(
            expand_amd_buffer_rec(rec16),
            make_amd_buffer_rec(0x0000_1234_5678_9abc, 512, 0xdead_beef)
        );
        let driver = AmdDirectDriver {
            raw_srv_flags: 0x0002_0000,
            raw_4b_ok: true,
            cbv_flags: Some((16u64 << 48, 0x0002_1000)),
            null_cbv_rec: [0x11; 32],
            null_raw_rec: [0x22; 32],
            null_view_rec: [0x33; 32],
        };
        let mut cbv = CbvMruEntry::empty();
        cbv.gpu = 0x0000_0001_0000_0100;
        cbv.twin_bytes = 256;
        cbv.main_cbv_blocks = 16;
        assert_eq!(
            cbv.main_rec(&driver),
            make_amd_buffer_rec(cbv.gpu | (16u64 << 48), 16, 0x0002_1000)
        );
        assert_eq!(
            cbv.twin_rec(&driver),
            make_amd_buffer_rec(cbv.gpu, 256, 0x0002_0000)
        );
        cbv.main_cbv_blocks = 0;
        assert_eq!(cbv.main_rec(&driver), driver.null_cbv_rec);

        let mut p_low = false;
        let mut p_high = false;
        let mut c_low = false;
        let mut c_high = false;
        let mut s_low = false;
        let mut s_high = false;
        for i in 0..8192u64 {
            let k = i.wrapping_mul(0x517c_c1b7_2722_0a95) ^ 1;
            let ps = ListViews::placed_set(k);
            assert!(ps < PLACED_MRU_SETS);
            if ps < PLACED_MRU_SETS / 2 { p_low = true; } else { p_high = true; }
            let cs = ListViews::cbv_set(k);
            assert!(cs < CBV_MRU_SETS);
            if cs < CBV_MRU_SETS / 2 { c_low = true; } else { c_high = true; }
            let ss = slab_shadow_set(i << 21);
            assert!(ss < SLAB_SHADOW_SETS);
            if ss < SLAB_SHADOW_SETS / 2 { s_low = true; } else { s_high = true; }
        }
        assert!(p_low && p_high && c_low && c_high && s_low && s_high);

        // Verify 8-way set-associative 7-bit tree-PLRU keeps all 8 colliding keys and evicts cold victim.
        let k0 = 1u64;
        let target_set = ListViews::placed_set(k0);
        let mut colliding = [k0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut next_cand = 2u64;
        for slot in &mut colliding[1..] {
            let found = (next_cand..)
                .find(|&cand| ListViews::placed_set(cand) == target_set)
                .expect("colliding key");
            *slot = found;
            next_cand = found + 1;
        }
        let [k0, k1, k2, k3, k4, k5, k6, k7, k8] = colliding;

        let mut ways = [0u64; 8];
        let mut lru = 0u8;
        let insert = |ways: &mut [u64; 8], lru: &mut u8, k: u64| {
            let v = plru8_victim(ways, *lru);
            ways[v] = k;
            *lru = plru8_touch(*lru, v);
        };
        for k in [k0, k1, k2, k3, k4, k5, k6, k7] {
            insert(&mut ways, &mut lru, k);
        }
        assert_eq!(
            ways,
            [k0, k1, k2, k3, k4, k5, k6, k7],
            "all 8 ways hold colliding keys without eviction"
        );
        assert_eq!(plru8_find(&ways, k5), Some(5));
        assert_eq!(plru8_find(&ways, k8), None);
        // After filling ways 0..8 in order, oldest victim is way 0.
        assert_eq!(plru8_victim(&ways, lru), 0);
        // Touch way 0 (k0) so root flips to right half -> oldest right-half victim is way 4 (k4).
        lru = plru8_touch(lru, 0);
        assert_eq!(plru8_victim(&ways, lru), 4);
        insert(&mut ways, &mut lru, k8);
        assert_eq!(
            ways,
            [k0, k1, k2, k3, k8, k5, k6, k7],
            "tree-PLRU victim (way 4) evicted, MRU way 0 preserved"
        );
        // Next victim flips back to left half -> way 2 (k2, since way 0 was just touched).
        assert_eq!(plru8_victim(&ways, lru), 2);
    }

    #[test]
    fn placed_raw_srv_twin_always_matches_main() {
        let before = TWINS[0].load(std::sync::atomic::Ordering::Relaxed);
        for width in [64u64, 256, 260, 4096, 1_048_579] {
            for first in [0u64, 4, 8, 64, 256] {
                for count in [1u32, 4, 16, 128] {
                    if buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, width) {
                        assert_eq!(
                            twin_window(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, width),
                            Some((first, count, 0)),
                            "width={width} first={first} count={count}"
                        );
                    }
                }
            }
        }
        // Restore TWINS[0] delta if any unit tests inspect it (avoid polluting process counter).
        let added = TWINS[0].load(std::sync::atomic::Ordering::Relaxed) - before;
        if added > 0 {
            TWINS[0].fetch_sub(added, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[test]
    fn placed_bias_direct_descriptor_matches_d3d12_on_live_gpu() {
        let Some(d) = amd_direct_driver() else {
            eprintln!("AMD_DIRECT_SKIP_BIAS_TEST (non-AMD or layout mismatch)");
            return;
        };
        let Some(host) = crate::host::host() else {
            return;
        };
        const K64: usize = 64 << 10;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        unsafe {
            let base = windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                3 * K64,
                windows_sys::Win32::System::Memory::MEM_RESERVE
                    | windows_sys::Win32::System::Memory::MEM_COMMIT
                    | MEM_WRITE_WATCH,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!base.is_null(), "VirtualAlloc failed");
            let bias = 0x1000u64;
            let start = base as u64 + bias;
            let len = K64 as u64 + 0x2000;
            let placed = crate::inplace::place_part(&host.device, start, len)
                .unwrap_or_else(|e| panic!("place_part failed: {e:?}"));
            let shadow = crate::shadow::Shadow::placed_for_test(placed, start, len);

            // 1. Verify offset_in handles high 64-bit start > len.
            let view_addr = start + 0x200;
            assert_eq!(shadow.offset_in(view_addr), Some(0x200));
            assert_eq!(shadow.offset_in(start + len), None);

            // 2. Verify buffer_gpu() + offset(view_addr) == gpu(view_addr) with non-zero bias.
            let first = shadow.offset(view_addr) / 4;
            let direct_gpu = shadow.buffer_gpu() + first * 4;
            assert_eq!(direct_gpu, shadow.gpu(view_addr), "buffer_gpu + offset must avoid bias double-count");
            assert_ne!(
                shadow.gpu(shadow.span().0) + first * 4,
                shadow.gpu(view_addr),
                "regression check: shadow.gpu(span_start) + first*4 double-counts bias"
            );

            // 3. Compare AMD direct 32-byte raw SRV record byte-for-byte with D3D12 CreateShaderResourceView.
            let cpu_heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("CreateDescriptorHeap");
            let cpu_start = cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = host
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let (rec_base, sec_base) =
                amd_linear_bases(cpu_start, step, &[0, 1]).expect("amd_linear_bases");
            let bytes = 512u32;
            let raw_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: bytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            host.device.CreateShaderResourceView(
                &shadow.buffer,
                Some(&raw_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start },
            );
            let d3d_rec = *(rec_base as *const [u8; 32]);
            let d3d_sec = *(sec_base as *const [u8; 32]);
            let direct_rec = make_amd_buffer_rec(direct_gpu, bytes, d.raw_srv_flags);
            assert_eq!(direct_rec, d3d_rec, "AMD direct raw SRV must match D3D12 with bias != 0");
            assert_eq!(d3d_sec, [0u8; 32], "secondary descriptor must be zero");

            eprintln!(
                "LIVE_GPU_BIAS_VERIFIED start={:#x} bias={:#x} direct_gpu={:#x} first_elem={}",
                start, bias, direct_gpu, first
            );

            drop(cpu_heap);
            drop(shadow);
            for _ in 0..500 {
                if windows_sys::Win32::System::Memory::VirtualFree(
                    base.cast(),
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                ) != 0
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }

    #[test]
    fn placed_buf_meta_matches_legacy_checks() {
        // Console DXGI format values: 39 = R32_TYPELESS, 0 = UNKNOWN, 2 = R32G32B32A32_FLOAT.
        let mk_words = |fmt: u32, first: u32, num: u32, stride: u32, flags: u32| -> [u32; 10] {
            [fmt, 1, 0, 0, first, 0, num, stride, flags, 0]
        };
        // (a) Native raw R32_TYPELESS view
        let raw_w = mk_words(39, 8, 64, 0, 1);
        let m_raw = placed_buf_meta_from_words(4096, &raw_w).expect("raw meta");
        assert!(m_raw.is_raw);
        assert_eq!((m_raw.start_off, m_raw.view_len, m_raw.stride), (32, 256, 0));

        // (b) Structured UNKNOWN convertible to raw when start % 16 == 0 and bytes % 4 == 0
        let str_w = mk_words(0, 2, 10, 16, 0);
        let m_str = placed_buf_meta_from_words(4096, &str_w).expect("structured meta");
        assert!(!m_str.is_raw);
        assert_eq!((m_str.start_off, m_str.view_len, m_str.stride), (32, 160, 16));
        assert!(raw_window(0, 2, 10, 16).is_some());

        // (c) Typed R32G32B32A32_FLOAT -> None (cannot use direct raw path)
        let typed_w = mk_words(2, 0, 16, 0, 0);
        assert!(placed_buf_meta_from_words(4096, &typed_w).is_none());

        // (d) NumElements == 0 -> None
        let empty_w = mk_words(39, 0, 0, 0, 1);
        assert!(placed_buf_meta_from_words(4096, &empty_w).is_none());
    }

    #[test]
    fn view_stride_and_kind_match_expected_variants() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_stride_and_kind(&uav(12, 0, 0)), (Some(8), VIEW_INTEGER));
        assert_eq!(view_stride_and_kind(&uav(59, 0, 0)), (Some(2), VIEW_INTEGER | VIEW_SIGNED));
        assert_eq!(view_stride_and_kind(&uav(39, 0, 1)), (Some(1), 0));
        assert_eq!(view_stride_and_kind(&uav(0, 24, 0)), (Some(24), 0));
    }

    #[test]
    fn copy_batch_twin_sets_and_any_sec_dirty_match_bitset_semantics() {
        let Some(h) = HostHeap::new(false, 4096) else {
            return;
        };
        let base = h.count;
        assert!(!h.any_sec_dirty(base, 300));
        h.mark_sec_dirty(base + 63);
        h.mark_sec_dirty(base + 260);
        assert!(h.any_sec_dirty(base, 64));
        assert!(!h.any_sec_dirty(base, 63));
        assert!(h.any_sec_dirty(base + 200, 70));
        assert!(!h.any_sec_dirty(base + 64, 196));

        let mut batch = CopyBatch::new();
        for idx in [base + 1, base + 63, base + 64, base + 130, base + 200, base + 300] {
            batch.push_twin_set(&h, idx);
        }
        assert!(batch.clear_pending_twin_set(base + 300));
        assert!(!batch.clear_pending_twin_set(base + 300));
        batch.flush_twin_sets(&h);
        for idx in [base + 1, base + 63, base + 64, base + 130, base + 200] {
            assert!(twin_mask_get(&h.twins, h.twin_count, idx), "idx={idx}");
        }
        assert!(!twin_mask_get(&h.twins, h.twin_count, base + 300));
    }

    #[test]
    fn note_buffer_skips_untracked_null_and_clears_rtas() {
        let Some(h) = HostHeap::new(false, 4096) else {
            return;
        };
        const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        let mut rtas_desc = [0u32; 10];
        (rtas_desc[1], rtas_desc[4], rtas_desc[5]) = (STRUCTURE, 0x1234_5600, 0x42);
        let rtas = View::Shader(0, Some(rtas_desc));
        let slot = 17u32;

        let has_bit = |slots: &Slots, s: u32| -> bool {
            slots
                .0
                .get(s as usize / 64)
                .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & (1u64 << (s % 64)) != 0)
        };

        // Null clear on an untouched slot leaves buffers/rtas_addrs empty and records no buffer change.
        let _ = h.note_buffer(slot, None, true);
        assert!(!has_bit(&h.buffers, slot));
        assert!(!has_bit(&h.rtas_addrs, slot));
        assert!(!has_bit(&h.changed, slot));

        // Setting RTAS tracks it in `rtas_addrs` without polluting `buffers` or `changed`.
        let _ = h.note_buffer(slot, Some(&rtas), true);
        assert!(has_bit(&h.rtas_addrs, slot));
        assert!(!has_bit(&h.buffers, slot));
        assert!(!has_bit(&h.changed, slot));
        if let Some((_, _, data)) = &h.strides {
            let at = victory_shader::emit::VIEW_ADDRESSES as usize / 4 + 2 * slot as usize;
            unsafe {
                assert_eq!((*data as *const u32).add(at).read_volatile(), 0x1234_5600);
                assert_eq!((*data as *const u32).add(at + 1).read_volatile(), 0x42);
            }
        }

        // Null clear on an active RTAS slot removes it from `rtas_addrs` and zeroes `VIEW_ADDRESSES`.
        let _ = h.note_buffer(slot, None, true);
        assert!(!has_bit(&h.rtas_addrs, slot));
        if let Some((_, _, data)) = &h.strides {
            let at = victory_shader::emit::VIEW_ADDRESSES as usize / 4 + 2 * slot as usize;
            unsafe {
                assert_eq!((*data as *const u32).add(at).read_volatile(), 0);
                assert_eq!((*data as *const u32).add(at + 1).read_volatile(), 0);
            }
        }

        // Plant a sentinel into `VIEW_ADDRESSES` on an untouched slot, null-clear it,
        // and verify `note_buffer` does NOT touch WC memory.
        let untouched = 19u32;
        if let Some((_, _, data)) = &h.strides {
            let at = victory_shader::emit::VIEW_ADDRESSES as usize / 4 + 2 * untouched as usize;
            unsafe {
                (*data as *mut u32).add(at).write_volatile(0xdead_beef);
                let _ = h.note_buffer(untouched, None, true);
                assert_eq!((*data as *const u32).add(at).read_volatile(), 0xdead_beef);
                (*data as *mut u32).add(at).write_volatile(0);
            }
        }
    }

    #[test]
    fn copy_batch_twin_clears_and_any_twin_set_match_bitset() {
        let Some(h) = HostHeap::new(false, 4096) else {
            return;
        };
        let base = h.count;
        let mut batch = CopyBatch::new();
        for idx in [base + 2, base + 63, base + 64, base + 129] {
            batch.push_twin_set(&h, idx);
        }
        batch.flush_twin_sets(&h);

        assert!(!h.any_twin_set(base, 2));
        assert!(h.any_twin_set(base, 3));
        assert!(h.any_twin_set(base + 63, 1));
        assert!(!h.any_twin_set(base + 65, 64));
        assert!(h.any_twin_set(base + 65, 65));
        assert!(h.any_twin_set(base + 129, 1));

        // Batch clears on base+2, base+64, and base+63; then re-set base+63 to cancel its clear.
        batch.push_twin_clear(&h, base + 2);
        batch.push_twin_clear(&h, base + 63);
        batch.push_twin_clear(&h, base + 64);
        batch.push_twin_set(&h, base + 63);
        batch.flush_twin_sets(&h);
        batch.flush_twin_clears(&h);

        assert!(!twin_mask_get(&h.twins, h.twin_count, base + 2));
        assert!(!twin_mask_get(&h.twins, h.twin_count, base + 64));
        assert!(twin_mask_get(&h.twins, h.twin_count, base + 63));
        assert!(twin_mask_get(&h.twins, h.twin_count, base + 129));
        assert!(!h.any_twin_set(base, 63));
        assert!(h.any_twin_set(base + 63, 1));
        assert!(!h.any_twin_set(base + 64, 65));
    }

    #[test]
    fn away_len_tracks_away_insert_and_remove() {
        let Some(h) = HostHeap::new(false, 4096) else {
            return;
        };
        assert_eq!(h.away_len.load(std::sync::atomic::Ordering::Acquire), 0);
        {
            let mut away = h.away.lock().unwrap_or_else(|e| e.into_inner());
            away.insert(5, (0x1234, 1));
            h.away_len.store(away.len(), std::sync::atomic::Ordering::Release);
        }
        assert_eq!(h.away_len.load(std::sync::atomic::Ordering::Acquire), 1);
        h.texture_slot_here(5);
        assert_eq!(h.away_len.load(std::sync::atomic::Ordering::Acquire), 0);
    }

    #[test]
    fn slots_tabled_mask_and_for_each_buffer_slot_of_match_legacy() {
        let Some(h) = HostHeap::new(false, 4096) else {
            return;
        };
        let frame = 42u64;
        let first = h.count.saturating_sub(64);
        let mask = (1u64 << 0) | (1u64 << 7) | (1u64 << 31) | (1u64 << 63);
        h.slots_tabled_mask(first, mask, frame);
        let expected_now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        for k in 0..64u32 {
            let v = h.tabled[first as usize + k as usize].load(std::sync::atomic::Ordering::Acquire);
            if (mask & (1u64 << k)) != 0 {
                assert_eq!(v, expected_now);
            } else {
                assert_eq!(v, 0);
            }
        }

        // Verify `for_each_buffer_slot_of` yields exact same slots as `buffer_slots_of`,
        // and `for_each_buffer_slot_of_not_in` masks out `skip_bits`.
        for idx in [1u32, 16, 17, 63, 64, 128, 255] {
            h.buffers.put(idx);
        }
        let skip_bits = [(1u64 << 16) | (1u64 << 63), 1u64 << (64 - 64)];
        for part in 0..16u32 {
            let mut got = Vec::new();
            h.for_each_buffer_slot_of::<16>(part, |s| got.push(s));
            assert_eq!(got, h.buffer_slots_of::<16>(part));

            let mut filtered = Vec::new();
            h.for_each_buffer_slot_of_not_in::<16>(part as usize, &skip_bits, |s| filtered.push(s));
            let expected: Vec<u32> = got
                .into_iter()
                .filter(|&s| {
                    let w = (s as usize) >> 6;
                    skip_bits.get(w).copied().unwrap_or(0) & (1u64 << (s & 63)) == 0
                })
                .collect();
            assert_eq!(filtered, expected);
        }
    }

    #[test]
    fn copied_before_budgeted_spreads_burst_and_skips_tabled() {
        let Some(h) = HostHeap::new(false, 4096) else {
            return;
        };
        let frame = 10u64;
        // Queue 300 slots at `frame = 10`; mark slots 0..10 as tabled at `frame = 12`.
        h.copied_wait(frame, (0..300u32).collect());
        h.slots_tabled(0, 10, frame + 2);
        // Before `COPIED_GRACE` expires, nothing drains.
        let (early, early_t) = h.copied_before_budgeted(frame + COPIED_GRACE - 1, 250, 64);
        assert!(early.is_empty());
        assert_eq!(early_t, 0);

        // Once expired, drain in bounded 64-slot passes until empty: slots 250..300 (>= mirrored_count)
        // and 0..10 (tabled) are skipped, and every slot in 10..250 (240 slots) is delivered once.
        let mut seen = Vec::new();
        let mut total_skipped = 0u64;
        let mut passes = 0u32;
        loop {
            let (batch, skipped) = h.copied_before_budgeted(frame + COPIED_GRACE, 250, 64);
            assert!(batch.len() <= 64);
            total_skipped += skipped;
            if batch.is_empty() && skipped == 0 {
                break;
            }
            seen.extend(batch);
            passes += 1;
            assert!(passes <= 10);
        }
        seen.sort_unstable();
        assert_eq!(seen, (10..250u32).collect::<Vec<_>>());
        assert_eq!(total_skipped, 60);
    }

    #[test]
    fn zone2_slab_fence_gated_retirement_and_local_epoch_bump() {
        let released = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(u32, u32)>::new()));
        let rel_cb = released.clone();
        let slab = Zone2Slab::new_for_test(
            7,
            100_000,
            2048,
            42,
            Some(std::sync::Arc::new(move |base, len| {
                rel_cb.lock().unwrap_or_else(|e| e.into_inner()).push((base, len));
            })),
        );
        assert_eq!(slab.host_id(), 7);
        assert_eq!(slab.base(), 100_000);
        assert_eq!(slab.len(), 2048);
        assert_eq!(slab.slab_gen(), 42);
        assert!(!slab.is_retired());
        assert_eq!(slab.retire_fence(), 0);

        // Simulate two in-flight command lists pinning the slab while TLS retires it.
        let list_a = std::sync::Arc::clone(&slab);
        let list_b = std::sync::Arc::clone(&slab);
        slab.mark_retired(99);
        assert!(slab.is_retired());
        assert_eq!(slab.retire_fence(), 99);
        drop(slab);
        assert!(released.lock().unwrap().is_empty(), "slab must stay pinned while lists are in flight");

        drop(list_a);
        assert!(released.lock().unwrap().is_empty(), "slab must stay pinned until last GPU list completes");

        drop(list_b);
        assert_eq!(
            *released.lock().unwrap(),
            vec![(100_000, 2048)],
            "slab range must release once TLS and all in-flight lists drop"
        );

        // Local ListViews generation bump must advance list_views_epochs().2 cleanly.
        let e0 = list_views_epochs();
        bump_list_views_local_gen();
        let e1 = list_views_epochs();
        assert_eq!(e1.2, e0.2.wrapping_add(1));

        // Live HostHeap exposes monotonic unique id and slab invalidation gen.
        if let (Some(h1), Some(h2)) = (HostHeap::new(false, 4096), HostHeap::new(false, 4096)) {
            assert_ne!(h1.id(), h2.id());
            let g0 = h1.slab_invalidation_gen();
            let g1 = h1.bump_slab_invalidation_gen();
            assert_eq!(g1, g0 + 1);
            assert_eq!(h1.slab_invalidation_gen(), g1);
        }
    }

    #[test]
    fn host_heap_zone01_compaction_layout_and_null_tail_bounds() {
        let null_4m = (1u32 << 22) - 1; // 4,194,303 (VIEW_HEAP_BITS=22)
        let title_count = 1_245_184u32;
        let zone01 = 360_448u32;

        // Compacted Zone 0+1 on 4M BIG_HEAP: mirrored drops 1,245,184 -> 360,448,
        // tracked total caps at 2^21 (1,736,704 dynamic slots), and 1,024 permanent
        // null slots stay strictly reserved below `null_4m`.
        let (fitted, extra, null_reserve) =
            compact_zone01_layout(title_count, zone01, null_4m, true, true, None);
        assert_eq!(fitted, zone01);
        assert_eq!(extra, COMPACT_TOTAL_TRACKED - zone01);
        assert_eq!(null_reserve, NULL_TABLE_SLOTS);
        assert!(extra >= 1_500_000, "must preserve >=1.5M dynamic headroom, got {extra}");
        assert!(fitted + extra <= null_4m - null_reserve);

        // Rollback (`VICTORY_HEAP_COMPACT=0`): preserves full title count and 4M dynamic span
        // minus the permanent null tail.
        let (uncompacted, extra_off, res_off) =
            compact_zone01_layout(title_count, zone01, null_4m, true, false, None);
        assert_eq!(uncompacted, title_count);
        assert_eq!(res_off, NULL_TABLE_SLOTS);
        assert_eq!(uncompacted + extra_off, null_4m - NULL_TABLE_SLOTS);

        // Explicit `VICTORY_DYNAMIC_SLOTS` override still honored on compacted heaps.
        let (fitted_ov, extra_ov, _) =
            compact_zone01_layout(title_count, zone01, null_4m, true, true, Some(500_000));
        assert_eq!(fitted_ov, zone01);
        assert_eq!(extra_ov, 500_000);

        // Portable 1M heap (NVIDIA): preserves permanent null tail and caps mirrored slots cleanly.
        let null_1m = PORTABLE_VIEWS - 1;
        let (fitted_1m, extra_1m, res_1m) =
            compact_zone01_layout(title_count, title_count, null_1m, false, true, None);
        assert_eq!(res_1m, NULL_TABLE_SLOTS);
        assert_eq!(extra_1m, DYNAMIC);
        assert_eq!(fitted_1m + extra_1m, null_1m - NULL_TABLE_SLOTS);
    }

    #[test]
    fn rtas_view_dimension_11_srv_and_64_slot_bank_on_live_gpu() {
        // Pure 64-slot RTAS bank reservation: 0 slots wasted when RtMode::Off,
        // 64 permanent slots carved out outside dynamic allocator when active.
        assert_eq!(reserve_rtas_bank(false, 4096, 1024, false), (1024, 0, 0));
        assert_eq!(reserve_rtas_bank(true, 2047, 0, true), (0, 0, 0));
        assert_eq!(
            reserve_rtas_bank(false, 4096, 1024, true),
            (1024 - crate::rtas::RTAS_BANK_SLOTS, 4096 + 1024 - crate::rtas::RTAS_BANK_SLOTS, 64)
        );
        // RTAS ViewDimension == 11 must never be misclassified as a texture view.
        let rtas_null = View::Shader(0, Some([0, RTAS_VIEW_DIM, 5768, 0, 0, 0, 0, 0, 0, 0]));
        let rtas_live = View::Shader(0, Some([0, RTAS_VIEW_DIM, 5768, 0, 0x1000_0000, 0x5, 0, 0, 0, 0]));
        assert!(!is_texture_view(&rtas_null));
        assert!(!is_texture_view(&rtas_live));

        // Live GPU (RX 6800 DXR 1.1) verification: emit both Location=0 null RTAS SRV
        // and non-zero 256B-aligned RTAS SRV with zero D3D12 errors or device removal.
        let Some(host) = host() else { return };
        if !crate::rtas::dxr_1_1_supported(&host.device) {
            return;
        }
        let Some(h) = HostHeap::new(false, 16) else { return };
        // Default test run has VICTORY_RT_MODE=off -> 0 bank slots reserved.
        if !crate::rtas::rt_mode().is_active() {
            assert_eq!(h.rtas_bank_len(), 0);
        }

        // 1. Emit null RTAS SRV (Location = 0) through make_twinned AND null_for.
        let made = make_twinned(&rtas_null, h.at(0), None);
        assert!(made.is_some(), "ViewDimension==11 RTAS SRV must succeed via make_twinned");
        null_for(&rtas_null, h.at(1));

        // 2. Allocate a real 256B-aligned DEFAULT RTAS buffer and emit a non-zero RTAS SRV.
        let as_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut as_buf: Option<ID3D12Resource> = None;
        // SAFETY: valid RTAS buffer creation on live DXR 1.1 device.
        let created = unsafe {
            host.device.CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &as_desc,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                None,
                &mut as_buf,
            )
        };
        assert!(created.is_ok(), "RTAS buffer creation failed: {created:?}");
        let as_buf = as_buf.expect("RTAS buffer");
        // SAFETY: live D3D12 buffer resource.
        let gpuva = unsafe { as_buf.GetGPUVirtualAddress() };
        assert!(gpuva != 0 && (gpuva & 0xFF) == 0);
        write_rtas_srv_at(&host.device, gpuva, h.at(2));

        // 3. Verify 0 device errors after Location=0 and non-zero RTAS SRV emissions.
        // SAFETY: plain device health query.
        let reason = unsafe { host.device.GetDeviceRemovedReason() };
        assert!(reason.is_ok(), "D3D12 device error after RTAS SRV emission: {reason:?}");
    }

    #[test]
    fn copy_batch_amd_aligned_flush_matches_scalar_mixed_cbv_placed_tex_null() {
        #[repr(align(32))]
        struct AlignedHeap([[u8; 32]; 16]);
        let mut actual = AlignedHeap([[0xAAu8; 32]; 16]);
        let mut expected = AlignedHeap([[0xAAu8; 32]; 16]);

        let driver = AmdDirectDriver {
            raw_srv_flags: 0x3101_4fac,
            raw_4b_ok: true,
            cbv_flags: Some((0x0010_0000_0000_0000, 0x1101_4fac)),
            null_cbv_rec: [0x11u8; 32],
            null_raw_rec: [0x22u8; 32],
            null_view_rec: [0x33u8; 32],
        };
        let cbv_entry = CbvMruEntry {
            key: 1,
            ready_recording: 0,
            address: 0x1000,
            gpu: 0x0000_0001_2345_6000,
            shadow: None,
            checked_sg: 0,
            ready_epoch: 0,
            ready_wgen: 0,
            cbv_size: 256,
            twin_bytes: 256,
            main_cbv_blocks: 16,
            kind: CBV_KIND_IN_PLACE,
        };
        let tex_src: [u8; 32] = std::array::from_fn(|i| 0x40 + i as u8);
        let placed_gpu = 0x0000_0002_0000_0100u64;
        let placed_bytes = 4096u32;

        // Build mixed contiguous (slots 0..5) + sparse (slot 7, 10, 11) SoA batch.
        let mut buf = AmdRecBuf::new();
        let (mq0, mq1) = cbv_entry.main_qwords(&driver).unwrap();
        buf.push_qwords(0, mq0, mq1);
        expected.0[0] = cbv_entry.main_rec(&driver);

        let pq0 = placed_gpu;
        let pq1 = u64::from(placed_bytes) | (u64::from(driver.raw_srv_flags) << 32);
        buf.push_qwords(1, pq0, pq1);
        expected.0[1] = make_amd_buffer_rec(placed_gpu, placed_bytes, driver.raw_srv_flags);

        // SAFETY: `tex_src` is a live 32-byte array.
        unsafe { buf.push_from(2, tex_src.as_ptr() as usize) };
        expected.0[2] = tex_src;

        let (tq0, tq1) = cbv_entry.twin_qwords(&driver);
        buf.push_qwords(3, tq0, tq1);
        expected.0[3] = cbv_entry.twin_rec(&driver);

        buf.push_bytes(4, driver.null_view_rec);
        expected.0[4] = driver.null_view_rec;

        // Sparse non-contiguous single slot (7) and contiguous pair (10, 11).
        buf.push_bytes(7, driver.null_cbv_rec);
        expected.0[7] = driver.null_cbv_rec;
        buf.push_qwords(10, pq0, pq1);
        expected.0[10] = make_amd_buffer_rec(placed_gpu, placed_bytes, driver.raw_srv_flags);
        buf.push_qwords(11, mq0, mq1);
        expected.0[11] = cbv_entry.main_rec(&driver);

        buf.flush_to(actual.0.as_mut_ptr() as usize);
        assert_eq!(buf.len, 0);
        // Slots written match scalar reference bit-for-bit; untouched slots (5,6,8,9,12..16) stay 0xAA.
        assert_eq!(actual.0, expected.0);

        // Also verify single-slot AVX2 stream path (`VICTORY_SLICE4_SOA=0`) matches bit-for-bit.
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fast() {
            #[repr(align(32))]
            struct AlignedRecs([[u8; 32]; 8]);
            let mut single = AlignedHeap([[0xAAu8; 32]; 16]);
            let dsts = [0u32, 1, 2, 3, 4, 7, 10, 11];
            let recs = AlignedRecs([
                expected.0[0],
                expected.0[1],
                expected.0[2],
                expected.0[3],
                expected.0[4],
                expected.0[7],
                expected.0[10],
                expected.0[11],
            ]);
            // SAFETY: both `single` and `recs` are 32B-aligned and `dsts` are in `0..16`.
            unsafe {
                CopyBatch::flush_amd_soa_avx2_single(
                    single.0.as_mut_ptr() as usize,
                    &dsts,
                    &recs.0,
                )
            };
            assert_eq!(single.0, expected.0);
        }
    }

    #[test]
    fn plru8_avx2_and_lut_match_reference_exhaustively() {
        assert_eq!(std::mem::size_of::<KeySet8>(), 64);
        assert_eq!(std::mem::align_of::<KeySet8>(), 64);

        let keys = KeySet8([0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
        for (way, &k) in keys.iter().enumerate() {
            assert_eq!(plru8_find(&keys, k), Some(way));
            assert_eq!(plru8_find_scalar(&keys, k), Some(way));
        }
        assert_eq!(plru8_find(&keys, 0x99), None);
        assert_eq!(plru8_find(&keys, 0), None);

        // Reference branchy tree-PLRU touch & victim verified against branchless LUTs for all 128 states.
        let ref_touch = |bits: u8, way: usize| -> u8 {
            match way {
                0 => bits | 0b000_1011,
                1 => (bits & !0b000_1000) | 0b000_0011,
                2 => (bits & !0b000_0010) | 0b001_0001,
                3 => (bits & !0b001_0010) | 0b000_0001,
                4 => (bits & !0b000_0001) | 0b010_0100,
                5 => (bits & !0b010_0001) | 0b000_0100,
                6 => (bits & !0b000_0101) | 0b100_0000,
                _ => bits & !0b100_0101,
            }
        };
        let ref_victim = |bits: u8| -> usize {
            if (bits & 1) == 0 {
                if (bits & 2) == 0 {
                    usize::from((bits >> 3) & 1)
                } else {
                    2 + usize::from((bits >> 4) & 1)
                }
            } else if (bits & 4) == 0 {
                4 + usize::from((bits >> 5) & 1)
            } else {
                6 + usize::from((bits >> 6) & 1)
            }
        };
        for bits in 0u8..128 {
            for way in 0..8 {
                assert_eq!(plru8_touch(bits, way), ref_touch(bits, way), "bits={bits:#x} way={way}");
            }
            assert_eq!(plru8_victim(&keys, bits), ref_victim(bits), "full set bits={bits:#x}");
        }
        // Verify empty-slot priority for every single empty position 0..8.
        for empty_way in 0..8 {
            let mut partial = keys;
            partial[empty_way] = 0;
            assert_eq!(plru8_victim(&partial, 0x7F), empty_way);
        }
    }

    #[test]
    fn amd_rec_buf_contiguous_odd_even_and_sparse_64b_wc_flush_exact() {
        #[repr(align(64))]
        struct AlignedHeap64([[u8; 32]; 32]);

        // Contiguous runs across both even (64B-aligned) and odd (32B-aligned) starts
        // and all lengths 1..=17 (exercising odd-head align + 4x32B + 2x32B + 1x32B tails).
        for start in [0u32, 1, 2, 3, 5] {
            for len in 1..=17usize {
                let mut actual = AlignedHeap64([[0xCCu8; 32]; 32]);
                let mut expected = AlignedHeap64([[0xCCu8; 32]; 32]);
                let mut buf = AmdRecBuf::new();
                for i in 0..len {
                    let slot = start + i as u32;
                    let mut rec = [0u8; 32];
                    for (bi, b) in rec.iter_mut().enumerate() {
                        *b = ((slot as usize * 17 + bi * 3 + len) & 0xFF) as u8;
                    }
                    buf.push_bytes(slot, rec);
                    expected.0[slot as usize] = rec;
                }
                assert!(buf.contiguous, "start={start} len={len} must stay contiguous");
                buf.flush_to(actual.0.as_mut_ptr() as usize);
                assert_eq!(buf.len, 0);
                assert!(buf.contiguous, "contiguous flag resets after flush_to");
                assert_eq!(actual.0, expected.0, "contiguous start={start} len={len}");
            }
        }

        // Sparse gapped slots including odd-started run [1, 2, 3, 4] (aligns pair (2,3) to 64B).
        let mut actual = AlignedHeap64([[0xDDu8; 32]; 32]);
        let mut expected = AlignedHeap64([[0xDDu8; 32]; 32]);
        let mut buf = AmdRecBuf::new();
        for &slot in &[1u32, 2, 3, 4, 9, 10, 11, 14, 15, 20] {
            let rec = [slot as u8; 32];
            buf.push_bytes(slot, rec);
            expected.0[slot as usize] = rec;
        }
        assert!(!buf.contiguous);
        buf.flush_to(actual.0.as_mut_ptr() as usize);
        assert_eq!(actual.0, expected.0, "sparse 64B-aligned flush mismatch");
    }

    #[test]
    fn native_256_shadow_mode2_emits_exact_cbv_zero_twins_and_unaligned_falls_back() {
        // 1. Pure unit checks of `encode_native_256_cbv` boundaries & alignment.
        let mock_driver = AmdDirectDriver {
            raw_srv_flags: 0x3101_4fac,
            raw_4b_ok: true,
            cbv_flags: Some((0x0010_0000_0000_0000, 0x1101_4fac)),
            null_cbv_rec: [0x11u8; 32],
            null_raw_rec: [0x22u8; 32],
            null_view_rec: [0x33u8; 32],
        };
        // 256B-aligned, 300B -> aligned_size = 512 <= avail_bytes = 1024 -> exact CBV s# qwords.
        let (q0, q1, blocks) = encode_native_256_cbv(&mock_driver, 0x0000_0010_0000_0200, 1024, 300)
            .expect("256B-aligned in-bounds CBV must encode");
        assert_eq!(blocks, 512 / 16);
        assert_eq!(q0, 0x0000_0010_0000_0200 | 0x0010_0000_0000_0000);
        assert_eq!(q1, u64::from(512u32 / 16) | (u64::from(0x1101_4facu32) << 32));
        // `<256B`-aligned offsets must fall back safely (`None`).
        for misalign in [4u64, 16, 48, 64, 128, 240] {
            assert_eq!(
                encode_native_256_cbv(&mock_driver, 0x0000_0010_0000_0000 + misalign, 4096, 256),
                None,
                "offset +{misalign} must fall back safely"
            );
        }
        // Out-of-bounds (`aligned_size > avail_bytes`), zero size, >48-bit GPUVA -> `None`.
        assert_eq!(encode_native_256_cbv(&mock_driver, 0x0000_0010_0000_0000, 256, 300), None);
        assert_eq!(encode_native_256_cbv(&mock_driver, 0x0000_0010_0000_0000, 4096, 0), None);
        assert_eq!(encode_native_256_cbv(&mock_driver, 1u64 << 48, 4096, 256), None);

        // 2. Live RX 6800 end-to-end verification of `HostHeap::write_ephemeral_direct` (`cbv_mode = 5`)
        //    on a real carded `Shadow` (`!shadow.in_place() && shadow.cbv_shadow_ok(2, ...)`):
        //    proves 256B-aligned CBVs emit the exact native CBV descriptor with 0 twin writes
        //    (both on MRU miss and MRU hit), while `<256B`-aligned and OOB CBVs fall back safely.
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(h) = HostHeap::new(false, 4096) else {
            return;
        };
        let Some(amd) = h.amd_direct else {
            return;
        };
        let Some((stride_hi, cbv_flags)) = amd.driver.cbv_flags else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };

        const SIZE: usize = 65_536;
        // Reserve 128 KiB and commit ONLY the first 64 KiB as plain PAGE_READWRITE
        // (not MEM_WRITE_WATCH / in_place) so `shadow::find` creates a carded shadow
        // (`!shadow.in_place()`) and `[start + 64 KiB, start + 128 KiB)` is guaranteed
        // uncommitted (so OOB tail CBVs cannot spill into an adjacent loose window).
        let base = unsafe {
            let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                SIZE * 2,
                windows_sys::Win32::System::Memory::MEM_RESERVE,
                windows_sys::Win32::System::Memory::PAGE_NOACCESS,
            );
            assert!(!reserved.is_null(), "VirtualAlloc(MEM_RESERVE) failed");
            let committed = windows_sys::Win32::System::Memory::VirtualAlloc(
                reserved,
                SIZE,
                windows_sys::Win32::System::Memory::MEM_COMMIT,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!committed.is_null(), "VirtualAlloc(MEM_COMMIT) failed");
            committed
        };
        let start = base as u64;
        let fake_res = base as usize;
        crate::shadow::register(fake_res, start, SIZE as u64);

        let shadow = crate::shadow::find(start, 256).expect("shadow::find must back registered buffer");
        assert!(
            !shadow.in_place(),
            "test buffer must be a non-in-place shadow to exercise shadow_mode == 2"
        );
        assert!(
            shadow.cbv_shadow_ok(2, start + 512, 300),
            "carded/mapped shadow must satisfy shadow_mode == 2 when not GPU-written"
        );

        let mk_cbv_words = |addr: u64, sz: u32| -> [u32; 3] {
            let [w1, w2] = crate::descriptor::constant_words(addr, sz).expect("inline constant words");
            [VIEW_TAG, w1, w2]
        };

        let dst_slot = h.count; // first dynamic slot
        let sentinel_twin = [0x5Au8; 32];
        if h.raw != 0 {
            // Pre-seed twin slot with sentinel bytes to prove 0 twin writes occurred!
            unsafe {
                std::ptr::copy_nonoverlapping(
                    sentinel_twin.as_ptr(),
                    (amd.rec_base + (h.raw + dst_slot) as usize * 32) as *mut u8,
                    32,
                );
            }
        }

        let aligned_addr = start + 512;
        let aligned_size = 300u32; // rounds to 512B
        let aligned_words = mk_cbv_words(aligned_addr, aligned_size);
        let unaligned_addrs = [start + 4, start + 16, start + 64, start + 128, start + 240];

        let mut batch = CopyBatch::new();
        let mut shadows = TableShadowCollector::new(false);
        h.with_list_views(1001, &mut batch, |session, batch| {
            // (a) Miss on 256B-aligned carded shadow CBV -> `CbvShadow`, 1 main write, 0 twin writes!
            let res_miss = h.write_ephemeral_direct(
                session,
                &list,
                aligned_words,
                crate::descriptor::CONSTANT,
                dst_slot,
                5, // native_256 (`PORT_CBV=0 + VICTORY_NATIVE_CBV_256=1`)
                h.raw != 0,
                1001,
                1,
                1,
                false,
                false,
                batch,
                &mut shadows,
            );
            assert!(
                matches!(res_miss, EphemeralDirect::CbvShadow(_, a, sz) if a == aligned_addr && sz == aligned_size),
                "expected EphemeralDirect::CbvShadow on 256B-aligned shadow_mode==2 miss"
            );
            assert_eq!(batch.amd_main.len, 1, "must emit exactly 1 main native CBV write");
            assert_eq!(batch.amd_twin.len, 0, "native_256 must emit 0 raw twin writes on miss");
            assert_eq!(batch.twin_set_len, 0, "native_256 must not mark any twin bit");
            h.flush_copy_batch(batch);

            // Verify live GPU-BAR bytes at `dst_slot` match exact AMD CBV descriptor & twin is untouched!
            let got_main = read_32(amd.rec_base + dst_slot as usize * 32).expect("read BAR main");
            let exp_gpu = shadow.gpu(aligned_addr);
            assert_eq!(exp_gpu & 0xFF, 0);
            let exp_main = make_amd_buffer_rec(exp_gpu | stride_hi, 512 / 16, cbv_flags);
            assert_eq!(got_main, exp_main, "native_256 shadow_mode==2 main CBV descriptor mismatch");
            if h.raw != 0 {
                let got_twin = read_32(amd.rec_base + (h.raw + dst_slot) as usize * 32).expect("read BAR twin");
                assert_eq!(got_twin, sentinel_twin, "native_256 must leave twin slot untouched");
            }

            // (b) Second call hits `CBV_KIND_NATIVE_256 | CBV_KIND_SHADOW` MRU -> `CbvShadowReady`, STILL 0 twin writes!
            let res_hit = h.write_ephemeral_direct(
                session,
                &list,
                aligned_words,
                crate::descriptor::CONSTANT,
                dst_slot,
                5,
                h.raw != 0,
                1001,
                1,
                1,
                false,
                false,
                batch,
                &mut shadows,
            );
            assert!(
                matches!(res_hit, EphemeralDirect::CbvShadowReady(sz) if sz == aligned_size),
                "expected EphemeralDirect::CbvShadowReady on MRU hit"
            );
            assert_eq!(batch.amd_main.len, 1, "MRU hit must emit 1 main write");
            assert_eq!(batch.amd_twin.len, 0, "MRU hit must emit 0 raw twin writes");
            assert_eq!(batch.twin_set_len, 0, "MRU hit must not mark any twin bit");
            h.flush_copy_batch(batch);

            // (c) `<256B`-aligned CBVs (`+4/+16/+64/+128/+240`) on the same carded shadow must fall back safely!
            for (k, &uaddr) in unaligned_addrs.iter().enumerate() {
                let uwords = mk_cbv_words(uaddr, 256);
                let res_unaligned = h.write_ephemeral_direct(
                    session,
                    &list,
                    uwords,
                    crate::descriptor::CONSTANT,
                    dst_slot + 1 + k as u32,
                    5,
                    h.raw != 0,
                    1001,
                    1,
                    1,
                    false,
                    false,
                    batch,
                    &mut shadows,
                );
                assert!(
                    matches!(res_unaligned, EphemeralDirect::Fallback),
                    "<256B-aligned CBV at {uaddr:#x} must fall back safely"
                );
                assert_eq!(batch.amd_main.len, 0);
                assert_eq!(batch.amd_twin.len, 0);
            }

            // (d) Marking the carded shadow page GPU-written must invalidate the `shadow_mode == 2`
            //     `native_256` MRU entry AND reject subsequent misses cleanly!
            shadow.mark_gpu_written_range(aligned_addr, u64::from(aligned_size));
            assert!(!shadow.cbv_shadow_ok(2, aligned_addr, u64::from(aligned_size)));
            for attempt in 0..2 {
                let res_gpu_written = h.write_ephemeral_direct(
                    session,
                    &list,
                    aligned_words,
                    crate::descriptor::CONSTANT,
                    dst_slot,
                    5,
                    h.raw != 0,
                    1001,
                    1,
                    1,
                    false,
                    false,
                    batch,
                    &mut shadows,
                );
                assert!(
                    matches!(res_gpu_written, EphemeralDirect::Fallback),
                    "GPU-written carded shadow under shadow_mode==2 must fall back safely (attempt {attempt})"
                );
                assert_eq!(batch.amd_main.len, 0);
                assert_eq!(batch.amd_twin.len, 0);
            }
        });

        drop(shadow);
        crate::shadow::unregister(fake_res, start);
        unsafe {
            let _ = windows_sys::Win32::System::Memory::VirtualFree(
                base.cast(),
                0,
                windows_sys::Win32::System::Memory::MEM_RELEASE,
            );
        }
    }

    #[test]
    fn host_heap_gpu_reloc_opt_in_default_off_zero_overhead() {
        // Verify TLS shadow-id cache epoch/heap invalidation and packed-entry encoding.
        let mut tls = GpuRelocTlsCache::new();
        tls.remember(1, 1, 42);
        assert_eq!(tls.mapped_ids[42 & (GpuRelocTlsCache::LEN - 1)], 42);
        tls.remember(1, 2, 7); // epoch bump must clear prior shadow IDs
        assert_eq!(tls.mapped_ids[42 & (GpuRelocTlsCache::LEN - 1)], 0);
        assert_eq!(tls.mapped_ids[7 & (GpuRelocTlsCache::LEN - 1)], 7);
        tls.remember(2, 2, 9); // heap switch must clear prior shadow IDs
        assert_eq!(tls.mapped_ids[7 & (GpuRelocTlsCache::LEN - 1)], 0);
        assert_eq!(tls.mapped_ids[9 & (GpuRelocTlsCache::LEN - 1)], 9);
        assert_ne!(
            GpuRelocHeapEntry::pack_mapped(1, 42),
            GpuRelocHeapEntry::pack_mapped(2, 42)
        );
        // Verify resident TLS page lookup & non-primary/all clearing invariants.
        tls.heap_id = 2;
        tls.primary_resident = GpuRelocResidentSlot {
            xbox_base: 0x1000_0000,
            xbox_safe_end: 0x1100_0000,
            xbox_len_end: 0x1100_0000,
            pc_gpuva_base: 0x20_0000_0000,
            b_gen: 5,
            pt_epoch: 2,
            flags: RELOC_RES_IN_PLACE | RELOC_RES_IS_PRIMARY,
            ..GpuRelocResidentSlot::empty()
        };
        assert!(matches!(
            tls.lookup_resident(2, 2, 5, 0x1000_0100, 256),
            Some(RelocResidentHit::Primary)
        ));
        assert!(tls.lookup_resident(2, 3, 5, 0x1000_0100, 256).is_none());
        assert!(tls.lookup_resident(2, 2, 6, 0x1000_0100, 256).is_none());
        tls.clear_non_primary();
        assert!(matches!(
            tls.lookup_resident(2, 2, 5, 0x1000_0100, 256),
            Some(RelocResidentHit::Primary)
        ));
        tls.clear_all();
        assert!(tls.lookup_resident(2, 2, 5, 0x1000_0100, 256).is_none());

        // Default env has `VICTORY_GPU_DESC_RELOC` unset/0 -> zero-overhead OFF path.
        if crate::gpu_desc_reloc::enabled() {
            return;
        }
        assert!(!has_pending_gpu_reloc());
        assert!(!flush_small_and_has_gpu_reloc());
        let Some(h) = HostHeap::new(false, 4096) else {
            return;
        };
        assert!(!h.gpu_reloc_active());
        assert!(!h.gpu_reloc_map_region(0x05_0000_0000, 0x10_0000_0000, 65_536, 0));
        assert!(!h.gpu_reloc_enqueue(0, crate::gpu_desc_reloc::XboxDescSlot::null()));
        assert_eq!(h.gpu_reloc_telemetry(), (0, 0));
        assert!(!has_pending_gpu_reloc());
    }
}