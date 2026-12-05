//! GPU descriptor relocator compute shader (`cs_5_1`) — Project Native Leap (Leap 2).
//!
//! Translates batches of packed 32-byte Xbox Scarlett RDNA2 buffer descriptors
//! (`CBV`, `PlacedBufferSRV`, `TypedBuffer`, `Null`) into exact PC AMD RDNA2
//! (`amdxc64`) 32-byte hardware `s#` buffer descriptors on the GPU via a single
//! `CS_RelocateDescriptors` compute dispatch backed by a flat 2-level 64 KiB
//! GPU page table covering the 64 GiB Xbox virtual address space
//! (`0x0..0x10_0000_0000`).
//!
//! Strictly opt-in behind `VICTORY_GPU_DESC_RELOC=1` (default `0`). Default
//! `victory.exe` behavior is untouched.

#![allow(dead_code)]

use std::collections::VecDeque;
use std::sync::{
    Mutex, OnceLock, RwLock,
    atomic::{AtomicU32, AtomicU64, Ordering},
};

/// Xbox virtual address space covered by the 2-level GPU page table (64 GiB).
pub const PAGE_TABLE_VA_LIMIT: u64 = 1u64 << 36;
/// Page granule size (64 KiB).
pub const PAGE_SIZE: u64 = 1u64 << 16;
/// Page granule bit shift (`log2(65536) = 16`).
pub const PAGE_SHIFT: u32 = 16;
/// Number of L2 leaf entries per L1 block (`64 * 64 KiB = 4 MiB` per L1 entry).
pub const L2_BLOCK_ENTRIES: usize = 64;
/// L1 directory bit shift (`log2(4 MiB) = 22`).
pub const L1_SHIFT: u32 = 22;
/// Number of L1 directory entries (`64 GiB / 4 MiB = 16,384` entries = 64 KiB).
pub const L1_ENTRIES: usize = 16_384;
/// Sentinel stored in `L1[idx]` when the 4 MiB region has no mapped L2 block.
pub const L1_UNMAPPED: u32 = u32::MAX;

/// Page-table L2 entry flag: entry holds a valid PC GPUVA mapping.
pub const PT_FLAG_VALID: u32 = 1 << 0;
/// Page-table L2 entry flag: backing memory is in-place / ReBAR direct-mapped.
pub const PT_FLAG_IN_PLACE: u32 = 1 << 1;
/// Page-table L2 entry flag: read-only buffer region.
pub const PT_FLAG_READ_ONLY: u32 = 1 << 2;

/// `RelocParams::reloc_flags`: single 32B native 256B-aligned CBV path (`PORT_CBV=0 + VICTORY_NATIVE_CBV_256=1`).
pub const RELOC_FLAG_NATIVE_CBV_256: u32 = 1 << 0;
/// `RelocParams::reloc_flags`: emit raw buffer twin descriptors for `PORT_CBV=1` / raw-view reads.
pub const RELOC_FLAG_EMIT_TWINS: u32 = 1 << 1;
/// `RelocParams::reloc_flags`: hardware supports 4-byte-aligned raw buffer `s#` descriptors.
pub const RELOC_FLAG_RAW_4B_OK: u32 = 1 << 2;
/// `RelocParams::reloc_flags`: `cbv_stride_hi_w1` + `cbv_word3_flags` were verified on this driver.
pub const RELOC_FLAG_CBV_FLAGS_VALID: u32 = 1 << 3;
/// `RelocParams::reloc_flags`: write twin descriptors into `dst_main` at `twin_base_slot + dst_slot`
/// instead of `dst_twin` (used when targeting a unified `HostHeap` GPUVA directly).
pub const RELOC_FLAG_TWIN_IN_MAIN: u32 = 1 << 4;

/// `XboxDescSlot::kind_and_flags` bit: if requested byte size exceeds remaining
/// mapped bytes, emit null instead of clamping to remaining bytes.
pub const SLOT_FLAG_STRICT_OOB: u32 = 1 << 8;

/// Sentinel in `XboxDescSlot::dst_slot_override` indicating linear addressing
/// (`dst_base_slot + thread_idx`).
pub const DST_SLOT_LINEAR: u32 = u32::MAX;

/// Descriptor kind stored in `XboxDescSlot::kind_and_flags & 0xF`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotKind {
    /// Null / cleared descriptor slot.
    Null = 0,
    /// Constant buffer view (`D3D12_CONSTANT_BUFFER_VIEW_DESC`).
    Cbv = 1,
    /// Raw / structured placed buffer SRV matching `descriptor/host.rs` `make_amd_buffer_rec`.
    PlacedBufferSrv = 2,
    /// Typed RDNA2 buffer SRV/UAV preserving hardware `word1[31:16]` stride and `word3` format/swizzle.
    TypedBuffer = 3,
    /// Pre-translated texture descriptor: preserved untouched in-place and tagged in `fallback_mask`.
    TexturePassthrough = 4,
    /// Sampler or unsupported descriptor: preserved untouched in-place and tagged in `fallback_mask`.
    SamplerOrUnsupported = 5,
}

impl SlotKind {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v & 0xF {
            0 => Self::Null,
            1 => Self::Cbv,
            2 => Self::PlacedBufferSrv,
            3 => Self::TypedBuffer,
            4 => Self::TexturePassthrough,
            _ => Self::SamplerOrUnsupported,
        }
    }
}

/// Whether the GPU descriptor relocator is enabled (`VICTORY_GPU_DESC_RELOC=1`, default `0`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_DESC_RELOC").is_some_and(|v| v == "1"))
}

/// Whether the native 256B CBV single-write mode is requested (`VICTORY_NATIVE_CBV_256=1`, default `0`).
pub(crate) fn native_cbv_256_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_CBV_256").is_some_and(|v| v == "1"))
}

/// Default minimum queued descriptor slot count required to launch a GPU
/// `CS_RelocateDescriptors` + `UAV(NULL)` prelude dispatch (`128` slots).
/// Flights below this threshold flush directly to CPU GPU-BAR in `~1 µs` with
/// zero GPU compute dispatch and zero `UAV(NULL)` pipeline flush.
pub const DEFAULT_GPU_RELOC_MIN_BATCH: u32 = 128;

/// Maximum cached system-RAM mirror capacity in `RelocBatchRing` for zero-WC-readback
/// small-batch CPU BAR flushes (`4,096 × 32 B = 128 KiB` ceiling; default `256 × 32 B = 8 KiB`).
pub const MAX_SMALL_CPU_MIRROR_SLOTS: usize = 4_096;

/// Minimum batch size (`VICTORY_GPU_DESC_RELOC_MIN_BATCH`, default `128`) before emitting a
/// GPU `CS_RelocateDescriptors` dispatch + `UAV(NULL)` barrier. `0` forces GPU dispatch for
/// every non-empty flight.
pub(crate) fn min_batch() -> u32 {
    static MIN_BATCH: OnceLock<u32> = OnceLock::new();
    *MIN_BATCH.get_or_init(|| {
        std::env::var("VICTORY_GPU_DESC_RELOC_MIN_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(DEFAULT_GPU_RELOC_MIN_BATCH, |n| {
                n.min(MAX_SMALL_CPU_MIRROR_SLOTS as u32)
            })
    })
}

/// Resident table entry flag: backing memory is `in_place` / ReBAR direct-mapped.
pub const RESIDENT_FLAG_IN_PLACE: u32 = 1 << 0;
/// Resident table entry flag: backing memory is a clean non-GPU-written read-only shadow.
pub const RESIDENT_FLAG_CLEAN_RO: u32 = 1 << 1;

/// One clean, already-mapped Xbox VA range cached in [`GpuPtResidentTable`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuPtResidentEntry {
    pub xbox_va_base: u64,
    pub xbox_va_end: u64,
    pub pc_gpuva_base: u64,
    pub shadow_id: u64,
    pub refresh_gen: u64,
    pub table_gen: u64,
    pub flags: u32,
}

struct ResidentSlot {
    /// Lock-free seqlock sequence counter: `0` = empty, odd = writer active, even = stable.
    seq: AtomicU64,
    entry: std::cell::UnsafeCell<GpuPtResidentEntry>,
}

/// Compact lock-free direct-mapped cache (`256` slots, keyed by `(xbox_va >> 16)`) of clean,
/// non-GPU-written `(xbox_va_base, xbox_va_end, pc_gpuva_base, shadow_id, refresh_gen)` ranges
/// already mapped in [`GpuPageTable`].
///
/// Readers are 100% wait-free (seqlock `Acquire` verify + single `AtomicU64` table generation);
/// writers use a non-blocking CAS so contending worker threads never block each other.
pub struct GpuPtResidentTable {
    table_gen: AtomicU64,
    slots: Box<[ResidentSlot; Self::LEN]>,
}

// SAFETY: `ResidentSlot::entry` is only written while `seq` is odd (exclusive writer via CAS)
// and read with seqlock verification (`s1 == s2 && (s1 & 1) == 0`).
unsafe impl Send for GpuPtResidentTable {}
unsafe impl Sync for GpuPtResidentTable {}

impl Default for GpuPtResidentTable {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuPtResidentTable {
    pub const LEN: usize = 256;

    pub fn new() -> Self {
        let slots: Box<[ResidentSlot]> = (0..Self::LEN)
            .map(|_| ResidentSlot {
                seq: AtomicU64::new(0),
                entry: std::cell::UnsafeCell::new(GpuPtResidentEntry::default()),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let slots: Box<[ResidentSlot; Self::LEN]> =
            slots.try_into().unwrap_or_else(|_| unreachable!());
        Self {
            table_gen: AtomicU64::new(1),
            slots,
        }
    }

    #[inline(always)]
    fn slot_index(xbox_va: u64) -> usize {
        ((xbox_va >> PAGE_SHIFT) as usize) & (Self::LEN - 1)
    }

    /// Current table invalidation generation (bumped whenever any page-table region is unmapped).
    #[inline(always)]
    pub fn generation(&self) -> u64 {
        self.table_gen.load(Ordering::Acquire)
    }

    /// O(1) invalidation of all cached resident ranges (single atomic increment).
    #[inline(always)]
    pub fn invalidate(&self) {
        self.table_gen.fetch_add(1, Ordering::AcqRel);
    }

    /// Non-blocking insert of a proven clean, already-mapped range for the page containing `hit_va`.
    #[inline]
    pub fn insert(
        &self,
        hit_va: u64,
        xbox_va_base: u64,
        xbox_va_end: u64,
        pc_gpuva_base: u64,
        shadow_id: u64,
        refresh_gen: u64,
        flags: u32,
    ) {
        if xbox_va_end <= xbox_va_base || hit_va < xbox_va_base || hit_va >= xbox_va_end {
            return;
        }
        let tgen = self.table_gen.load(Ordering::Acquire);
        let slot = &self.slots[Self::slot_index(hit_va)];
        let s = slot.seq.load(Ordering::Relaxed);
        if (s & 1) != 0 {
            return;
        }
        let odd = s.wrapping_add(1);
        if slot
            .seq
            .compare_exchange(s, odd, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        // SAFETY: `odd` grants exclusive write access to `slot.entry` until `odd + 1` Release store.
        unsafe {
            *slot.entry.get() = GpuPtResidentEntry {
                xbox_va_base,
                xbox_va_end,
                pc_gpuva_base,
                shadow_id,
                refresh_gen,
                table_gen: tgen,
                flags,
            };
        }
        let mut even = odd.wrapping_add(1);
        if even == 0 {
            even = 2;
        }
        slot.seq.store(even, Ordering::Release);
    }

    /// Wait-free O(1) lookup for `[xbox_va, xbox_va + req_len)` validated against
    /// `cur_refresh_gen` and this table's invalidation generation.
    #[inline]
    pub fn lookup(
        &self,
        xbox_va: u64,
        req_len: u64,
        cur_refresh_gen: u64,
    ) -> Option<GpuPtResidentEntry> {
        let end = xbox_va.checked_add(req_len.max(1))?;
        let tgen = self.table_gen.load(Ordering::Acquire);
        let slot = &self.slots[Self::slot_index(xbox_va)];
        let s1 = slot.seq.load(Ordering::Acquire);
        if s1 == 0 || (s1 & 1) != 0 {
            return None;
        }
        // SAFETY: POD copy verified by seqlock `s1 == s2` below.
        let entry = unsafe { *slot.entry.get() };
        std::sync::atomic::fence(Ordering::Acquire);
        let s2 = slot.seq.load(Ordering::Relaxed);
        if s1 != s2 {
            return None;
        }
        if entry.table_gen == tgen
            && entry.refresh_gen == cur_refresh_gen
            && xbox_va >= entry.xbox_va_base
            && end <= entry.xbox_va_end
        {
            Some(entry)
        } else {
            None
        }
    }
}

/// One 16-byte L2 leaf entry in the 2-level GPU Page Table (covers one 64 KiB Xbox page).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageTableL2Entry {
    /// PC GPU virtual address corresponding to offset `0` of this 64 KiB Xbox page.
    pub pc_gpuva_base: u64,
    /// Contiguous valid bytes remaining from offset `0` of this 64 KiB page to the
    /// end of the PC backing allocation (clamped to `u32::MAX`; `0` = unmapped).
    pub byte_limit: u32,
    /// `PT_FLAG_*` bits (`PT_FLAG_VALID` required for lookup hit).
    pub flags: u32,
}

/// Default initial L2 leaf-block capacity in VRAM (`4,096 × 1 KiB = 4 MiB`,
/// covering `16 GiB` of mapped Xbox arenas; `64 KiB` L1 + `4 MiB` L2 = `~4.06 MiB`).
pub const DEFAULT_L2_BLOCK_CAPACITY: u32 = 4_096;
/// Minimum flight ring depth supported by [`d3d12::RelocBatchRing`] (`>= 64` flights).
pub const RELOC_RING_FRAMES: usize = 64;
/// Nominal per-frame descriptor slot budget (`65,536 × 32B = 2 MiB`).
pub const RELOC_RING_SLOTS_PER_FRAME: u32 = 65_536;
/// Total contiguous slot capacity of the fence-gated [`d3d12::RelocBatchRing`]
/// (`262,144 × 32B = 8 MiB`, covering ~4+ full frames / ~100+ flights in flight).
pub const RELOC_RING_CAPACITY_SLOTS: u32 = 262_144;
/// Maximum simultaneous in-flight dispatches tracked by [`d3d12::RelocBatchRing`]
/// (`512 × 256B = 128 KiB` CBV ring, well above ~26 flights/frame × 3 frames in flight).
pub const RELOC_MAX_INFLIGHT_DISPATCHES: usize = 512;

/// Number of `u64` bitset words covering all `L1_ENTRIES` (`16,384 / 64 = 256`).
const L1_DIRTY_WORDS: usize = L1_ENTRIES / 64;

/// CPU-side builder for the flat 2-level GPU Page Table (`64 KiB` granule over `64 GiB`)
/// with incremental dirty tracking of L1 dwords and 1 KiB L2 leaf blocks.
pub struct GpuPageTable {
    /// L1 directory: 16,384 `u32` entries (64 KiB), each holding an L2 block index or `L1_UNMAPPED`.
    pub l1: Box<[u32; L1_ENTRIES]>,
    /// Contiguous L2 leaf table allocated in blocks of 64 entries (1 KiB per mapped 4 MiB VA slice).
    pub l2: Vec<PageTableL2Entry>,
    /// Per-L1-entry dirty bitset (`1` bit per L1 dword = 2 KiB).
    dirty_l1: Box<[u64; L1_DIRTY_WORDS]>,
    /// Per-L2-block dirty bitset (`1` bit per 1 KiB L2 block of 64 entries).
    dirty_l2_blocks: Vec<u64>,
    /// True until the full 64 KiB L1 directory has been uploaded at least once.
    full_l1_dirty: bool,
    /// Fast summary flag: true whenever any L1 dword or L2 block has pending GPU uploads.
    any_dirty: bool,
}

impl Default for GpuPageTable {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuPageTable {
    /// Creates an empty 64 GiB page table (`L1` filled with `L1_UNMAPPED`, 1 dummy zero L2 block).
    pub fn new() -> Self {
        let l1 = vec![L1_UNMAPPED; L1_ENTRIES].into_boxed_slice();
        let l1: Box<[u32; L1_ENTRIES]> = l1.try_into().unwrap_or_else(|_| unreachable!());
        let dirty_l1 = vec![0u64; L1_DIRTY_WORDS].into_boxed_slice();
        let dirty_l1: Box<[u64; L1_DIRTY_WORDS]> =
            dirty_l1.try_into().unwrap_or_else(|_| unreachable!());
        // Pre-allocate block 0 as empty so the GPU SRV buffer is never zero-sized.
        let l2 = vec![PageTableL2Entry::default(); L2_BLOCK_ENTRIES];
        Self {
            l1,
            l2,
            dirty_l1,
            dirty_l2_blocks: vec![1u64], // block 0 dirty initially
            full_l1_dirty: true,
            any_dirty: true,
        }
    }

    #[inline]
    fn mark_l1_dirty(&mut self, l1_idx: usize) {
        self.dirty_l1[l1_idx >> 6] |= 1u64 << (l1_idx & 63);
        self.any_dirty = true;
    }

    #[inline]
    fn mark_l2_block_dirty(&mut self, block: u32) {
        let b = block as usize;
        let word = b >> 6;
        if word >= self.dirty_l2_blocks.len() {
            self.dirty_l2_blocks.resize(word + 1, 0);
        }
        self.dirty_l2_blocks[word] |= 1u64 << (b & 63);
        self.any_dirty = true;
    }

    /// Number of allocated 1 KiB L2 blocks (each block holds `L2_BLOCK_ENTRIES = 64` entries).
    #[inline]
    pub fn l2_block_count(&self) -> u32 {
        (self.l2.len() / L2_BLOCK_ENTRIES) as u32
    }

    /// True if any L1 dword or L2 block has been modified since the last [`Self::drain_dirty`].
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.any_dirty || self.full_l1_dirty
    }

    /// Marks the entire L1 directory and all allocated L2 blocks dirty (used when VRAM L2 grows).
    pub fn mark_all_dirty(&mut self) {
        self.full_l1_dirty = true;
        let blocks = self.l2.len() / L2_BLOCK_ENTRIES;
        let words = blocks.div_ceil(64);
        self.dirty_l2_blocks.resize(words, 0);
        for (wi, w) in self.dirty_l2_blocks.iter_mut().enumerate() {
            let rem = blocks.saturating_sub(wi * 64);
            *w = if rem >= 64 {
                u64::MAX
            } else if rem == 0 {
                0
            } else {
                (1u64 << rem) - 1
            };
        }
        self.any_dirty = true;
    }

    /// Marks all allocated L2 blocks dirty without re-uploading clean L1 dwords.
    pub fn mark_all_l2_dirty(&mut self) {
        let blocks = self.l2.len() / L2_BLOCK_ENTRIES;
        let words = blocks.div_ceil(64);
        self.dirty_l2_blocks.resize(words, 0);
        for (wi, w) in self.dirty_l2_blocks.iter_mut().enumerate() {
            let rem = blocks.saturating_sub(wi * 64);
            *w = if rem >= 64 {
                u64::MAX
            } else if rem == 0 {
                0
            } else {
                (1u64 << rem) - 1
            };
        }
        self.any_dirty = true;
    }

    /// Drains all dirty L1 contiguous `(start_dword, dword_count)` runs and dirty
    /// 1 KiB L2 block indices since the previous drain. Returns `true` if any dirty
    /// range was emitted.
    pub fn drain_dirty(&mut self, l1_runs: &mut Vec<(u32, u32)>, l2_blocks: &mut Vec<u32>) -> bool {
        l1_runs.clear();
        l2_blocks.clear();
        if !self.any_dirty && !self.full_l1_dirty {
            return false;
        }
        if self.full_l1_dirty {
            l1_runs.push((0, L1_ENTRIES as u32));
            self.dirty_l1.fill(0);
            self.full_l1_dirty = false;
        } else {
            let mut run_start: Option<u32> = None;
            let mut run_end = 0u32;
            for (wi, word_ref) in self.dirty_l1.iter_mut().enumerate() {
                let mut bits = *word_ref;
                if bits == 0 {
                    continue;
                }
                *word_ref = 0;
                let base = (wi as u32) * 64;
                while bits != 0 {
                    let b = bits.trailing_zeros();
                    bits &= bits - 1;
                    let idx = base + b;
                    match run_start {
                        Some(_) if idx == run_end => run_end = idx + 1,
                        Some(s) => {
                            l1_runs.push((s, run_end - s));
                            run_start = Some(idx);
                            run_end = idx + 1;
                        }
                        None => {
                            run_start = Some(idx);
                            run_end = idx + 1;
                        }
                    }
                }
            }
            if let Some(s) = run_start {
                l1_runs.push((s, run_end - s));
            }
        }
        for (wi, word_ref) in self.dirty_l2_blocks.iter_mut().enumerate() {
            let mut bits = *word_ref;
            if bits == 0 {
                continue;
            }
            *word_ref = 0;
            let base = (wi as u32) * 64;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                l2_blocks.push(base + b);
            }
        }
        self.any_dirty = false;
        !l1_runs.is_empty() || !l2_blocks.is_empty()
    }

    /// Maps a contiguous Xbox VA range `[xbox_va, xbox_va + size_bytes)` to
    /// `[pc_gpuva, pc_gpuva + size_bytes)`.
    ///
    /// `xbox_va` must be 64 KiB aligned and `[xbox_va, xbox_va + size_bytes)` must lie
    /// inside `0..PAGE_TABLE_VA_LIMIT` (64 GiB). Returns `false` if alignment or bounds fail.
    pub fn map_region(&mut self, xbox_va: u64, pc_gpuva: u64, size_bytes: u64, flags: u32) -> bool {
        if size_bytes == 0 || (xbox_va & (PAGE_SIZE - 1)) != 0 {
            return false;
        }
        let Some(end_va) = xbox_va.checked_add(size_bytes) else {
            return false;
        };
        if end_va > PAGE_TABLE_VA_LIMIT {
            return false;
        }
        if (pc_gpuva >> 48) != 0 || pc_gpuva.checked_add(size_bytes).is_none_or(|e| (e >> 48) != 0) {
            return false;
        }
        let num_pages = size_bytes.div_ceil(PAGE_SIZE);
        for p in 0..num_pages {
            let page_va = xbox_va + p * PAGE_SIZE;
            let l1_idx = (page_va >> L1_SHIFT) as usize;
            let l2_sub = ((page_va >> PAGE_SHIFT) as usize) & (L2_BLOCK_ENTRIES - 1);
            let block = if self.l1[l1_idx] == L1_UNMAPPED {
                let next_block = (self.l2.len() / L2_BLOCK_ENTRIES) as u32;
                self.l2
                    .resize(self.l2.len() + L2_BLOCK_ENTRIES, PageTableL2Entry::default());
                self.l1[l1_idx] = next_block;
                self.mark_l1_dirty(l1_idx);
                self.mark_l2_block_dirty(next_block);
                next_block
            } else {
                self.l1[l1_idx]
            };
            let remaining = size_bytes - p * PAGE_SIZE;
            let byte_limit = remaining.min(u64::from(u32::MAX)) as u32;
            let entry = PageTableL2Entry {
                pc_gpuva_base: pc_gpuva + p * PAGE_SIZE,
                byte_limit,
                flags: flags | PT_FLAG_VALID,
            };
            let dst = &mut self.l2[(block as usize) * L2_BLOCK_ENTRIES + l2_sub];
            if *dst != entry {
                *dst = entry;
                self.mark_l2_block_dirty(block);
            }
        }
        true
    }

    /// Unmaps `[xbox_va, xbox_va + size_bytes)` by clearing matching L2 entries.
    pub fn unmap_region(&mut self, xbox_va: u64, size_bytes: u64) {
        if size_bytes == 0 || (xbox_va & (PAGE_SIZE - 1)) != 0 {
            return;
        }
        let Some(end_va) = xbox_va.checked_add(size_bytes) else {
            return;
        };
        let end_va = end_va.min(PAGE_TABLE_VA_LIMIT);
        let mut page_va = xbox_va;
        while page_va < end_va {
            let l1_idx = (page_va >> L1_SHIFT) as usize;
            let block = self.l1[l1_idx];
            if block != L1_UNMAPPED {
                let l2_sub = ((page_va >> PAGE_SHIFT) as usize) & (L2_BLOCK_ENTRIES - 1);
                let dst = &mut self.l2[(block as usize) * L2_BLOCK_ENTRIES + l2_sub];
                let empty = PageTableL2Entry::default();
                if *dst != empty {
                    *dst = empty;
                    self.mark_l2_block_dirty(block);
                }
            }
            page_va += PAGE_SIZE;
        }
    }

    /// Pure-Rust O(1) lookup matching `CS_RelocateDescriptors::lookup_page_table` bit-for-bit.
    /// Returns `(pc_gpuva, avail_bytes, flags)` when mapped and valid.
    #[inline]
    pub fn lookup(&self, xbox_va: u64) -> Option<(u64, u32, u32)> {
        if xbox_va >= PAGE_TABLE_VA_LIMIT {
            return None;
        }
        let l1_idx = (xbox_va >> L1_SHIFT) as usize;
        let block = self.l1[l1_idx];
        if block == L1_UNMAPPED {
            return None;
        }
        let l2_idx = (block as usize) * L2_BLOCK_ENTRIES
            + (((xbox_va >> PAGE_SHIFT) as usize) & (L2_BLOCK_ENTRIES - 1));
        let entry = *self.l2.get(l2_idx)?;
        if (entry.flags & PT_FLAG_VALID) == 0 {
            return None;
        }
        let page_off = (xbox_va & (PAGE_SIZE - 1)) as u32;
        if page_off >= entry.byte_limit {
            return None;
        }
        let pc_gpuva = entry.pc_gpuva_base.wrapping_add(u64::from(page_off));
        if (pc_gpuva >> 48) != 0 {
            return None;
        }
        Some((pc_gpuva, entry.byte_limit - page_off, entry.flags))
    }

    /// Raw byte view of the 64 KiB L1 directory for GPU upload.
    pub fn l1_bytes(&self) -> &[u8] {
        // SAFETY: `self.l1` is a contiguous `[u32; L1_ENTRIES]` of plain integers.
        unsafe {
            std::slice::from_raw_parts(
                self.l1.as_ptr().cast::<u8>(),
                L1_ENTRIES * size_of::<u32>(),
            )
        }
    }

    /// Raw byte view of the L2 leaf table for GPU upload.
    pub fn l2_bytes(&self) -> &[u8] {
        // SAFETY: `PageTableL2Entry` is `#[repr(C)]` with no padding (`u64 + u32 + u32 = 16 B`).
        unsafe {
            std::slice::from_raw_parts(
                self.l2.as_ptr().cast::<u8>(),
                self.l2.len() * size_of::<PageTableL2Entry>(),
            )
        }
    }
}

/// Packed 32-byte Xbox Scarlett RDNA2 descriptor slot (`[u32; 8]`) read by `CS_RelocateDescriptors`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XboxDescSlot {
    /// Low 32 bits of Xbox GPU VA.
    pub va_lo: u32,
    /// Bits `[15:0]`: Xbox GPU VA high 16 bits; bits `[31:16]`: RDNA2 `WORD1[31:16]` stride/swizzle bits.
    pub va_hi_and_stride: u32,
    /// Byte size (`CBV`, `PlacedBufferSRV`) or `num_records` (`TypedBuffer`).
    pub size_or_records: u32,
    /// RDNA2 `SQ_BUF_RSRC_WORD3` for `TypedBuffer` (0 for `CBV` / `PlacedBufferSRV`).
    pub rdna2_word3: u32,
    /// Bits `[3:0]`: `SlotKind`; bit 8: `SLOT_FLAG_STRICT_OOB`.
    pub kind_and_flags: u32,
    /// Byte stride per element for `TypedBuffer` bounds & raw-twin calculation (0 for others).
    pub typed_byte_stride: u32,
    /// Optional scatter destination slot index, or `DST_SLOT_LINEAR` (`0xFFFF_FFFF`).
    pub dst_slot_override: u32,
    /// Reserved (must be 0).
    pub reserved: u32,
}

impl XboxDescSlot {
    #[inline]
    pub fn null() -> Self {
        Self {
            kind_and_flags: SlotKind::Null as u32,
            dst_slot_override: DST_SLOT_LINEAR,
            ..Default::default()
        }
    }

    #[inline]
    pub fn cbv(xbox_va: u64, size_bytes: u32) -> Self {
        Self {
            va_lo: xbox_va as u32,
            va_hi_and_stride: ((xbox_va >> 32) as u32) & 0xFFFF,
            size_or_records: size_bytes,
            rdna2_word3: 0,
            kind_and_flags: SlotKind::Cbv as u32,
            typed_byte_stride: 0,
            dst_slot_override: DST_SLOT_LINEAR,
            reserved: 0,
        }
    }

    #[inline]
    pub fn placed_buffer_srv(xbox_va: u64, size_bytes: u32, strict_oob: bool) -> Self {
        Self {
            va_lo: xbox_va as u32,
            va_hi_and_stride: ((xbox_va >> 32) as u32) & 0xFFFF,
            size_or_records: size_bytes,
            rdna2_word3: 0,
            kind_and_flags: (SlotKind::PlacedBufferSrv as u32)
                | if strict_oob { SLOT_FLAG_STRICT_OOB } else { 0 },
            typed_byte_stride: 0,
            dst_slot_override: DST_SLOT_LINEAR,
            reserved: 0,
        }
    }

    #[inline]
    pub fn typed_buffer(
        xbox_va: u64,
        word1_hi_stride: u32,
        num_records: u32,
        rdna2_word3: u32,
        byte_stride: u32,
    ) -> Self {
        Self {
            va_lo: xbox_va as u32,
            va_hi_and_stride: (((xbox_va >> 32) as u32) & 0xFFFF) | (word1_hi_stride & 0xFFFF_0000),
            size_or_records: num_records,
            rdna2_word3,
            kind_and_flags: SlotKind::TypedBuffer as u32,
            typed_byte_stride: byte_stride,
            dst_slot_override: DST_SLOT_LINEAR,
            reserved: 0,
        }
    }

    #[inline]
    pub fn texture_passthrough() -> Self {
        Self {
            kind_and_flags: SlotKind::TexturePassthrough as u32,
            dst_slot_override: DST_SLOT_LINEAR,
            ..Default::default()
        }
    }

    #[inline]
    pub fn sampler_or_unsupported() -> Self {
        Self {
            kind_and_flags: SlotKind::SamplerOrUnsupported as u32,
            dst_slot_override: DST_SLOT_LINEAR,
            ..Default::default()
        }
    }

    #[inline]
    pub fn with_dst_slot(mut self, dst_slot: u32) -> Self {
        self.dst_slot_override = dst_slot;
        self
    }

    #[inline]
    pub fn xbox_va(&self) -> u64 {
        u64::from(self.va_lo) | (u64::from(self.va_hi_and_stride & 0xFFFF) << 32)
    }
}

/// Measured AMD RDNA2 (`amdxc64`) buffer descriptor templates matching `descriptor/host.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmdDriverProfile {
    pub raw_srv_flags: u32,
    pub raw_4b_ok: bool,
    pub cbv_flags: Option<(u64, u32)>,
    pub null_cbv_rec: [u8; 32],
    pub null_raw_rec: [u8; 32],
    pub null_view_rec: [u8; 32],
}

/// Constant buffer uploaded to `b0` of `CS_RelocateDescriptors` (128 bytes, padded to 256B on GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RelocParams {
    pub count: u32,
    pub dst_base_slot: u32,
    pub twin_base_slot: u32,
    pub reloc_flags: u32,
    pub raw_srv_flags: u32,
    pub cbv_stride_hi_w1: u32,
    pub cbv_word3_flags: u32,
    pub l2_entry_count: u32,
    pub null_cbv_words: [u32; 8],
    pub null_raw_words: [u32; 8],
    pub null_view_words: [u32; 8],
}

#[inline]
fn bytes32_to_words(b: [u8; 32]) -> [u32; 8] {
    let mut w = [0u32; 8];
    for i in 0..8 {
        w[i] = u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
    }
    w
}

impl RelocParams {
    pub fn build(
        profile: &AmdDriverProfile,
        count: u32,
        dst_base_slot: u32,
        twin_base_slot: u32,
        l2_entry_count: u32,
        native_cbv_256: bool,
        emit_twins: bool,
        twin_in_main: bool,
    ) -> Self {
        let mut reloc_flags = 0u32;
        if native_cbv_256 {
            reloc_flags |= RELOC_FLAG_NATIVE_CBV_256;
        }
        if emit_twins {
            reloc_flags |= RELOC_FLAG_EMIT_TWINS;
        }
        if profile.raw_4b_ok {
            reloc_flags |= RELOC_FLAG_RAW_4B_OK;
        }
        let (cbv_stride_hi_w1, cbv_word3_flags) = match profile.cbv_flags {
            Some((stride_hi, w3)) => {
                reloc_flags |= RELOC_FLAG_CBV_FLAGS_VALID;
                ((stride_hi >> 32) as u32, w3)
            }
            None => (0, 0),
        };
        if twin_in_main {
            reloc_flags |= RELOC_FLAG_TWIN_IN_MAIN;
        }
        Self {
            count,
            dst_base_slot,
            twin_base_slot,
            reloc_flags,
            raw_srv_flags: profile.raw_srv_flags,
            cbv_stride_hi_w1,
            cbv_word3_flags,
            l2_entry_count,
            null_cbv_words: bytes32_to_words(profile.null_cbv_rec),
            null_raw_words: bytes32_to_words(profile.null_raw_rec),
            null_view_words: bytes32_to_words(profile.null_view_rec),
        }
    }
}

/// Exact replica of `descriptor/host.rs::constant_bytes`.
#[inline]
pub fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Exact replica of `descriptor/host.rs::make_amd_buffer_rec`.
#[inline]
pub fn make_amd_buffer_rec(qword0: u64, word2: u32, word3: u32) -> [u8; 32] {
    let mut rec = [0u8; 32];
    rec[0..8].copy_from_slice(&qword0.to_le_bytes());
    rec[8..12].copy_from_slice(&word2.to_le_bytes());
    rec[12..16].copy_from_slice(&word3.to_le_bytes());
    rec
}

/// Pure-Rust reference implementation of `CS_RelocateDescriptors`, matching
/// `descriptor/host.rs::make_amd_buffer_rec` and the HLSL kernel bit-for-bit.
pub fn relocate_descriptors_cpu_ref(
    slots: &[XboxDescSlot],
    pt: &GpuPageTable,
    params: &RelocParams,
    dst_main: &mut [[u8; 32]],
    dst_twin: &mut [[u8; 32]],
    fallback_mask: &mut [u32],
) {
    let native_cbv_256 = (params.reloc_flags & RELOC_FLAG_NATIVE_CBV_256) != 0;
    let emit_twins = (params.reloc_flags & RELOC_FLAG_EMIT_TWINS) != 0;
    let raw_4b_ok = (params.reloc_flags & RELOC_FLAG_RAW_4B_OK) != 0;
    let cbv_flags_valid = (params.reloc_flags & RELOC_FLAG_CBV_FLAGS_VALID) != 0;
    let twin_in_main = (params.reloc_flags & RELOC_FLAG_TWIN_IN_MAIN) != 0;
    let align_mask: u64 = if raw_4b_ok { 3 } else { 15 };

    let words_to_bytes = |w: [u32; 8]| -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&w[i].to_le_bytes());
        }
        out
    };
    let null_cbv = words_to_bytes(params.null_cbv_words);
    let null_raw = words_to_bytes(params.null_raw_words);
    let null_view = words_to_bytes(params.null_view_words);
    let cbv_stride_hi = u64::from(params.cbv_stride_hi_w1) << 32;

    let write_twin = |dst_main: &mut [[u8; 32]], dst_twin: &mut [[u8; 32]], dst_slot: usize, rec: [u8; 32]| {
        let idx = params.twin_base_slot as usize + dst_slot;
        if twin_in_main {
            dst_main[idx] = rec;
        } else {
            dst_twin[idx] = rec;
        }
    };

    let set_fallback = |fallback_mask: &mut [u32], idx: usize| {
        fallback_mask[idx >> 5] |= 1u32 << (idx & 31);
    };

    for (idx, slot) in slots.iter().enumerate() {
        let dst_slot = if slot.dst_slot_override == DST_SLOT_LINEAR {
            (params.dst_base_slot as usize) + idx
        } else {
            slot.dst_slot_override as usize
        };
        let kind = SlotKind::from_u32(slot.kind_and_flags);
        let xbox_va = slot.xbox_va();

        match kind {
            SlotKind::TexturePassthrough | SlotKind::SamplerOrUnsupported => {
                set_fallback(fallback_mask, idx);
            }
            SlotKind::Null => {
                dst_main[dst_slot] = null_view;
                if emit_twins {
                    write_twin(dst_main, dst_twin, dst_slot, null_raw);
                }
            }
            SlotKind::Cbv => {
                let want_cbv = constant_bytes(slot.size_or_records);
                if xbox_va == 0 || want_cbv == 0 {
                    dst_main[dst_slot] = null_cbv;
                    if emit_twins && !native_cbv_256 {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    continue;
                }
                let Some((pc_gpu, avail_bytes, _)) = pt.lookup(xbox_va) else {
                    dst_main[dst_slot] = null_cbv;
                    if emit_twins && !native_cbv_256 {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    continue;
                };
                let cbv_size = if (pc_gpu & 255) == 0 {
                    want_cbv.min(avail_bytes & !255)
                } else {
                    0
                };
                if native_cbv_256 {
                    if cbv_size >= want_cbv && cbv_size > 0 && cbv_flags_valid {
                        dst_main[dst_slot] = make_amd_buffer_rec(
                            pc_gpu | cbv_stride_hi,
                            cbv_size >> 4,
                            params.cbv_word3_flags,
                        );
                    } else {
                        dst_main[dst_slot] = null_cbv;
                        set_fallback(fallback_mask, idx);
                    }
                } else {
                    let raw_bytes = want_cbv.min(avail_bytes) & !3;
                    if (pc_gpu & align_mask) != 0 || raw_bytes == 0 {
                        dst_main[dst_slot] = null_cbv;
                        if emit_twins {
                            write_twin(dst_main, dst_twin, dst_slot, null_raw);
                        }
                        if (pc_gpu & align_mask) != 0 {
                            set_fallback(fallback_mask, idx);
                        }
                        continue;
                    }
                    if cbv_size > 0 && cbv_flags_valid {
                        dst_main[dst_slot] = make_amd_buffer_rec(
                            pc_gpu | cbv_stride_hi,
                            cbv_size >> 4,
                            params.cbv_word3_flags,
                        );
                    } else {
                        dst_main[dst_slot] = null_cbv;
                    }
                    if emit_twins {
                        write_twin(
                            dst_main,
                            dst_twin,
                            dst_slot,
                            make_amd_buffer_rec(pc_gpu, raw_bytes, params.raw_srv_flags),
                        );
                    }
                }
            }
            SlotKind::PlacedBufferSrv => {
                if xbox_va == 0 || slot.size_or_records < 4 {
                    dst_main[dst_slot] = null_raw;
                    if emit_twins {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    continue;
                }
                let Some((pc_gpu, avail_bytes, _)) = pt.lookup(xbox_va) else {
                    dst_main[dst_slot] = null_raw;
                    if emit_twins {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    continue;
                };
                let strict_oob = (slot.kind_and_flags & SLOT_FLAG_STRICT_OOB) != 0;
                if strict_oob && slot.size_or_records > avail_bytes {
                    dst_main[dst_slot] = null_raw;
                    if emit_twins {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    continue;
                }
                let bytes = slot.size_or_records.min(avail_bytes) & !3;
                if (pc_gpu & align_mask) != 0 || bytes == 0 {
                    dst_main[dst_slot] = null_raw;
                    if emit_twins {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    if (pc_gpu & align_mask) != 0 {
                        set_fallback(fallback_mask, idx);
                    }
                    continue;
                }
                let rec = make_amd_buffer_rec(pc_gpu, bytes, params.raw_srv_flags);
                dst_main[dst_slot] = rec;
                if emit_twins {
                    write_twin(dst_main, dst_twin, dst_slot, rec);
                }
            }
            SlotKind::TypedBuffer => {
                if xbox_va == 0 || slot.size_or_records == 0 {
                    dst_main[dst_slot] = null_raw;
                    if emit_twins {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    continue;
                }
                let Some((pc_gpu, avail_bytes, _)) = pt.lookup(xbox_va) else {
                    dst_main[dst_slot] = null_raw;
                    if emit_twins {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    continue;
                };
                let (recs, raw_bytes) = if slot.typed_byte_stride > 0 {
                    let max_recs = avail_bytes / slot.typed_byte_stride;
                    let recs = slot.size_or_records.min(max_recs);
                    (recs, recs.wrapping_mul(slot.typed_byte_stride) & !3)
                } else {
                    let recs = slot.size_or_records.min(avail_bytes);
                    (recs, recs & !3)
                };
                if recs == 0 {
                    dst_main[dst_slot] = null_raw;
                    if emit_twins {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                    continue;
                }
                let word1_hi = u64::from(slot.va_hi_and_stride & 0xFFFF_0000) << 32;
                dst_main[dst_slot] = make_amd_buffer_rec(pc_gpu | word1_hi, recs, slot.rdna2_word3);
                if emit_twins {
                    if (pc_gpu & align_mask) == 0 && raw_bytes > 0 {
                        write_twin(
                            dst_main,
                            dst_twin,
                            dst_slot,
                            make_amd_buffer_rec(pc_gpu, raw_bytes, params.raw_srv_flags),
                        );
                    } else {
                        write_twin(dst_main, dst_twin, dst_slot, null_raw);
                    }
                }
            }
        }
    }
}

/// Streams a single 32-byte hardware descriptor to `dst_ptr` (shader-visible GPU-BAR).
#[inline(always)]
unsafe fn write_bar_32(dst_ptr: usize, rec: [u8; 32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if (dst_ptr & 31) == 0 && std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            unsafe fn store_nt_32(dst: usize, rec: [u8; 32]) {
                use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_stream_si256};
                // SAFETY: `rec` is 32 valid bytes and `dst` is 32-byte aligned verified BAR memory.
                unsafe {
                    let v = _mm256_loadu_si256(rec.as_ptr().cast::<__m256i>());
                    _mm256_stream_si256(dst as *mut __m256i, v);
                }
            }
            // SAFETY: AVX2 checked and `dst_ptr` is 32B-aligned verified BAR memory.
            unsafe { store_nt_32(dst_ptr, rec) };
            return;
        }
    }
    // SAFETY: caller guarantees `dst_ptr` points to a valid 32-byte GPU-BAR descriptor slot.
    unsafe {
        std::ptr::copy_nonoverlapping(rec.as_ptr(), dst_ptr as *mut u8, 32);
    }
}

/// Translates `slots` on CPU using `pt` + `params` and writes exact 32-byte AMD RDNA2
/// hardware `s#` descriptors directly into host-visible shader-visible GPU-BAR (`rec_base`),
/// matching `CS_RelocateDescriptors` and [`relocate_descriptors_cpu_ref`] bit-for-bit.
///
/// Emits `_mm_sfence()` after writing so WC buffers are globally visible before GPU submission,
/// allowing tiny flights (`< VICTORY_GPU_DESC_RELOC_MIN_BATCH`) to skip `CS_RelocateDescriptors`
/// and `UAV(NULL)` entirely.
///
/// # Safety
/// `rec_base` must be the verified linear 32B/slot CPU-mapped BAR base of a live shader-visible
/// `ID3D12DescriptorHeap` with at least `heap_slot_limit` main slots (and, when `emit_twins` is
/// set in `params`, at least `params.twin_base_slot + heap_slot_limit` total slots).
pub unsafe fn relocate_slots_to_cpu_bar(
    slots: &[XboxDescSlot],
    pt: &GpuPageTable,
    params: &RelocParams,
    rec_base: usize,
    heap_slot_limit: u32,
) {
    if slots.is_empty() || rec_base == 0 || heap_slot_limit == 0 {
        return;
    }
    let native_cbv_256 = (params.reloc_flags & RELOC_FLAG_NATIVE_CBV_256) != 0;
    let emit_twins = (params.reloc_flags & RELOC_FLAG_EMIT_TWINS) != 0;
    let raw_4b_ok = (params.reloc_flags & RELOC_FLAG_RAW_4B_OK) != 0;
    let cbv_flags_valid = (params.reloc_flags & RELOC_FLAG_CBV_FLAGS_VALID) != 0;
    let align_mask: u64 = if raw_4b_ok { 3 } else { 15 };

    let words_to_bytes = |w: [u32; 8]| -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&w[i].to_le_bytes());
        }
        out
    };
    let null_cbv = words_to_bytes(params.null_cbv_words);
    let null_raw = words_to_bytes(params.null_raw_words);
    let null_view = words_to_bytes(params.null_view_words);
    let cbv_stride_hi = u64::from(params.cbv_stride_hi_w1) << 32;
    let twin_base = params.twin_base_slot as usize;
    let limit = heap_slot_limit as usize;

    let write_main = |dst_slot: usize, rec: [u8; 32]| {
        // SAFETY: `dst_slot < heap_slot_limit` verified before calling.
        unsafe { write_bar_32(rec_base + dst_slot * 32, rec) };
    };
    let write_twin = |dst_slot: usize, rec: [u8; 32]| {
        if emit_twins {
            // SAFETY: `dst_slot < heap_slot_limit` and caller guarantees twin bank bounds.
            unsafe { write_bar_32(rec_base + (twin_base + dst_slot) * 32, rec) };
        }
    };

    for (idx, slot) in slots.iter().enumerate() {
        let dst_slot = if slot.dst_slot_override == DST_SLOT_LINEAR {
            (params.dst_base_slot as usize) + idx
        } else {
            slot.dst_slot_override as usize
        };
        if dst_slot >= limit {
            continue;
        }
        let kind = SlotKind::from_u32(slot.kind_and_flags);
        let xbox_va = slot.xbox_va();

        match kind {
            SlotKind::TexturePassthrough | SlotKind::SamplerOrUnsupported => {}
            SlotKind::Null => {
                write_main(dst_slot, null_view);
                write_twin(dst_slot, null_raw);
            }
            SlotKind::Cbv => {
                let want_cbv = constant_bytes(slot.size_or_records);
                if xbox_va == 0 || want_cbv == 0 {
                    write_main(dst_slot, null_cbv);
                    if !native_cbv_256 {
                        write_twin(dst_slot, null_raw);
                    }
                    continue;
                }
                let Some((pc_gpu, avail_bytes, _)) = pt.lookup(xbox_va) else {
                    write_main(dst_slot, null_cbv);
                    if !native_cbv_256 {
                        write_twin(dst_slot, null_raw);
                    }
                    continue;
                };
                let cbv_size = if (pc_gpu & 255) == 0 {
                    want_cbv.min(avail_bytes & !255)
                } else {
                    0
                };
                if native_cbv_256 {
                    if cbv_size >= want_cbv && cbv_size > 0 && cbv_flags_valid {
                        write_main(
                            dst_slot,
                            make_amd_buffer_rec(
                                pc_gpu | cbv_stride_hi,
                                cbv_size >> 4,
                                params.cbv_word3_flags,
                            ),
                        );
                    } else {
                        write_main(dst_slot, null_cbv);
                    }
                } else {
                    let raw_bytes = want_cbv.min(avail_bytes) & !3;
                    if (pc_gpu & align_mask) != 0 || raw_bytes == 0 {
                        write_main(dst_slot, null_cbv);
                        write_twin(dst_slot, null_raw);
                        continue;
                    }
                    if cbv_size > 0 && cbv_flags_valid {
                        write_main(
                            dst_slot,
                            make_amd_buffer_rec(
                                pc_gpu | cbv_stride_hi,
                                cbv_size >> 4,
                                params.cbv_word3_flags,
                            ),
                        );
                    } else {
                        write_main(dst_slot, null_cbv);
                    }
                    write_twin(dst_slot, make_amd_buffer_rec(pc_gpu, raw_bytes, params.raw_srv_flags));
                }
            }
            SlotKind::PlacedBufferSrv => {
                if xbox_va == 0 || slot.size_or_records < 4 {
                    write_main(dst_slot, null_raw);
                    write_twin(dst_slot, null_raw);
                    continue;
                }
                let Some((pc_gpu, avail_bytes, _)) = pt.lookup(xbox_va) else {
                    write_main(dst_slot, null_raw);
                    write_twin(dst_slot, null_raw);
                    continue;
                };
                let strict_oob = (slot.kind_and_flags & SLOT_FLAG_STRICT_OOB) != 0;
                if strict_oob && slot.size_or_records > avail_bytes {
                    write_main(dst_slot, null_raw);
                    write_twin(dst_slot, null_raw);
                    continue;
                }
                let bytes = slot.size_or_records.min(avail_bytes) & !3;
                if (pc_gpu & align_mask) != 0 || bytes == 0 {
                    write_main(dst_slot, null_raw);
                    write_twin(dst_slot, null_raw);
                    continue;
                }
                let rec = make_amd_buffer_rec(pc_gpu, bytes, params.raw_srv_flags);
                write_main(dst_slot, rec);
                write_twin(dst_slot, rec);
            }
            SlotKind::TypedBuffer => {
                if xbox_va == 0 || slot.size_or_records == 0 {
                    write_main(dst_slot, null_raw);
                    write_twin(dst_slot, null_raw);
                    continue;
                }
                let Some((pc_gpu, avail_bytes, _)) = pt.lookup(xbox_va) else {
                    write_main(dst_slot, null_raw);
                    write_twin(dst_slot, null_raw);
                    continue;
                };
                let (recs, raw_bytes) = if slot.typed_byte_stride > 0 {
                    let max_recs = avail_bytes / slot.typed_byte_stride;
                    let recs = slot.size_or_records.min(max_recs);
                    (recs, recs.wrapping_mul(slot.typed_byte_stride) & !3)
                } else {
                    let recs = slot.size_or_records.min(avail_bytes);
                    (recs, recs & !3)
                };
                if recs == 0 {
                    write_main(dst_slot, null_raw);
                    write_twin(dst_slot, null_raw);
                    continue;
                }
                let word1_hi = u64::from(slot.va_hi_and_stride & 0xFFFF_0000) << 32;
                write_main(dst_slot, make_amd_buffer_rec(pc_gpu | word1_hi, recs, slot.rdna2_word3));
                if (pc_gpu & align_mask) == 0 && raw_bytes > 0 {
                    write_twin(dst_slot, make_amd_buffer_rec(pc_gpu, raw_bytes, params.raw_srv_flags));
                } else {
                    write_twin(dst_slot, null_raw);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence` orders non-temporal WC BAR stores before GPU submission.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}
/// FXC-safe `cs_5_1` Compute Shader `CS_RelocateDescriptors` (`[numthreads(64, 1, 1)]`).
///
/// Strictly zero `groupshared`, zero `GroupMemoryBarrierWithGroupSync()`, and
/// pure 32-bit `uint` carry-safe 64-bit GPUVA arithmetic so `d3dcompiler_47.dll`
/// compiles deterministically for both AMD RDNA2 (RX 6800) and WARP.
pub const RELOC_CS_HLSL: &str = r#"
#define RS "CBV(b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0), UAV(u1), UAV(u2)"

#define RELOC_FLAG_NATIVE_CBV_256  1u
#define RELOC_FLAG_EMIT_TWINS      2u
#define RELOC_FLAG_RAW_4B_OK       4u
#define RELOC_FLAG_CBV_FLAGS_VALID 8u
#define RELOC_FLAG_TWIN_IN_MAIN    16u

#define SLOT_FLAG_STRICT_OOB       256u
#define PT_FLAG_VALID              1u

#define KIND_NULL                  0u
#define KIND_CBV                   1u
#define KIND_PLACED_BUF_SRV        2u
#define KIND_TYPED_BUF             3u
#define KIND_TEX_PASSTHROUGH       4u

cbuffer RelocParams : register(b0) {
    uint count;
    uint dst_base_slot;
    uint twin_base_slot;
    uint reloc_flags;

    uint raw_srv_flags;
    uint cbv_stride_hi_w1;
    uint cbv_word3_flags;
    uint l2_entry_count;

    uint4 null_cbv_lo;
    uint4 null_cbv_hi;
    uint4 null_raw_lo;
    uint4 null_raw_hi;
    uint4 null_view_lo;
    uint4 null_view_hi;
};

ByteAddressBuffer src_slots : register(t0);
ByteAddressBuffer pt_l1 : register(t1);
ByteAddressBuffer pt_l2 : register(t2);

RWByteAddressBuffer dst_main : register(u0);
RWByteAddressBuffer dst_twin : register(u1);
RWByteAddressBuffer fallback_mask : register(u2);

void write_main(uint slot, uint4 lo, uint4 hi) {
    uint off = slot * 32u;
    dst_main.Store4(off, lo);
    dst_main.Store4(off + 16u, hi);
}

void write_twin(uint slot, uint4 lo, uint4 hi) {
    uint off = (twin_base_slot + slot) * 32u;
    if ((reloc_flags & RELOC_FLAG_TWIN_IN_MAIN) != 0u) {
        dst_main.Store4(off, lo);
        dst_main.Store4(off + 16u, hi);
    } else {
        dst_twin.Store4(off, lo);
        dst_twin.Store4(off + 16u, hi);
    }
}

void mark_fallback(uint idx) {
    uint dummy;
    fallback_mask.InterlockedOr((idx >> 5u) * 4u, 1u << (idx & 31u), dummy);
}

uint constant_bytes(uint sz) {
    uint clamped = min(sz, 65536u);
    return (clamped + 255u) & ~255u;
}

bool lookup_pt(uint va_lo, uint va_hi, out uint pc_lo, out uint pc_hi, out uint avail_bytes) {
    pc_lo = 0u;
    pc_hi = 0u;
    avail_bytes = 0u;
    if (va_hi >= 16u) {
        return false;
    }
    uint l1_idx = ((va_hi & 0xFu) << 10u) | (va_lo >> 22u);
    uint l2_block = pt_l1.Load(l1_idx * 4u);
    if (l2_block == 0xFFFFFFFFu) {
        return false;
    }
    uint l2_idx = (l2_block << 6u) | ((va_lo >> 16u) & 0x3Fu);
    if (l2_idx >= l2_entry_count) {
        return false;
    }
    uint4 l2 = pt_l2.Load4(l2_idx * 16u);
    if ((l2.w & PT_FLAG_VALID) == 0u) {
        return false;
    }
    uint page_off = va_lo & 0xFFFFu;
    if (page_off >= l2.z) {
        return false;
    }
    pc_lo = l2.x + page_off;
    uint carry = (pc_lo < l2.x) ? 1u : 0u;
    pc_hi = l2.y + carry;
    if ((pc_hi & 0xFFFF0000u) != 0u) {
        return false;
    }
    avail_bytes = l2.z - page_off;
    return true;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void CS_RelocateDescriptors(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= count) {
        return;
    }

    uint src_off = idx * 32u;
    uint4 s_lo = src_slots.Load4(src_off);
    uint4 s_hi = src_slots.Load4(src_off + 16u);

    uint va_lo = s_lo.x;
    uint va_hi = s_lo.y & 0xFFFFu;
    uint word1_hi = s_lo.y & 0xFFFF0000u;
    uint size_or_records = s_lo.z;
    uint rdna2_w3 = s_lo.w;

    uint kind_and_flags = s_hi.x;
    uint kind = kind_and_flags & 0xFu;
    uint typed_stride = s_hi.y;
    uint dst_slot = (s_hi.z == 0xFFFFFFFFu) ? (dst_base_slot + idx) : s_hi.z;

    if (kind >= KIND_TEX_PASSTHROUGH) {
        mark_fallback(idx);
        return;
    }

    bool native_cbv_256 = (reloc_flags & RELOC_FLAG_NATIVE_CBV_256) != 0u;
    bool emit_twins = (reloc_flags & RELOC_FLAG_EMIT_TWINS) != 0u;
    bool raw_4b_ok = (reloc_flags & RELOC_FLAG_RAW_4B_OK) != 0u;
    bool cbv_flags_valid = (reloc_flags & RELOC_FLAG_CBV_FLAGS_VALID) != 0u;
    uint align_mask = raw_4b_ok ? 3u : 15u;
    uint4 zero4 = uint4(0u, 0u, 0u, 0u);

    if (kind == KIND_NULL) {
        write_main(dst_slot, null_view_lo, null_view_hi);
        if (emit_twins) {
            write_twin(dst_slot, null_raw_lo, null_raw_hi);
        }
        return;
    }

    if (kind == KIND_CBV) {
        uint want_cbv = constant_bytes(size_or_records);
        if ((va_lo == 0u && va_hi == 0u) || want_cbv == 0u) {
            write_main(dst_slot, null_cbv_lo, null_cbv_hi);
            if (emit_twins && !native_cbv_256) {
                write_twin(dst_slot, null_raw_lo, null_raw_hi);
            }
            return;
        }
        uint pc_lo, pc_hi, avail_bytes;
        if (!lookup_pt(va_lo, va_hi, pc_lo, pc_hi, avail_bytes)) {
            write_main(dst_slot, null_cbv_lo, null_cbv_hi);
            if (emit_twins && !native_cbv_256) {
                write_twin(dst_slot, null_raw_lo, null_raw_hi);
            }
            return;
        }
        uint cbv_size = ((pc_lo & 255u) == 0u) ? min(want_cbv, avail_bytes & ~255u) : 0u;
        if (native_cbv_256) {
            if (cbv_size >= want_cbv && cbv_size > 0u && cbv_flags_valid) {
                write_main(dst_slot, uint4(pc_lo, pc_hi | cbv_stride_hi_w1, cbv_size >> 4u, cbv_word3_flags), zero4);
            } else {
                write_main(dst_slot, null_cbv_lo, null_cbv_hi);
                mark_fallback(idx);
            }
            return;
        }
        uint raw_bytes = min(want_cbv, avail_bytes) & ~3u;
        if ((pc_lo & align_mask) != 0u || raw_bytes == 0u) {
            write_main(dst_slot, null_cbv_lo, null_cbv_hi);
            if (emit_twins) {
                write_twin(dst_slot, null_raw_lo, null_raw_hi);
            }
            if ((pc_lo & align_mask) != 0u) {
                mark_fallback(idx);
            }
            return;
        }
        if (cbv_size > 0u && cbv_flags_valid) {
            write_main(dst_slot, uint4(pc_lo, pc_hi | cbv_stride_hi_w1, cbv_size >> 4u, cbv_word3_flags), zero4);
        } else {
            write_main(dst_slot, null_cbv_lo, null_cbv_hi);
        }
        if (emit_twins) {
            write_twin(dst_slot, uint4(pc_lo, pc_hi, raw_bytes, raw_srv_flags), zero4);
        }
        return;
    }

    if (kind == KIND_PLACED_BUF_SRV) {
        if ((va_lo == 0u && va_hi == 0u) || size_or_records < 4u) {
            write_main(dst_slot, null_raw_lo, null_raw_hi);
            if (emit_twins) {
                write_twin(dst_slot, null_raw_lo, null_raw_hi);
            }
            return;
        }
        uint pc_lo, pc_hi, avail_bytes;
        if (!lookup_pt(va_lo, va_hi, pc_lo, pc_hi, avail_bytes)) {
            write_main(dst_slot, null_raw_lo, null_raw_hi);
            if (emit_twins) {
                write_twin(dst_slot, null_raw_lo, null_raw_hi);
            }
            return;
        }
        if ((kind_and_flags & SLOT_FLAG_STRICT_OOB) != 0u && size_or_records > avail_bytes) {
            write_main(dst_slot, null_raw_lo, null_raw_hi);
            if (emit_twins) {
                write_twin(dst_slot, null_raw_lo, null_raw_hi);
            }
            return;
        }
        uint bytes = min(size_or_records, avail_bytes) & ~3u;
        if ((pc_lo & align_mask) != 0u || bytes == 0u) {
            write_main(dst_slot, null_raw_lo, null_raw_hi);
            if (emit_twins) {
                write_twin(dst_slot, null_raw_lo, null_raw_hi);
            }
            if ((pc_lo & align_mask) != 0u) {
                mark_fallback(idx);
            }
            return;
        }
        uint4 rec_lo = uint4(pc_lo, pc_hi, bytes, raw_srv_flags);
        write_main(dst_slot, rec_lo, zero4);
        if (emit_twins) {
            write_twin(dst_slot, rec_lo, zero4);
        }
        return;
    }

    // KIND_TYPED_BUF
    if ((va_lo == 0u && va_hi == 0u) || size_or_records == 0u) {
        write_main(dst_slot, null_raw_lo, null_raw_hi);
        if (emit_twins) {
            write_twin(dst_slot, null_raw_lo, null_raw_hi);
        }
        return;
    }
    uint pc_lo, pc_hi, avail_bytes;
    if (!lookup_pt(va_lo, va_hi, pc_lo, pc_hi, avail_bytes)) {
        write_main(dst_slot, null_raw_lo, null_raw_hi);
        if (emit_twins) {
            write_twin(dst_slot, null_raw_lo, null_raw_hi);
        }
        return;
    }
    uint recs = 0u;
    uint raw_bytes = 0u;
    if (typed_stride > 0u) {
        uint max_recs = avail_bytes / typed_stride;
        recs = min(size_or_records, max_recs);
        raw_bytes = (recs * typed_stride) & ~3u;
    } else {
        recs = min(size_or_records, avail_bytes);
        raw_bytes = recs & ~3u;
    }
    if (recs == 0u) {
        write_main(dst_slot, null_raw_lo, null_raw_hi);
        if (emit_twins) {
            write_twin(dst_slot, null_raw_lo, null_raw_hi);
        }
        return;
    }
    write_main(dst_slot, uint4(pc_lo, pc_hi | word1_hi, recs, rdna2_w3), zero4);
    if (emit_twins) {
        if ((pc_lo & align_mask) == 0u && raw_bytes > 0u) {
            write_twin(dst_slot, uint4(pc_lo, pc_hi, raw_bytes, raw_srv_flags), zero4);
        } else {
            write_twin(dst_slot, null_raw_lo, null_raw_hi);
        }
    }
}
"#;

#[cfg(windows)]
pub mod d3d12 {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    use windows::core::s;

    /// Compiled `CS_RelocateDescriptors` root signature + compute PSO.
    pub struct RelocatorPipeline {
        pub root: ID3D12RootSignature,
        pub pso: ID3D12PipelineState,
    }

    impl RelocatorPipeline {
        pub fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
            let bytes = crate::host::compile(RELOC_CS_HLSL, s!("CS_RelocateDescriptors"), s!("cs_5_1"))?;
            // SAFETY: `bytes` is valid FXC `cs_5_1` DXBC with embedded `[RootSignature(RS)]`.
            unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &bytes)?;
                let pso: ID3D12PipelineState =
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytes.as_ptr().cast(),
                            BytecodeLength: bytes.len(),
                        },
                        ..Default::default()
                    })?;
                Ok(Self { root, pso })
            }
        }

        /// Records a single `CS_RelocateDescriptors` dispatch with direct root descriptors.
        ///
        /// # Safety
        /// All GPU virtual addresses must refer to live, appropriately transitioned D3D12 buffers
        /// covering the dispatch range (`count * 32` bytes for `src_slots_gpu`, etc.).
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn dispatch(
            &self,
            list: &ID3D12GraphicsCommandList,
            count: u32,
            cbv_gpu: u64,
            src_slots_gpu: u64,
            pt_l1_gpu: u64,
            pt_l2_gpu: u64,
            dst_main_gpu: u64,
            dst_twin_gpu: u64,
            fallback_mask_gpu: u64,
        ) {
            if count == 0 {
                return;
            }
            // SAFETY: caller guarantees valid root GPU virtual addresses and pipeline lifetime.
            unsafe {
                list.SetComputeRootSignature(&self.root);
                list.SetPipelineState(&self.pso);
                list.SetComputeRootConstantBufferView(0, cbv_gpu);
                list.SetComputeRootShaderResourceView(1, src_slots_gpu);
                list.SetComputeRootShaderResourceView(2, pt_l1_gpu);
                list.SetComputeRootShaderResourceView(3, pt_l2_gpu);
                list.SetComputeRootUnorderedAccessView(4, dst_main_gpu);
                list.SetComputeRootUnorderedAccessView(5, dst_twin_gpu);
                list.SetComputeRootUnorderedAccessView(6, fallback_mask_gpu);
                list.Dispatch(count.div_ceil(64), 1, 1);
            }
        }
    }

    fn read_32_checked(addr: usize) -> Option<[u8; 32]> {
        let mut buf = [0u8; 32];
        crate::host::read_into(addr as *const u8, &mut buf).then_some(buf)
    }

    /// Discovers linear `(rec_base, sec_base)` CPU-mapped BAR pointers inside an AMD `amdxc64`
    /// CBV/SRV/UAV descriptor heap, matching `descriptor/host.rs::amd_linear_bases`.
    pub fn probe_amd_linear_bases(start: usize, step: usize, probe_slots: &[usize]) -> Option<(usize, usize)> {
        if step != 32 || probe_slots.is_empty() {
            return None;
        }
        let e0 = read_32_checked(start)?;
        let rec0 = u64::from_le_bytes(e0[0..8].try_into().ok()?) as usize;
        let sec0 = u64::from_le_bytes(e0[8..16].try_into().ok()?) as usize;
        if rec0 == 0 || sec0 == 0 || !rec0.is_multiple_of(16) || !sec0.is_multiple_of(16) {
            return None;
        }
        for &k in probe_slots {
            let ek = read_32_checked(start + k * 32)?;
            let reck = u64::from_le_bytes(ek[0..8].try_into().ok()?) as usize;
            let seck = u64::from_le_bytes(ek[8..16].try_into().ok()?) as usize;
            if reck != rec0.checked_add(k * 32)? || seck != sec0.checked_add(k * 32)? {
                return None;
            }
        }
        Some((rec0, sec0))
    }

    fn parse_amd_buffer_record(record: usize) -> Option<(u64, u32, u32)> {
        let held = read_32_checked(record)?;
        if held[16..] != [0u8; 16] {
            return None;
        }
        let d = |i: usize| u32::from_le_bytes([held[4 * i], held[4 * i + 1], held[4 * i + 2], held[4 * i + 3]]);
        Some((u64::from(d(0)) | (u64::from(d(1)) << 32), d(2), d(3)))
    }

    /// Probes the live D3D12 device (`amdxc64` on RX 6800) to measure exact hardware
    /// `raw_srv_flags`, `cbv_flags`, `raw_4b_ok`, and null descriptor templates.
    pub fn probe_amd_driver_profile(device: &ID3D12Device) -> Option<AmdDriverProfile> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: valid D3D12 device method call.
        let step = unsafe { device.GetDescriptorHandleIncrementSize(kind) } as usize;
        if step != 32 {
            return None;
        }
        let make_heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| -> Option<ID3D12DescriptorHeap> {
            // SAFETY: valid descriptor heap creation.
            unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: 8,
                    Flags: flags,
                    NodeMask: 0,
                })
            }
            .ok()
        };
        let cpu_heap = make_heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?;
        let sv_heap = make_heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?;

        let mut buf: Option<ID3D12Resource> = None;
        // SAFETY: valid 64 KiB buffer creation for probing hardware descriptor encodings.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Alignment: 0,
                        Width: 65_536,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_NONE,
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buf,
                )
                .ok()?;
        }
        let buf = buf?;
        // SAFETY: live descriptor heaps and buffer.
        let cpu_start = unsafe { cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let sv_start = unsafe { sv_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let base_gpu = unsafe { buf.GetGPUVirtualAddress() };
        if (base_gpu >> 48) != 0 {
            return None;
        }
        let all8 = [0, 1, 2, 3, 4, 5, 6, 7];
        let (cpu_rec, cpu_sec) = probe_amd_linear_bases(cpu_start, 32, &all8)?;
        let (sv_rec, sv_sec) = probe_amd_linear_bases(sv_start, 32, &all8)?;
        let cpu_h = |k: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start + k * 32 };
        let sv_h = |k: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: sv_start + k * 32 };
        let zeros = [0u8; 32];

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
            // SAFETY: live probe buffer and valid CPU descriptor handle.
            unsafe { device.CreateShaderResourceView(&buf, Some(&desc), cpu_h(slot)) };
        };
        make_raw(0, 8, 100);
        make_raw(1, 64, 256);
        let (a0, s0, f0) = parse_amd_buffer_record(cpu_rec)?;
        let (a1, s1, f1) = parse_amd_buffer_record(cpu_rec + 32)?;
        if a0 != base_gpu + 32
            || s0 != 400
            || a1 != base_gpu + 256
            || s1 != 1024
            || f0 != f1
            || read_32_checked(cpu_sec) != Some(zeros)
            || read_32_checked(cpu_sec + 32) != Some(zeros)
        {
            return None;
        }
        let raw_srv_flags = f0;

        // Probe 256B-aligned CBV encoding.
        let cbv0 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: base_gpu + 256,
            SizeInBytes: 256,
        };
        let cbv1 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: base_gpu + 512,
            SizeInBytes: 1024,
        };
        // SAFETY: valid CBV descriptors into 64 KiB buffer.
        unsafe {
            device.CreateConstantBufferView(Some(&cbv0), cpu_h(2));
            device.CreateConstantBufferView(Some(&cbv1), cpu_h(3));
            device.CopyDescriptorsSimple(1, sv_h(2), cpu_h(2), kind);
        }
        let cbv_flags = match (
            parse_amd_buffer_record(cpu_rec + 2 * 32),
            parse_amd_buffer_record(cpu_rec + 3 * 32),
        ) {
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
                    && read_32_checked(cpu_sec + 2 * 32) == Some(zeros)
                    && read_32_checked(cpu_sec + 3 * 32) == Some(zeros)
                    && read_32_checked(sv_rec + 2 * 32) == read_32_checked(cpu_rec + 2 * 32)
                    && read_32_checked(sv_sec + 2 * 32) == Some(zeros)
                {
                    Some((hi0, cf0))
                } else {
                    None
                }
            }
            _ => None,
        };

        // Capture verified null templates from shader-visible heap.
        let null_cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
        let null_raw_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: 1,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let null_view_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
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
        // SAFETY: null resource views are valid with explicit D3D12 descriptors.
        unsafe {
            device.CreateConstantBufferView(Some(&null_cbv_desc), cpu_h(4));
            device.CopyDescriptorsSimple(1, sv_h(4), cpu_h(4), kind);
            device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&null_raw_desc), cpu_h(6));
            device.CopyDescriptorsSimple(1, sv_h(6), cpu_h(6), kind);
            device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&null_view_desc), cpu_h(7));
            device.CopyDescriptorsSimple(1, sv_h(7), cpu_h(7), kind);
        }
        let null_cbv_rec = read_32_checked(sv_rec + 4 * 32)?;
        let null_raw_rec = read_32_checked(sv_rec + 6 * 32)?;
        let null_view_rec = read_32_checked(sv_rec + 7 * 32)?;
        if read_32_checked(sv_sec + 4 * 32) != Some(zeros)
            || read_32_checked(sv_sec + 6 * 32) != Some(zeros)
            || read_32_checked(sv_sec + 7 * 32) != Some(zeros)
        {
            return None;
        }

        // Verify direct 4-byte-aligned raw descriptor encoding write into shader-visible BAR.
        let probe_rec = make_amd_buffer_rec(base_gpu + 4, 512, raw_srv_flags);
        // SAFETY: `sv_rec + 4 * 32` is a verified 32-byte shader-visible descriptor slot.
        unsafe {
            std::ptr::copy_nonoverlapping(probe_rec.as_ptr(), (sv_rec + 4 * 32) as *mut u8, 32);
        }
        let raw_4b_ok = parse_amd_buffer_record(sv_rec + 4 * 32) == Some((base_gpu + 4, 512, raw_srv_flags))
            && read_32_checked(sv_sec + 4 * 32) == Some(zeros);

        Some(AmdDriverProfile {
            raw_srv_flags,
            raw_4b_ok,
            cbv_flags,
            null_cbv_rec,
            null_raw_rec,
            null_view_rec,
        })
    }

    const L2_BLOCK_BYTES: u64 = (L2_BLOCK_ENTRIES * size_of::<PageTableL2Entry>()) as u64;
    const L1_BYTES: u64 = (L1_ENTRIES * size_of::<u32>()) as u64;
    const PT_UPLOAD_RING_BYTES: usize = 4 * 1024 * 1024;
    const FALLBACK_MASK_BYTES: u64 = ((RELOC_RING_CAPACITY_SLOTS as u64).div_ceil(32)) * 4;
    const RELOC_RING_WRAP_THRESHOLD: u32 = RELOC_RING_CAPACITY_SLOTS - RELOC_RING_SLOTS_PER_FRAME;

    pub(super) fn create_buffer(
        device: &ID3D12Device,
        heap_type: D3D12_HEAP_TYPE,
        size_bytes: u64,
        flags: D3D12_RESOURCE_FLAGS,
        initial_state: D3D12_RESOURCE_STATES,
    ) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: size_bytes.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: valid D3D12 committed buffer descriptor and heap properties.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                initial_state,
                None,
                &mut res,
            )?;
        }
        res.ok_or_else(windows::core::Error::empty)
    }

    struct MappedUploadBuffer {
        res: ID3D12Resource,
        gpu_va: u64,
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: D3D12 upload heap mappings are valid across threads; callers synchronize
    // slot ownership via atomics (`RelocBatchRing`) or `Mutex` (`GpuPageTableState`).
    unsafe impl Send for MappedUploadBuffer {}
    unsafe impl Sync for MappedUploadBuffer {}

    impl MappedUploadBuffer {
        fn new(device: &ID3D12Device, size_bytes: usize) -> windows::core::Result<Self> {
            let aligned = size_bytes.next_multiple_of(256).max(256);
            let res = create_buffer(
                device,
                D3D12_HEAP_TYPE_UPLOAD,
                aligned as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: upload buffer stays mapped for its entire lifetime and is unmapped in `Drop`.
            let gpu_va = unsafe {
                res.Map(0, None, Some(&mut ptr))?;
                res.GetGPUVirtualAddress()
            };
            Ok(Self {
                res,
                gpu_va,
                ptr: ptr.cast::<u8>(),
                len: aligned,
            })
        }
    }

    impl Drop for MappedUploadBuffer {
        fn drop(&mut self) {
            // SAFETY: `self.res` was persistently mapped in `MappedUploadBuffer::new`.
            unsafe {
                self.res.Unmap(0, None);
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct RingSlice {
        start: u32,
        end: u32,
        cbv_slot: u32,
    }

    struct RingTracker {
        /// Slices claimed by `record_prelude` for the current flight, awaiting `commit_flight(fence)`.
        uncommitted: Vec<RingSlice>,
        /// Slices committed to submitted GPU flights `(fence, slice)` in strict FIFO order.
        in_flight: VecDeque<(u64, RingSlice)>,
        /// Next 256B `RelocParams` CBV slot index in `0..RELOC_MAX_INFLIGHT_DISPATCHES`.
        next_cbv_slot: u32,
        /// Count of CBV slots currently held by `uncommitted` + `in_flight`.
        used_cbv_slots: usize,
    }

    /// RAII batch reservation inside [`RelocBatchRing`], holding `write_gate.read()` until
    /// dropped so the caller can write `count` contiguous `XboxDescSlot` entries directly
    /// with ONE lock acquisition and ONE atomic CAS per descriptor table.
    pub struct RelocBatchReservation<'a> {
        _guard: std::sync::RwLockReadGuard<'a, ()>,
        start_idx: u32,
        ptr: *mut XboxDescSlot,
        mirror_ptr: Option<*mut XboxDescSlot>,
        count: u32,
    }

    impl RelocBatchReservation<'_> {
        #[inline(always)]
        pub fn start_index(&self) -> u32 {
            self.start_idx
        }

        #[inline(always)]
        pub fn len(&self) -> u32 {
            self.count
        }

        #[inline(always)]
        pub fn is_empty(&self) -> bool {
            self.count == 0
        }

        #[inline(always)]
        pub fn as_mut_ptr(&mut self) -> *mut XboxDescSlot {
            self.ptr
        }

        /// Copies `slots` (length must equal `self.len()`) into the reserved GPU `UPLOAD`
        /// ring slice and, when within the small-batch threshold, into the L1-cached CPU mirror.
        #[inline]
        pub fn write_slice(&mut self, slots: &[XboxDescSlot]) {
            debug_assert_eq!(slots.len(), self.count as usize);
            let n = slots.len().min(self.count as usize);
            if n == 0 {
                return;
            }
            // SAFETY: `[start_idx, start_idx + count)` is uniquely reserved under `_guard`.
            unsafe {
                std::ptr::copy_nonoverlapping(slots.as_ptr(), self.ptr, n);
                if let Some(mp) = self.mirror_ptr {
                    std::ptr::copy_nonoverlapping(slots.as_ptr(), mp, n);
                }
            }
        }
    }

    /// Fence-gated per-flight `UPLOAD` ring (`262,144 × 32B = 8 MiB` contiguous slot ring +
    /// `512 × 256B = 128 KiB` CBV ring) allocating disjoint `[flight_start..flight_end)`
    /// sub-slices per submission flight so 26+ flights/frame × 3 frames in flight NEVER
    /// overwrite in-flight GPU input slots or `RelocParams` CBVs before their flight fence lands.
    ///
    /// Parallel recording threads acquire `write_gate.read()` (shared Windows SRWLOCK, ~5 ns)
    /// ONCE per descriptor table (`reserve_batch` / `enqueue_batch`) and reserve disjoint slots
    /// atomically via CAS; `take_pending_slice()` / `drain_small_batch_cpu()` acquires
    /// `write_gate.write()` once per flight (~50 ns) so every in-flight 32-byte slot write
    /// completes before the GPU command list or CPU BAR flush reads `[flight_start..flight_end)`.
    pub struct RelocBatchRing {
        slots_buf: MappedUploadBuffer,
        cbv_buf: MappedUploadBuffer,
        /// Cached system-RAM mirror of the first `small_mirror_len` slots of the current flight
        /// so `< min_batch` flights flush directly to CPU BAR in `< 1 µs` with ZERO slow
        /// write-combined `UPLOAD`-heap readbacks.
        _small_mirror: Box<[XboxDescSlot]>,
        small_mirror_ptr: *mut XboxDescSlot,
        small_mirror_len: usize,
        write_gate: RwLock<()>,
        ring_head: AtomicU32,
        ring_write: AtomicU32,
        ring_limit: AtomicU32,
        tracker: Mutex<RingTracker>,
    }

    // SAFETY: `MappedUploadBuffer` is `Send + Sync`, concurrent writers reserve disjoint
    // slot indices inside `[ring_head, ring_limit)` (and disjoint `[cur - head, end - head)`
    // in `small_mirror`) under `write_gate.read()`, and `take_pending_slice` /
    // `drain_small_batch_cpu` / `reclaim` serialize cursor/wrap transitions under `write_gate.write()`.
    unsafe impl Send for RelocBatchRing {}
    unsafe impl Sync for RelocBatchRing {}

    impl RelocBatchRing {
        /// Allocates the persistently mapped `8 MiB` contiguous `UPLOAD` slot ring,
        /// `512 × 256B = 128 KiB` `RelocParams` CBV upload ring, and small L1-cached CPU mirror.
        pub fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
            let slot_bytes = (RELOC_RING_CAPACITY_SLOTS as usize) * size_of::<XboxDescSlot>();
            let cbv_bytes = RELOC_MAX_INFLIGHT_DISPATCHES * 256;
            let mirror_cap = (min_batch() as usize)
                .max(256)
                .min(MAX_SMALL_CPU_MIRROR_SLOTS);
            let mut small_mirror = vec![XboxDescSlot::default(); mirror_cap].into_boxed_slice();
            let small_mirror_ptr = small_mirror.as_mut_ptr();
            Ok(Self {
                slots_buf: MappedUploadBuffer::new(device, slot_bytes)?,
                cbv_buf: MappedUploadBuffer::new(device, cbv_bytes)?,
                _small_mirror: small_mirror,
                small_mirror_ptr,
                small_mirror_len: mirror_cap,
                write_gate: RwLock::new(()),
                ring_head: AtomicU32::new(0),
                ring_write: AtomicU32::new(0),
                ring_limit: AtomicU32::new(RELOC_RING_CAPACITY_SLOTS),
                tracker: Mutex::new(RingTracker {
                    uncommitted: Vec::with_capacity(4),
                    in_flight: VecDeque::with_capacity(RELOC_RING_FRAMES),
                    next_cbv_slot: 0,
                    used_cbv_slots: 0,
                }),
            })
        }

        /// Reserves a contiguous slice of `count` slots in the active flight's `UPLOAD` ring
        /// with ONE `write_gate.read()` and ONE atomic CAS.
        #[inline]
        pub fn reserve_batch(&self, count: u32) -> Option<RelocBatchReservation<'_>> {
            let guard = self.write_gate.read().unwrap_or_else(|e| e.into_inner());
            if count == 0 {
                return Some(RelocBatchReservation {
                    _guard: guard,
                    start_idx: self.ring_write.load(Ordering::Relaxed),
                    ptr: self.slots_buf.ptr.cast::<XboxDescSlot>(),
                    mirror_ptr: None,
                    count: 0,
                });
            }
            let head = self.ring_head.load(Ordering::Relaxed);
            let limit = self.ring_limit.load(Ordering::Acquire);
            let mut cur = self.ring_write.load(Ordering::Relaxed);
            loop {
                let end = cur.checked_add(count)?;
                if end > limit {
                    return None;
                }
                match self.ring_write.compare_exchange_weak(
                    cur,
                    end,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let rel_start = cur.saturating_sub(head) as usize;
                        let rel_end = rel_start + (count as usize);
                        // SAFETY: `[cur, end)` is uniquely reserved inside `[0, RELOC_RING_CAPACITY_SLOTS)`
                        // and `[rel_start, rel_end)` is uniquely reserved inside `small_mirror` when in bounds.
                        let ptr = unsafe { self.slots_buf.ptr.cast::<XboxDescSlot>().add(cur as usize) };
                        let mirror_ptr = if rel_end <= self.small_mirror_len {
                            // SAFETY: `rel_start + count <= self.small_mirror_len`.
                            Some(unsafe { self.small_mirror_ptr.add(rel_start) })
                        } else {
                            None
                        };
                        return Some(RelocBatchReservation {
                            _guard: guard,
                            start_idx: cur,
                            ptr,
                            mirror_ptr,
                            count,
                        });
                    }
                    Err(actual) => cur = actual,
                }
            }
        }

        /// Reserves and writes one 32-byte `XboxDescSlot` into the current flight's sub-slice
        /// of the `8 MiB` `UPLOAD` ring. Returns `Some(ring_slot_idx)` on success, or `None`
        /// if the fence-gated ring has no free space ahead of the oldest in-flight flight.
        #[inline]
        pub fn enqueue(&self, slot: XboxDescSlot) -> Option<u32> {
            let _wg = self.write_gate.read().unwrap_or_else(|e| e.into_inner());
            let head = self.ring_head.load(Ordering::Relaxed);
            let limit = self.ring_limit.load(Ordering::Acquire);
            let mut cur = self.ring_write.load(Ordering::Relaxed);
            loop {
                if cur >= limit {
                    return None;
                }
                match self.ring_write.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let rel = cur.saturating_sub(head) as usize;
                        // SAFETY: `cur` is uniquely reserved in `[ring_head, limit) <= RELOC_RING_CAPACITY_SLOTS`
                        // and `_wg` ensures this write finishes before `take_pending_slice` submits it.
                        unsafe {
                            self.slots_buf
                                .ptr
                                .cast::<XboxDescSlot>()
                                .add(cur as usize)
                                .write(slot);
                            if rel < self.small_mirror_len {
                                self.small_mirror_ptr.add(rel).write(slot);
                            }
                        }
                        return Some(cur);
                    }
                    Err(actual) => cur = actual,
                }
            }
        }

        /// Atomically reserves and copies `slots` into the current flight's sub-slice of
        /// the `8 MiB` `UPLOAD` ring with ONE `write_gate.read()` and ONE CAS.
        /// Returns `Some(first_ring_slot_idx)` or `None` if full.
        pub fn enqueue_batch(&self, slots: &[XboxDescSlot]) -> Option<u32> {
            if slots.is_empty() {
                return Some(0);
            }
            let n = u32::try_from(slots.len()).ok()?;
            let mut res = self.reserve_batch(n)?;
            res.write_slice(slots);
            Some(res.start_index())
        }

        /// Alias for [`Self::enqueue_batch`] for slice-oriented callers.
        #[inline]
        pub fn enqueue_slice(&self, slots: &[XboxDescSlot]) -> Option<u32> {
            self.enqueue_batch(slots)
        }

        /// If the pending flight has `0 < count < max_slots_exclusive` slots (and fits inside
        /// the L1-cached CPU mirror), invokes `f` with the cached slice and rewinds `ring_write`
        /// back to `ring_head` so ZERO GPU ring slots, ZERO CBV slots, and ZERO WC readbacks occur.
        /// Returns the number of slots drained on CPU (`0` if empty or `>= max_slots_exclusive`).
        pub fn drain_small_batch_cpu<F>(&self, max_slots_exclusive: u32, mut f: F) -> u32
        where
            F: FnMut(&[XboxDescSlot]),
        {
            if max_slots_exclusive == 0 {
                return 0;
            }
            let cap = max_slots_exclusive.min(self.small_mirror_len as u32);
            let _wg = self.write_gate.write().unwrap_or_else(|e| e.into_inner());
            let start = self.ring_head.load(Ordering::Relaxed);
            let end = self.ring_write.load(Ordering::Relaxed);
            let count = end.saturating_sub(start);
            if count == 0 || count >= cap {
                return 0;
            }
            // SAFETY: `write_gate.write()` excludes all writers and `count < cap <= small_mirror_len`.
            let slice = unsafe { std::slice::from_raw_parts(self.small_mirror_ptr, count as usize) };
            f(slice);
            // Rewind cursor to `start`: this flight consumed 0 GPU ring slots and 0 CBV slots.
            self.ring_write.store(start, Ordering::Release);
            count
        }

        /// Number of slots currently queued for the next flight prelude dispatch.
        #[inline]
        pub fn pending_count(&self) -> u32 {
            let _wg = self.write_gate.read().unwrap_or_else(|e| e.into_inner());
            let head = self.ring_head.load(Ordering::Acquire);
            let write = self.ring_write.load(Ordering::Acquire);
            write.saturating_sub(head)
        }

        /// Current ring write cursor offset (for telemetry/tests).
        #[inline]
        pub fn cursor_pos(&self) -> u32 {
            self.ring_write.load(Ordering::Relaxed)
        }

        /// Number of in-flight + uncommitted dispatches currently held in the ring.
        #[inline]
        pub fn in_flight_dispatches(&self) -> usize {
            self.tracker.lock().unwrap_or_else(|e| e.into_inner()).used_cbv_slots
        }

        /// Claims the contiguous pending sub-slice `[start..end)` for one flight prelude
        /// dispatch, allocates a disjoint 256B `RelocParams` CBV slot, and advances/wraps
        /// the ring cursor while strictly respecting the oldest in-flight GPU flight.
        fn take_pending_slice(&self) -> Option<(u32, u64, u64, *mut RelocParams)> {
            let _wg = self.write_gate.write().unwrap_or_else(|e| e.into_inner());
            let start = self.ring_head.load(Ordering::Relaxed);
            let end = self.ring_write.load(Ordering::Relaxed);
            let count = end.saturating_sub(start);
            if count == 0 {
                return None;
            }
            let mut tr = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
            if tr.used_cbv_slots >= RELOC_MAX_INFLIGHT_DISPATCHES {
                return None;
            }
            let cbv_slot = tr.next_cbv_slot;
            tr.next_cbv_slot = (cbv_slot + 1) % (RELOC_MAX_INFLIGHT_DISPATCHES as u32);
            tr.used_cbv_slots += 1;
            tr.uncommitted.push(RingSlice { start, end, cbv_slot });

            let oldest_start = tr
                .in_flight
                .front()
                .map(|(_, s)| s.start)
                .or_else(|| tr.uncommitted.first().map(|s| s.start))
                .unwrap_or(start);

            let (new_head, new_limit) = if end >= RELOC_RING_WRAP_THRESHOLD && oldest_start > 0 {
                (0, oldest_start)
            } else if oldest_start >= end {
                // Wrapped: free space is strictly `[end .. oldest_start)`.
                (end, oldest_start)
            } else {
                // Unwrapped: free space is `[end .. RELOC_RING_CAPACITY_SLOTS)`.
                (end, RELOC_RING_CAPACITY_SLOTS)
            };

            self.ring_head.store(new_head, Ordering::Release);
            self.ring_write.store(new_head, Ordering::Release);
            self.ring_limit.store(new_limit, Ordering::Release);
            drop(tr);
            drop(_wg);

            let src_slots_gpu =
                self.slots_buf.gpu_va + u64::from(start) * (size_of::<XboxDescSlot>() as u64);
            let cbv_off = (cbv_slot as usize) * 256;
            let cbv_gpu = self.cbv_buf.gpu_va + cbv_off as u64;
            // SAFETY: `cbv_slot < RELOC_MAX_INFLIGHT_DISPATCHES` and `cbv_buf` holds `512 * 256B`.
            let cbv_ptr = unsafe { self.cbv_buf.ptr.add(cbv_off).cast::<RelocParams>() };
            Some((count, src_slots_gpu, cbv_gpu, cbv_ptr))
        }

        /// Tags all uncommitted flight slices with the GPU submission fence `fence`.
        fn commit_flight(&self, fence: u64) {
            let mut tr = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
            let tr = &mut *tr;
            if tr.uncommitted.is_empty() {
                return;
            }
            for slice in tr.uncommitted.drain(..) {
                tr.in_flight.push_back((fence, slice));
            }
        }

        /// Reclaims all in-flight slices whose GPU fence `<= completed_fence` and advances
        /// `ring_limit` (wrapping back to `0` when safe).
        fn reclaim(&self, completed_fence: u64) {
            // Fast path: avoid taking `write_gate.write()` when nothing is ready to reclaim.
            {
                let tr = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
                if tr.in_flight.front().is_none_or(|(f, _)| *f > completed_fence) {
                    return;
                }
            }
            let _wg = self.write_gate.write().unwrap_or_else(|e| e.into_inner());
            let mut tr = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
            let mut popped = 0usize;
            while let Some(&(f, _)) = tr.in_flight.front() {
                if f <= completed_fence {
                    tr.in_flight.pop_front();
                    popped += 1;
                } else {
                    break;
                }
            }
            if popped == 0 {
                return;
            }
            tr.used_cbv_slots = tr.used_cbv_slots.saturating_sub(popped);
            let oldest_start = tr
                .in_flight
                .front()
                .map(|(_, s)| s.start)
                .or_else(|| tr.uncommitted.first().map(|s| s.start));
            let head = self.ring_head.load(Ordering::Relaxed);
            let write = self.ring_write.load(Ordering::Relaxed);
            match oldest_start {
                None => {
                    if head == write {
                        self.ring_head.store(0, Ordering::Release);
                        self.ring_write.store(0, Ordering::Release);
                    }
                    self.ring_limit.store(RELOC_RING_CAPACITY_SLOTS, Ordering::Release);
                }
                Some(oldest) => {
                    if head == write && head >= RELOC_RING_WRAP_THRESHOLD && oldest > 0 {
                        self.ring_head.store(0, Ordering::Release);
                        self.ring_write.store(0, Ordering::Release);
                        self.ring_limit.store(oldest, Ordering::Release);
                    } else if oldest >= write {
                        self.ring_limit.store(oldest, Ordering::Release);
                    } else {
                        self.ring_limit.store(RELOC_RING_CAPACITY_SLOTS, Ordering::Release);
                    }
                }
            }
        }

        /// Commits and immediately reclaims all slices up to `fence` after a synchronous GPU wait.
        fn reclaim_sync(&self, fence: u64) {
            self.commit_flight(fence);
            self.reclaim(fence);
        }
    }

    struct GpuPageTableState {
        pt: GpuPageTable,
        pt_l1_vram: ID3D12Resource,
        pt_l1_gpu: u64,
        pt_l1_in_srv: bool,
        pt_l2_vram: ID3D12Resource,
        pt_l2_gpu: u64,
        pt_l2_capacity_blocks: u32,
        pt_l2_in_srv: bool,
        /// Fence-gated `4 MiB` contiguous `UPLOAD` ring for incremental dirty PT updates.
        pt_upload_ring: MappedUploadBuffer,
        pt_upload_head: usize,
        pt_upload_uncommitted: Vec<(usize, usize)>,
        pt_upload_in_flight: VecDeque<(u64, usize, usize)>,
        /// Fence-gated retired VRAM L2 buffers and one-shot overflow upload buffers.
        uncommitted_retired_vram: Vec<ID3D12Resource>,
        retired_vram: VecDeque<(u64, ID3D12Resource)>,
        uncommitted_retired_uploads: Vec<MappedUploadBuffer>,
        retired_uploads: VecDeque<(u64, MappedUploadBuffer)>,
        scratch_l1_runs: Vec<(u32, u32)>,
        scratch_l2_blocks: Vec<u32>,
        l1_dwords_uploaded: u64,
        l2_blocks_uploaded: u64,
    }

    impl GpuPageTableState {
        /// Reserves a contiguous `bytes`-byte upload slice inside the fence-gated `4 MiB`
        /// `pt_upload_ring` (falling back to a fence-retired standalone upload buffer if the
        /// ring has insufficient contiguous free space).
        fn alloc_pt_upload(
            &mut self,
            device: &ID3D12Device,
            bytes: usize,
        ) -> Option<(ID3D12Resource, *mut u8, usize)> {
            let need = bytes.next_multiple_of(16).max(16);
            let cap = self.pt_upload_ring.len;
            let oldest = self
                .pt_upload_in_flight
                .front()
                .map(|x| x.1)
                .or_else(|| self.pt_upload_uncommitted.first().map(|x| x.0));
            let ring_off = match oldest {
                None => {
                    self.pt_upload_head = 0;
                    (need <= cap).then_some(0)
                }
                Some(oldest_start) => {
                    let head = self.pt_upload_head;
                    if oldest_start < head {
                        if head + need <= cap {
                            Some(head)
                        } else if need <= oldest_start {
                            Some(0)
                        } else {
                            None
                        }
                    } else if head + need <= oldest_start {
                        Some(head)
                    } else {
                        None
                    }
                }
            };
            if let Some(off) = ring_off {
                self.pt_upload_uncommitted.push((off, off + need));
                self.pt_upload_head = off + need;
                // SAFETY: `[off, off + need)` is inside `pt_upload_ring`.
                let ptr = unsafe { self.pt_upload_ring.ptr.add(off) };
                return Some((self.pt_upload_ring.res.clone(), ptr, off));
            }
            let overflow = MappedUploadBuffer::new(device, need).ok()?;
            let res = overflow.res.clone();
            let ptr = overflow.ptr;
            self.uncommitted_retired_uploads.push(overflow);
            Some((res, ptr, 0))
        }

        fn commit_flight(&mut self, fence: u64) {
            for (s, e) in self.pt_upload_uncommitted.drain(..) {
                self.pt_upload_in_flight.push_back((fence, s, e));
            }
            for res in self.uncommitted_retired_vram.drain(..) {
                self.retired_vram.push_back((fence, res));
            }
            for up in self.uncommitted_retired_uploads.drain(..) {
                self.retired_uploads.push_back((fence, up));
            }
        }

        fn reclaim(&mut self, completed_fence: u64) {
            while let Some(&(f, _, _)) = self.pt_upload_in_flight.front() {
                if f <= completed_fence {
                    self.pt_upload_in_flight.pop_front();
                } else {
                    break;
                }
            }
            if self.pt_upload_in_flight.is_empty() && self.pt_upload_uncommitted.is_empty() {
                self.pt_upload_head = 0;
            }
            while let Some((f, _)) = self.retired_vram.front() {
                if *f <= completed_fence {
                    self.retired_vram.pop_front();
                } else {
                    break;
                }
            }
            while let Some((f, _)) = self.retired_uploads.front() {
                if *f <= completed_fence {
                    self.retired_uploads.pop_front();
                } else {
                    break;
                }
            }
        }
    }

    // SAFETY: all fields are only accessed under `GpuRelocEngine::pt_state`'s `Mutex`.
    unsafe impl Send for GpuPageTableState {}

    fn transition_barriers(
        list: &ID3D12GraphicsCommandList,
        items: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
    ) {
        let mut barriers = Vec::with_capacity(items.len());
        for &(res, before, after) in items {
            if before == after {
                continue;
            }
            barriers.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: borrowed COM pointer valid for the duration of `ResourceBarrier`.
                        pResource: unsafe { std::mem::transmute_copy(res) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            });
        }
        if !barriers.is_empty() {
            // SAFETY: valid D3D12 transition barriers on live resources.
            unsafe {
                list.ResourceBarrier(&barriers);
            }
        }
    }

    fn emit_global_uav_barrier(list: &ID3D12GraphicsCommandList) {
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        // SAFETY: global NULL UAV barrier flushes GL2 and invalidates RDNA2 K$.
        unsafe {
            list.ResourceBarrier(&[barrier]);
        }
    }

    /// Production thread-safe GPU descriptor relocation engine owning:
    /// - Incremental dirty-tracked 2-level 64 GiB [`GpuPageTable`] (`~4.06 MiB` VRAM for 16 GiB arenas),
    /// - Lock-free 3-frame [`RelocBatchRing`] (`65,536 × 32B = 2 MiB`/frame),
    /// - Compiled `CS_RelocateDescriptors` [`RelocatorPipeline`] targeting live shader-visible
    ///   `ID3D12DescriptorHeap` GPUVAs via direct Root UAV + single global UAV barrier.
    pub struct GpuRelocEngine {
        device: ID3D12Device,
        pipeline: RelocatorPipeline,
        profile: AmdDriverProfile,
        ring: RelocBatchRing,
        resident_table: GpuPtResidentTable,
        pt_state: Mutex<GpuPageTableState>,
        _fallback_mask_vram: ID3D12Resource,
        fallback_mask_gpu: u64,
        total_slots: AtomicU64,
        total_dispatches: AtomicU64,
        total_small_cpu_flushes: AtomicU64,
        total_small_cpu_slots: AtomicU64,
    }

    // SAFETY: D3D12 devices/pipelines/resources are free-threaded; `ring` uses lock-free
    // atomic slot reservation and `pt_state` is guarded by a `Mutex`.
    unsafe impl Send for GpuRelocEngine {}
    unsafe impl Sync for GpuRelocEngine {}

    impl GpuRelocEngine {
        /// Creates a production `GpuRelocEngine` on `device` using a verified [`AmdDriverProfile`].
        pub fn new(device: &ID3D12Device, profile: AmdDriverProfile) -> windows::core::Result<Self> {
            let pipeline = RelocatorPipeline::new(device)?;
            let ring = RelocBatchRing::new(device)?;
            let pt_l1_vram = create_buffer(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                L1_BYTES,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )?;
            let pt_l2_bytes = u64::from(DEFAULT_L2_BLOCK_CAPACITY) * L2_BLOCK_BYTES;
            let pt_l2_vram = create_buffer(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                pt_l2_bytes,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )?;
            let fallback_mask_vram = create_buffer(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                FALLBACK_MASK_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )?;
            // SAFETY: newly created committed buffers have valid GPU virtual addresses.
            let (pt_l1_gpu, pt_l2_gpu, fallback_mask_gpu) = unsafe {
                (
                    pt_l1_vram.GetGPUVirtualAddress(),
                    pt_l2_vram.GetGPUVirtualAddress(),
                    fallback_mask_vram.GetGPUVirtualAddress(),
                )
            };
            let pt_upload_ring = MappedUploadBuffer::new(device, PT_UPLOAD_RING_BYTES)?;
            let pt_state = GpuPageTableState {
                pt: GpuPageTable::new(),
                pt_l1_vram,
                pt_l1_gpu,
                pt_l1_in_srv: false,
                pt_l2_vram,
                pt_l2_gpu,
                pt_l2_capacity_blocks: DEFAULT_L2_BLOCK_CAPACITY,
                pt_l2_in_srv: false,
                pt_upload_ring,
                pt_upload_head: 0,
                pt_upload_uncommitted: Vec::with_capacity(4),
                pt_upload_in_flight: VecDeque::with_capacity(RELOC_RING_FRAMES),
                uncommitted_retired_vram: Vec::new(),
                retired_vram: VecDeque::new(),
                uncommitted_retired_uploads: Vec::new(),
                retired_uploads: VecDeque::new(),
                scratch_l1_runs: Vec::with_capacity(16),
                scratch_l2_blocks: Vec::with_capacity(64),
                l1_dwords_uploaded: 0,
                l2_blocks_uploaded: 0,
            };
            Ok(Self {
                device: device.clone(),
                pipeline,
                profile,
                ring,
                resident_table: GpuPtResidentTable::new(),
                pt_state: Mutex::new(pt_state),
                _fallback_mask_vram: fallback_mask_vram,
                fallback_mask_gpu,
                total_slots: AtomicU64::new(0),
                total_dispatches: AtomicU64::new(0),
                total_small_cpu_flushes: AtomicU64::new(0),
                total_small_cpu_slots: AtomicU64::new(0),
            })
        }

        /// Wait-free shared cache of clean, already-mapped GPU page-table ranges.
        #[inline(always)]
        pub fn resident_table(&self) -> &GpuPtResidentTable {
            &self.resident_table
        }

        /// Registers `[xbox_va, xbox_va + size_bytes) -> [pc_gpuva, pc_gpuva + size_bytes)`
        /// in the incremental dirty-tracked 2-level GPU page table.
        pub fn map_region(&self, xbox_va: u64, pc_gpuva: u64, size_bytes: u64, flags: u32) -> bool {
            self.pt_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pt
                .map_region(xbox_va, pc_gpuva, size_bytes, flags)
        }

        /// Unmaps `[xbox_va, xbox_va + size_bytes)` in the incremental dirty-tracked GPU page table.
        pub fn unmap_region(&self, xbox_va: u64, size_bytes: u64) {
            self.pt_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pt
                .unmap_region(xbox_va, size_bytes);
            self.resident_table.invalidate();
        }

        /// Lock-free enqueue of one 32-byte `XboxDescSlot` into the active frame's `RelocBatchRing`.
        #[inline]
        pub fn enqueue(&self, slot: XboxDescSlot) -> Option<u32> {
            self.ring.enqueue(slot)
        }

        /// Lock-free batch reservation of `count` slots in the active flight's `RelocBatchRing`
        /// (1 `RwLock::read()` + 1 CAS per descriptor table).
        #[inline]
        pub fn reserve_batch(&self, count: u32) -> Option<RelocBatchReservation<'_>> {
            self.ring.reserve_batch(count)
        }

        /// Lock-free batch enqueue of packed `XboxDescSlot` records into the active frame's ring.
        #[inline]
        pub fn enqueue_batch(&self, slots: &[XboxDescSlot]) -> Option<u32> {
            self.ring.enqueue_batch(slots)
        }

        /// Alias for [`Self::enqueue_batch`].
        #[inline]
        pub fn enqueue_slice(&self, slots: &[XboxDescSlot]) -> Option<u32> {
            self.ring.enqueue_slice(slots)
        }

        /// Cumulative `(small_cpu_flushes, small_cpu_slots)` drained directly to CPU BAR
        /// without launching a GPU compute dispatch or `UAV(NULL)` barrier.
        #[inline]
        pub fn small_cpu_stats(&self) -> (u64, u64) {
            (
                self.total_small_cpu_flushes.load(Ordering::Relaxed),
                self.total_small_cpu_slots.load(Ordering::Relaxed),
            )
        }

        /// Translates `slots` on CPU and writes them directly into host-visible shader-visible
        /// GPU-BAR (`rec_base`), matching `CS_RelocateDescriptors` bit-for-bit.
        ///
        /// # Safety
        /// `rec_base` must be the verified linear 32B/slot BAR base of a live shader-visible
        /// descriptor heap covering `heap_slot_limit` main slots (plus `twin_base_slot` twin
        /// slots when `emit_twins` is true).
        pub unsafe fn flush_slice_cpu_bar(
            &self,
            slots: &[XboxDescSlot],
            rec_base: usize,
            heap_slot_limit: u32,
            twin_base_slot: u32,
            emit_twins: bool,
            native_cbv_256: bool,
        ) {
            if slots.is_empty() || rec_base == 0 || heap_slot_limit == 0 {
                return;
            }
            let st = self.pt_state.lock().unwrap_or_else(|e| e.into_inner());
            let l2_entries = (st.pt.l2.len() as u32)
                .min(st.pt_l2_capacity_blocks * (L2_BLOCK_ENTRIES as u32));
            let params = RelocParams::build(
                &self.profile,
                slots.len() as u32,
                0,
                twin_base_slot,
                l2_entries,
                native_cbv_256,
                emit_twins,
                emit_twins,
            );
            // SAFETY: caller upholds `rec_base` and `heap_slot_limit` invariants.
            unsafe {
                relocate_slots_to_cpu_bar(slots, &st.pt, &params, rec_base, heap_slot_limit);
            }
        }

        /// If `0 < pending < min_batch`, drains the pending flight from the L1-cached CPU mirror
        /// directly into `rec_base` on CPU in `~1 µs`, skipping `CS_RelocateDescriptors` and
        /// `UAV(NULL)` entirely. Returns the number of slots flushed on CPU (`0` if empty or
        /// `>= min_batch`, in which case the caller should emit a GPU prelude dispatch).
        ///
        /// # Safety
        /// Same `rec_base` and `heap_slot_limit` invariants as [`Self::flush_slice_cpu_bar`].
        pub unsafe fn flush_small_cpu_bar(
            &self,
            rec_base: usize,
            heap_slot_limit: u32,
            twin_base_slot: u32,
            emit_twins: bool,
            native_cbv_256: bool,
            min_batch: u32,
        ) -> u32 {
            let flushed = self.ring.drain_small_batch_cpu(min_batch, |slots| {
                // SAFETY: caller upholds `rec_base` and `heap_slot_limit` invariants.
                unsafe {
                    self.flush_slice_cpu_bar(
                        slots,
                        rec_base,
                        heap_slot_limit,
                        twin_base_slot,
                        emit_twins,
                        native_cbv_256,
                    );
                }
            });
            if flushed > 0 {
                self.total_slots.fetch_add(u64::from(flushed), Ordering::Relaxed);
                self.total_small_cpu_flushes.fetch_add(1, Ordering::Relaxed);
                self.total_small_cpu_slots.fetch_add(u64::from(flushed), Ordering::Relaxed);
            }
            flushed
        }

        /// Number of slots currently queued for the next [`Self::record_prelude`] dispatch.
        #[inline]
        pub fn pending_count(&self) -> u32 {
            self.ring.pending_count()
        }

        /// Cumulative `(relocated_slots, dispatches)` counters recorded by this engine.
        #[inline]
        pub fn stats(&self) -> (u64, u64) {
            (
                self.total_slots.load(Ordering::Relaxed),
                self.total_dispatches.load(Ordering::Relaxed),
            )
        }

        /// Cumulative `(l1_dwords_uploaded, l2_blocks_uploaded)` copied incrementally to VRAM.
        pub fn pt_dirty_upload_counts(&self) -> (u64, u64) {
            let s = self.pt_state.lock().unwrap_or_else(|e| e.into_inner());
            (s.l1_dwords_uploaded, s.l2_blocks_uploaded)
        }

        /// Current VRAM footprint in bytes of the L1 directory + L2 leaf table (`~4.06 MiB` default).
        pub fn vram_pt_bytes(&self) -> u64 {
            let s = self.pt_state.lock().unwrap_or_else(|e| e.into_inner());
            L1_BYTES + u64::from(s.pt_l2_capacity_blocks) * L2_BLOCK_BYTES
        }

        /// Runs a batch page-table mutation atomically under the page-table lock.
        pub fn with_page_table<R>(&self, f: impl FnOnce(&mut GpuPageTable) -> R) -> R {
            let mut st = self.pt_state.lock().unwrap_or_else(|e| e.into_inner());
            f(&mut st.pt)
        }

        /// Tags all uncommitted flight slices and PT upload slices with GPU submission `fence`.
        #[inline]
        pub fn commit_flight(&self, fence: u64) {
            self.ring.commit_flight(fence);
            self.pt_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .commit_flight(fence);
        }

        /// Reclaims all flight slices, CBV slots, PT upload slices, and retired buffers whose
        /// GPU submission fence `<= completed_fence`.
        #[inline]
        pub fn reclaim(&self, completed_fence: u64) {
            self.ring.reclaim(completed_fence);
            self.pt_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reclaim(completed_fence);
        }

        /// Commits and immediately reclaims up to `fence` after a synchronous GPU wait.
        #[inline]
        pub fn reclaim_sync(&self, fence: u64) {
            self.ring.reclaim_sync(fence);
            let mut st = self.pt_state.lock().unwrap_or_else(|e| e.into_inner());
            st.commit_flight(fence);
            st.reclaim(fence);
        }

        /// Number of in-flight + uncommitted dispatches currently held in the ring.
        #[inline]
        pub fn in_flight_dispatches(&self) -> usize {
            self.ring.in_flight_dispatches()
        }

        /// Current slot-ring write cursor offset.
        #[inline]
        pub fn ring_cursor_pos(&self) -> u32 {
            self.ring.cursor_pos()
        }

        /// Records the pre-draw GPU descriptor relocation prelude directly onto `host_heap_gpu`:
        /// 1. Atomically claims pending slots `[flight_start..flight_end)` from the fence-gated
        ///    `8 MiB` `RelocBatchRing` (returns `0` immediately with **0 GPU work** if empty).
        /// 2. Uploads ONLY dirty L1 dword runs and coalesced dirty 1 KiB L2 leaf blocks to VRAM
        ///    via the fence-gated `4 MiB` PT upload ring.
        /// 3. Binds `CS_RelocateDescriptors`, dispatches `ceil(count / 64)` directly onto
        ///    `host_heap_gpu` (with `RELOC_FLAG_TWIN_IN_MAIN` when `emit_twins`), and emits
        ///    ONE global `D3D12_RESOURCE_BARRIER_TYPE_UAV(NULL)` for RDNA2 K$ coherency.
        /// 4. Returns the number of relocated descriptor slots.
        pub fn record_prelude(
            &self,
            list: &ID3D12GraphicsCommandList,
            host_heap_gpu: u64,
            twin_base_slot: u32,
            emit_twins: bool,
            native_cbv_256: bool,
        ) -> u32 {
            let Some((count, src_slots_gpu, cbv_gpu, cbv_ptr)) = self.ring.take_pending_slice()
            else {
                return 0;
            };

            let (pt_l1_gpu, pt_l2_gpu, l2_entry_count) = {
                let mut st = self.pt_state.lock().unwrap_or_else(|e| e.into_inner());
                let st = &mut *st;

                // Grow device-local L2 VRAM buffer if mapped arenas exceed current block capacity (>16 GiB).
                let need_blocks = st.pt.l2_block_count();
                if need_blocks > st.pt_l2_capacity_blocks {
                    let new_cap = need_blocks.next_power_of_two().max(DEFAULT_L2_BLOCK_CAPACITY);
                    if let Ok(new_l2) = create_buffer(
                        &self.device,
                        D3D12_HEAP_TYPE_DEFAULT,
                        u64::from(new_cap) * L2_BLOCK_BYTES,
                        D3D12_RESOURCE_FLAG_NONE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ) {
                        // SAFETY: newly created committed buffer.
                        let new_gpu = unsafe { new_l2.GetGPUVirtualAddress() };
                        let old = std::mem::replace(&mut st.pt_l2_vram, new_l2);
                        st.uncommitted_retired_vram.push(old);
                        st.pt_l2_gpu = new_gpu;
                        st.pt_l2_capacity_blocks = new_cap;
                        st.pt_l2_in_srv = false;
                        st.pt.mark_all_l2_dirty();
                    }
                }

                let has_dirty = st
                    .pt
                    .drain_dirty(&mut st.scratch_l1_runs, &mut st.scratch_l2_blocks);
                if has_dirty || !st.pt_l1_in_srv || !st.pt_l2_in_srv {
                    let l1_dirty_bytes: usize = st
                        .scratch_l1_runs
                        .iter()
                        .map(|&(_, len)| (len as usize) * size_of::<u32>())
                        .sum();
                    let l2_dirty_bytes = st.scratch_l2_blocks.len() * (L2_BLOCK_BYTES as usize);
                    let total_dirty_bytes = l1_dirty_bytes + l2_dirty_bytes;

                    let l1_dirty = !st.scratch_l1_runs.is_empty();
                    let l2_dirty = !st.scratch_l2_blocks.is_empty();

                    // Transition dirty VRAM PT buffers from SRV -> COPY_DEST before copying.
                    let mut pre = Vec::with_capacity(2);
                    if l1_dirty && st.pt_l1_in_srv {
                        pre.push((
                            &st.pt_l1_vram,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        ));
                    }
                    if l2_dirty && st.pt_l2_in_srv {
                        pre.push((
                            &st.pt_l2_vram,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        ));
                    }
                    transition_barriers(list, &pre);

                    if total_dirty_bytes > 0
                        && let Some((up_res, up_ptr, up_base_off)) =
                            st.alloc_pt_upload(&self.device, total_dirty_bytes)
                    {
                        let mut up_off = 0usize;

                        // Copy dirty L1 dword runs.
                        if l1_dirty {
                            let l1_bytes = st.pt.l1_bytes();
                            for &(start_dw, count_dw) in &st.scratch_l1_runs {
                                let byte_len = (count_dw as usize) * size_of::<u32>();
                                let dst_off = (start_dw as usize) * size_of::<u32>();
                                if up_off + byte_len <= total_dirty_bytes {
                                    // SAFETY: disjoint slice inside fence-gated upload buffer.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            l1_bytes.as_ptr().add(dst_off),
                                            up_ptr.add(up_off),
                                            byte_len,
                                        );
                                        list.CopyBufferRegion(
                                            &st.pt_l1_vram,
                                            dst_off as u64,
                                            &up_res,
                                            (up_base_off + up_off) as u64,
                                            byte_len as u64,
                                        );
                                    }
                                    up_off += byte_len;
                                    st.l1_dwords_uploaded += u64::from(count_dw);
                                }
                            }
                        }

                        // Coalesce adjacent dirty 1 KiB L2 blocks into contiguous `CopyBufferRegion` calls.
                        if l2_dirty {
                            let l2_bytes = st.pt.l2_bytes();
                            let max_blocks = st.pt_l2_capacity_blocks;
                            let mut i = 0usize;
                            while i < st.scratch_l2_blocks.len() {
                                let b0 = st.scratch_l2_blocks[i];
                                if b0 >= max_blocks {
                                    i += 1;
                                    continue;
                                }
                                let mut end = i + 1;
                                while end < st.scratch_l2_blocks.len()
                                    && st.scratch_l2_blocks[end] == b0 + (end - i) as u32
                                    && st.scratch_l2_blocks[end] < max_blocks
                                {
                                    end += 1;
                                }
                                let run_blocks = (end - i) as u32;
                                let byte_len = (run_blocks as usize) * (L2_BLOCK_BYTES as usize);
                                let dst_off = (b0 as usize) * (L2_BLOCK_BYTES as usize);
                                if dst_off + byte_len <= l2_bytes.len()
                                    && up_off + byte_len <= total_dirty_bytes
                                {
                                    // SAFETY: disjoint slice inside fence-gated upload buffer.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            l2_bytes.as_ptr().add(dst_off),
                                            up_ptr.add(up_off),
                                            byte_len,
                                        );
                                        list.CopyBufferRegion(
                                            &st.pt_l2_vram,
                                            dst_off as u64,
                                            &up_res,
                                            (up_base_off + up_off) as u64,
                                            byte_len as u64,
                                        );
                                    }
                                    up_off += byte_len;
                                    st.l2_blocks_uploaded += u64::from(run_blocks);
                                }
                                i = end;
                            }
                        }
                    }

                    // Transition uploaded / initial PT buffers to `NON_PIXEL_SHADER_RESOURCE`.
                    let mut post = Vec::with_capacity(2);
                    if !st.pt_l1_in_srv || l1_dirty {
                        post.push((
                            &st.pt_l1_vram,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        ));
                        st.pt_l1_in_srv = true;
                    }
                    if !st.pt_l2_in_srv || l2_dirty {
                        post.push((
                            &st.pt_l2_vram,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        ));
                        st.pt_l2_in_srv = true;
                    }
                    transition_barriers(list, &post);
                }

                let l2_entries = (st.pt.l2.len() as u32)
                    .min(st.pt_l2_capacity_blocks * (L2_BLOCK_ENTRIES as u32));
                (st.pt_l1_gpu, st.pt_l2_gpu, l2_entries)
            };

            let params = RelocParams::build(
                &self.profile,
                count,
                0,
                twin_base_slot,
                l2_entry_count,
                native_cbv_256,
                emit_twins,
                emit_twins, // RELOC_FLAG_TWIN_IN_MAIN when targeting unified HostHeap GPUVA
            );
            // SAFETY: `cbv_ptr` points to this frame's persistently mapped 256B upload buffer.
            unsafe {
                cbv_ptr.write(params);
                self.pipeline.dispatch(
                    list,
                    count,
                    cbv_gpu,
                    src_slots_gpu,
                    pt_l1_gpu,
                    pt_l2_gpu,
                    host_heap_gpu,
                    host_heap_gpu,
                    self.fallback_mask_gpu,
                );
            }
            // Single global NULL UAV barrier flushes GL2 and invalidates RDNA2 K$ for direct heap reads.
            emit_global_uav_barrier(list);

            self.total_slots.fetch_add(u64::from(count), Ordering::Relaxed);
            self.total_dispatches.fetch_add(1, Ordering::Relaxed);
            count
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use super::d3d12::*;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, s};

    struct TestGpu {
        name: String,
        vendor_id: u32,
        device: ID3D12Device,
        info_queue: Option<ID3D12InfoQueue>,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        pipeline: RelocatorPipeline,
    }

    impl Drop for TestGpu {
        fn drop(&mut self) {
            // SAFETY: owned Win32 event handle.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }

    impl TestGpu {
        fn open_hw(enable_debug: bool) -> Option<Self> {
            // SAFETY: standard DXGI + D3D12 hardware device setup for isolated test.
            unsafe {
                if enable_debug {
                    let mut dbg: Option<ID3D12Debug> = None;
                    if D3D12GetDebugInterface(&mut dbg).is_ok()
                        && let Some(d) = dbg
                    {
                        d.EnableDebugLayer();
                    }
                }
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let mut chosen: Option<(IDXGIAdapter1, String, u32)> = None;
                let mut idx = 0u32;
                while let Ok(adapter) = factory.EnumAdapters1(idx) {
                    idx += 1;
                    let Ok(desc) = adapter.GetDesc1() else {
                        continue;
                    };
                    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                        continue;
                    }
                    let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                    let name = String::from_utf16_lossy(&desc.Description[..end]);
                    // Prefer AMD hardware adapter (`0x1002`), fall back to first hardware GPU.
                    if desc.VendorId == 0x1002 {
                        chosen = Some((adapter, name, desc.VendorId));
                        break;
                    }
                    if chosen.is_none() {
                        chosen = Some((adapter, name, desc.VendorId));
                    }
                }
                let (adapter, name, vendor_id) = chosen?;
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let info_queue = device.cast::<ID3D12InfoQueue>().ok();
                if let Some(ref iq) = info_queue {
                    iq.ClearStoredMessages();
                }
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                let pipeline = RelocatorPipeline::new(&device)
                    .expect("CS_RelocateDescriptors cs_5_1 shader must compile cleanly");
                Some(Self {
                    name,
                    vendor_id,
                    device,
                    info_queue,
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    pipeline,
                })
            }
        }

        fn make_buffer(
            &self,
            heap_type: D3D12_HEAP_TYPE,
            size: u64,
            flags: D3D12_RESOURCE_FLAGS,
            state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: heap_type,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: size.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
            };
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: valid buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
                    .expect("CreateCommittedResource failed");
            }
            res.expect("missing resource")
        }

        fn upload_bytes(&self, bytes: &[u8]) -> ID3D12Resource {
            let size = (bytes.len() as u64).next_multiple_of(256).max(256);
            let buf = self.make_buffer(
                D3D12_HEAP_TYPE_UPLOAD,
                size,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            // SAFETY: newly created upload buffer is mappable and large enough for `bytes`.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                buf.Map(0, None, Some(&mut ptr)).expect("Map upload");
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, size as usize);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
                buf.Unmap(0, None);
            }
            buf
        }

        fn run_and_wait(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList, &RelocatorPipeline)) {
            // SAFETY: command allocator and list are idle between synchronous test runs.
            unsafe {
                self.allocator.Reset().expect("allocator reset");
                self.list.Reset(&self.allocator, None).expect("list reset");
                record(&self.list, &self.pipeline);
                self.list.Close().expect("list close");
                let cmd: ID3D12CommandList = self.list.cast().expect("cast list");
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.submitted += 1;
                self.queue.Signal(&self.fence, self.submitted).expect("signal");
                self.fence.SetEventOnCompletion(self.submitted, self.event).expect("event");
                WaitForSingleObject(self.event, INFINITE);
                self.device
                    .GetDeviceRemovedReason()
                    .expect("device must not be removed during GPU descriptor relocation");
            }
        }

        fn drain_debug_messages(&self) -> (u32, Vec<String>) {
            let Some(ref iq) = self.info_queue else {
                return (0, Vec::new());
            };
            let mut errors = 0u32;
            let mut msgs = Vec::new();
            // SAFETY: valid `ID3D12InfoQueue` queries.
            unsafe {
                let count = iq.GetNumStoredMessagesAllowedByRetrievalFilter();
                for i in 0..count {
                    let mut len = 0usize;
                    if iq.GetMessage(i, None, &mut len).is_err() || len == 0 {
                        continue;
                    }
                    let mut raw = vec![0u8; len];
                    let msg_ptr = raw.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if iq.GetMessage(i, Some(msg_ptr), &mut len).is_ok() {
                        let m = &*msg_ptr;
                        let is_err = matches!(
                            m.Severity,
                            D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR
                        );
                        if is_err {
                            errors += 1;
                        }
                        let text = if !m.pDescription.is_null() && m.DescriptionByteLength > 0 {
                            let s = std::slice::from_raw_parts(
                                m.pDescription.cast::<u8>(),
                                m.DescriptionByteLength.saturating_sub(1),
                            );
                            String::from_utf8_lossy(s).into_owned()
                        } else {
                            String::new()
                        };
                        msgs.push(format!("[sev={} id={}] {}", m.Severity.0, m.ID.0, text));
                    }
                }
                iq.ClearStoredMessages();
            }
            (errors, msgs)
        }
    }

    fn transition_buf(
        list: &ID3D12GraphicsCommandList,
        res: &ID3D12Resource,
        before: D3D12_RESOURCE_STATES,
        after: D3D12_RESOURCE_STATES,
    ) {
        if before == after {
            return;
        }
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(res) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        // SAFETY: valid buffer state transition; `pResource` borrowed for duration of call.
        unsafe {
            list.ResourceBarrier(&[barrier]);
        }
    }

    fn uav_barrier(list: &ID3D12GraphicsCommandList, res: Option<&ID3D12Resource>) {
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: match res {
                        Some(r) => unsafe { std::mem::transmute_copy(r) },
                        None => std::mem::ManuallyDrop::new(None),
                    },
                }),
            },
        };
        // SAFETY: valid UAV barrier.
        unsafe {
            list.ResourceBarrier(&[barrier]);
        }
    }

    #[test]
    fn page_table_64gib_boundaries_and_lookup() {
        let mut pt = GpuPageTable::new();
        assert_eq!(pt.l1_bytes().len(), L1_ENTRIES * 4);
        assert!(pt.map_region(0x0001_0000, 0x0000_0020_0000_0000, 256 * 1024 + 12_345, PT_FLAG_IN_PLACE));
        assert!(pt.map_region(0x000F_FFC0_0000, 0x0000_0030_0000_0000, 4 * 1024 * 1024, PT_FLAG_IN_PLACE));
        // Misaligned or past 64 GiB must fail.
        assert!(!pt.map_region(0x1234, 0x1000_0000, 4096, 0));
        assert!(!pt.map_region(PAGE_TABLE_VA_LIMIT, 0x1000_0000, 65536, 0));

        // Exact hit inside first page.
        assert_eq!(
            pt.lookup(0x0001_0100),
            Some((0x0000_0020_0000_0100, 256 * 1024 + 12_345 - 0x100, PT_FLAG_IN_PLACE | PT_FLAG_VALID))
        );
        // Exact hit inside partial tail page (page 4 = +256 KiB, valid 12,345 bytes).
        assert_eq!(
            pt.lookup(0x0005_0000 + 12_344),
            Some((0x0000_0020_0004_0000 + 12_344, 1, PT_FLAG_IN_PLACE | PT_FLAG_VALID))
        );
        // One byte past end of tail page -> OOB miss.
        assert_eq!(pt.lookup(0x0005_0000 + 12_345), None);
        // Top of 64 GiB space (`0x000F_FFFF_FFFF`).
        assert_eq!(
            pt.lookup(0x000F_FFFF_FF00),
            Some((0x0000_0030_003F_FF00, 256, PT_FLAG_IN_PLACE | PT_FLAG_VALID))
        );
        assert_eq!(pt.lookup(PAGE_TABLE_VA_LIMIT), None);
    }

    #[test]
    fn gpu_desc_reloc_50k_parity_and_timing_on_rx6800() {
        let mut gpu = TestGpu::open_hw(true).expect("live hardware D3D12 GPU required (AMD RX 6800)");
        eprintln!(
            "LEAP2_GPU_ADAPTER: {} (vendor={:#06x}, debug_layer={})",
            gpu.name,
            gpu.vendor_id,
            gpu.info_queue.is_some()
        );
        let profile = probe_amd_driver_profile(&gpu.device)
            .expect("live AMD RDNA2 amdxc64 descriptor layout probe must succeed on RX 6800");
        eprintln!(
            "LEAP2_AMD_PROFILE: raw_srv_flags={:#010x} raw_4b_ok={} cbv_flags={:?}",
            profile.raw_srv_flags,
            profile.raw_4b_ok,
            profile.cbv_flags.map(|(hi, f)| format!("{hi:#018x}/{f:#010x}"))
        );
        assert!(profile.cbv_flags.is_some(), "RX 6800 must report verified CBV flags");
        assert!(profile.raw_4b_ok, "RX 6800 must support 4B-aligned raw s# descriptors");

        // Build realistic 64 GiB 2-level page table mapping multiple Xbox pools/arenas:
        // - Pool 4 GPU_ARENA @ 0x05_0000_0000 (256 MiB)
        // - Pool 4 CPU_ARENA @ 0x01_0000_0000 (128 MiB)
        // - Pool 2 Transient @ 0x08_4000_0000 (64 MiB)
        // - High VA region   @ 0x0F_8000_0000 (16 MiB + 13,312B partial tail to exercise carry & tail OOB!)
        let mut pt = GpuPageTable::new();
        // Deliberately pick a PC base whose low 32 bits are near `0xFFFF_8000` so page_off addition
        // exercises 32->64 bit carry in `lookup_pt`!
        let regions: [(u64, u64, u64); 4] = [
            (0x0000_0005_0000_0000, 0x0000_0010_0000_0000, 256 * 1024 * 1024),
            (0x0000_0001_0000_0000, 0x0000_0011_0000_0000, 128 * 1024 * 1024),
            (0x0000_0008_4000_0000, 0x0000_0012_FFFF_0000, 64 * 1024 * 1024),
            (0x0000_000F_8000_0000, 0x0000_0015_FFFF_0000, 16 * 1024 * 1024 + 13_312),
        ];
        for (xva, pva, len) in regions {
            assert!(pt.map_region(xva, pva, len, PT_FLAG_IN_PLACE));
        }

        // Cross-check real RX 6800 `CreateConstantBufferView` & `CreateShaderResourceView`
        // against `make_amd_buffer_rec` on an actual committed GPU buffer!
        let real_buf = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            65_536,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: live D3D12 buffer.
        let real_buf_gpu = unsafe { real_buf.GetGPUVirtualAddress() };
        let real_xva = 0x0000_000A_0000_0000u64;
        assert!(pt.map_region(real_xva, real_buf_gpu, 65_536, PT_FLAG_IN_PLACE));

        // Populate a realistic 50,000-descriptor frame workload:
        // - 0..15_000:      256B-aligned Native CBVs (including slot 0 pointing to `real_xva + 512`)
        // - 15_000..25_000: 16B-unaligned CBVs (16B/48B/80B offsets inside mapped arenas)
        // - 25_000..40_000: PlacedBufferSRVs (raw/structured, 4B/16B/256B aligned, including slot 25_000 -> `real_xva + 128`)
        // - 40_000..43_000: TypedBuffers (custom RDNA2 `word1_hi` stride + `word3` format/swizzle)
        // - 43_000..46_000: Null + OOB + Unmapped + Tail-clamped + Strict-OOB edge cases
        // - 46_000..50_000: TexturePassthrough & SamplerOrUnsupported (preserved in-place!)
        const COUNT: usize = 50_000;
        let mut slots = Vec::with_capacity(COUNT);
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for i in 0..COUNT {
            let slot = if i == 0 {
                // Exact hardware cross-check slot: 256B-aligned CBV into `real_buf` at +512, 1024B.
                XboxDescSlot::cbv(real_xva + 512, 1024)
            } else if i < 15_000 {
                let (xva, _, len) = regions[i & 3];
                let max_off = (len - 4096) & !255;
                let off = (next_u64() % max_off) & !255;
                let sz = ((((next_u64() % 256) + 1) * 16) as u32).min(65_536);
                XboxDescSlot::cbv(xva + off, sz)
            } else if i < 25_000 {
                let (xva, _, len) = regions[i & 3];
                let max_off = (len - 4096) & !255;
                let base_off = (next_u64() % max_off) & !255;
                // Deliberately non-256B aligned (16B..240B in steps of 16B).
                let sub = 16 + ((next_u64() % 15) * 16);
                let sz = (((next_u64() % 128) + 1) * 16) as u32;
                XboxDescSlot::cbv(xva + base_off + sub, sz)
            } else if i == 25_000 {
                // Exact hardware cross-check slot: raw buffer SRV into `real_buf` at +128, 2048B.
                XboxDescSlot::placed_buffer_srv(real_xva + 128, 2048, false)
            } else if i < 40_000 {
                let (xva, _, len) = regions[i & 3];
                let max_off = (len - 8192) & !255;
                let off = (next_u64() % max_off) & !3;
                let sz = (((next_u64() % 1024) + 1) * 4) as u32;
                XboxDescSlot::placed_buffer_srv(xva + off, sz, (i & 7) == 0)
            } else if i < 43_000 {
                let (xva, _, len) = regions[i & 3];
                let max_off = (len - 8192) & !255;
                let off = (next_u64() % max_off) & !15;
                let elem_stride = match i % 3 {
                    0 => 4u32,
                    1 => 16u32,
                    _ => 32u32,
                };
                let word1_hi = (elem_stride & 0x3FFF) << 16;
                let recs = ((next_u64() % 256) + 1) as u32;
                let rdna2_w3 = profile.raw_srv_flags ^ 0x0000_1000;
                XboxDescSlot::typed_buffer(xva + off, word1_hi, recs, rdna2_w3, elem_stride)
            } else if i < 46_000 {
                match i % 6 {
                    0 => XboxDescSlot::null(),
                    1 => XboxDescSlot::cbv(0x0000_000E_1234_5600, 512), // unmapped VA
                    2 => XboxDescSlot::placed_buffer_srv(0x0000_000F_8100_3400, 1024, false), // past 13,312B tail
                    3 => XboxDescSlot::placed_buffer_srv(0x0000_000F_8100_3000, 4096, true), // strict OOB tail
                    4 => XboxDescSlot::cbv(0x0000_000F_8100_3200, 4096), // partial 512B tail CBV
                    _ => XboxDescSlot::cbv(0, 0), // zero VA / zero size
                }
            } else if i < 49_000 {
                XboxDescSlot::texture_passthrough()
            } else {
                XboxDescSlot::sampler_or_unsupported()
            };
            slots.push(slot);
        }

        // Upload static buffers once (source descriptors + L1 + L2 page tables).
        // SAFETY: `XboxDescSlot` is `#[repr(C)]` plain `u32` fields (32 bytes, no padding).
        let src_bytes = unsafe {
            std::slice::from_raw_parts(slots.as_ptr().cast::<u8>(), slots.len() * size_of::<XboxDescSlot>())
        };
        let src_upload = gpu.upload_bytes(src_bytes);
        let pt_l1_upload = gpu.upload_bytes(pt.l1_bytes());
        let pt_l2_upload = gpu.upload_bytes(pt.l2_bytes());

        // Copy inputs into device-local DEFAULT VRAM so GPU timestamp measures pure on-GPU
        // relocation latency (not PCIe system-RAM reads!).
        let src_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            src_bytes.len() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let pt_l1_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            pt.l1_bytes().len() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let pt_l2_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            pt.l2_bytes().len() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        let desc_buf_bytes = (COUNT * 32) as u64;
        let mask_words = COUNT.div_ceil(32);
        let mask_bytes = (mask_words * 4) as u64;

        // Pre-seed `dst_main` & `dst_twin` with unique deterministic sentinel bytes so we PROVE
        // `TexturePassthrough` / `SamplerOrUnsupported` slots are preserved bit-for-bit in-place!
        let mut init_main = vec![[0u8; 32]; COUNT];
        let mut init_twin = vec![[0u8; 32]; COUNT];
        for i in 0..COUNT {
            let tag_m = 0xA500_0000_0000_0000u64 | (i as u64);
            let tag_t = 0x5A00_0000_0000_0000u64 | (i as u64);
            init_main[i][0..8].copy_from_slice(&tag_m.to_le_bytes());
            init_main[i][8..16].copy_from_slice(&(!tag_m).to_le_bytes());
            init_main[i][16..24].copy_from_slice(&(tag_m.rotate_left(17)).to_le_bytes());
            init_main[i][24..32].copy_from_slice(&(tag_m.rotate_right(9)).to_le_bytes());
            init_twin[i][0..8].copy_from_slice(&tag_t.to_le_bytes());
            init_twin[i][8..16].copy_from_slice(&(!tag_t).to_le_bytes());
            init_twin[i][16..24].copy_from_slice(&(tag_t.rotate_left(13)).to_le_bytes());
            init_twin[i][24..32].copy_from_slice(&(tag_t.rotate_right(5)).to_le_bytes());
        }
        // SAFETY: `[[u8; 32]]` is contiguous `COUNT * 32` bytes.
        let init_main_bytes =
            unsafe { std::slice::from_raw_parts(init_main.as_ptr().cast::<u8>(), COUNT * 32) };
        let init_twin_bytes =
            unsafe { std::slice::from_raw_parts(init_twin.as_ptr().cast::<u8>(), COUNT * 32) };
        let init_main_up = gpu.upload_bytes(init_main_bytes);
        let init_twin_up = gpu.upload_bytes(init_twin_bytes);
        let zero_mask_up = gpu.upload_bytes(&vec![0u8; mask_bytes as usize]);

        let dst_main_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            desc_buf_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let dst_twin_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            desc_buf_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let mask_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            mask_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        let rb_main = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            desc_buf_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let rb_twin = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            desc_buf_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let rb_mask = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            mask_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        // Upload static inputs once to VRAM.
        gpu.run_and_wait(|list, _| {
            // SAFETY: valid VRAM buffer copy & state transitions.
            unsafe {
                list.CopyBufferRegion(&src_vram, 0, &src_upload, 0, src_bytes.len() as u64);
                list.CopyBufferRegion(&pt_l1_vram, 0, &pt_l1_upload, 0, pt.l1_bytes().len() as u64);
                list.CopyBufferRegion(&pt_l2_vram, 0, &pt_l2_upload, 0, pt.l2_bytes().len() as u64);
            }
            transition_buf(
                list,
                &src_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            transition_buf(
                list,
                &pt_l1_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            transition_buf(
                list,
                &pt_l2_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
        });

        // Create GPU Timestamp QueryHeap (`ID3D12QueryHeap(D3D12_QUERY_TYPE_TIMESTAMP)`).
        const ITERS: usize = 32;
        const WARMUP: usize = 4;
        const TOTAL_RUNS: usize = WARMUP + ITERS;
        let query_count = (TOTAL_RUNS * 2) as u32;
        let mut qheap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid timestamp query heap creation.
        unsafe {
            gpu.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: query_count,
                        NodeMask: 0,
                    },
                    &mut qheap,
                )
                .expect("CreateQueryHeap(TIMESTAMP) failed");
        }
        let qheap = qheap.expect("missing query heap");
        let ts_readback = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            u64::from(query_count) * 8,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: live direct command queue.
        let ts_freq = unsafe { gpu.queue.GetTimestampFrequency() }.expect("GetTimestampFrequency");
        assert!(ts_freq > 0);

        // Run & verify BOTH modes:
        //   Mode A: `PORT_CBV=1` (`native_cbv_256 = false`, `emit_twins = true`) — dual 1.6 MB + 1.6 MB
        //   Mode B: `PORT_CBV=0 + VICTORY_NATIVE_CBV_256=1` (`native_cbv_256 = true`, `emit_twins = false`) — single 1.6 MB
        let mut first_pass = true;
        for &(label, native_cbv_256, emit_twins) in &[
            ("PORT_CBV=1 (dual main+raw_twin)", false, true),
            ("NATIVE_CBV_256=1 (single 32B CBV, 0 twins)", true, false),
        ] {
            let params = RelocParams::build(
                &profile,
                COUNT as u32,
                0,
                0,
                pt.l2.len() as u32,
                native_cbv_256,
                emit_twins,
                false,
            );
            // SAFETY: `RelocParams` is `#[repr(C)]` plain `u32` fields.
            let params_bytes = unsafe {
                std::slice::from_raw_parts((&raw const params).cast::<u8>(), size_of::<RelocParams>())
            };
            let cbv_up = gpu.upload_bytes(params_bytes);

            // SAFETY: live GPU resources.
            let (cbv_gpu, src_gpu, l1_gpu, l2_gpu, main_gpu, twin_gpu, mask_gpu) = unsafe {
                (
                    cbv_up.GetGPUVirtualAddress(),
                    src_vram.GetGPUVirtualAddress(),
                    pt_l1_vram.GetGPUVirtualAddress(),
                    pt_l2_vram.GetGPUVirtualAddress(),
                    dst_main_vram.GetGPUVirtualAddress(),
                    dst_twin_vram.GetGPUVirtualAddress(),
                    mask_vram.GetGPUVirtualAddress(),
                )
            };

            // 1. Parity pass: reset outputs to sentinel bytes, run ONE dispatch, read back all 3.2+ MB.
            let src_state_before = if first_pass {
                D3D12_RESOURCE_STATE_COPY_DEST
            } else {
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            };
            first_pass = false;

            gpu.run_and_wait(|list, pipeline| {
                transition_buf(list, &dst_main_vram, src_state_before, D3D12_RESOURCE_STATE_COPY_DEST);
                transition_buf(list, &dst_twin_vram, src_state_before, D3D12_RESOURCE_STATE_COPY_DEST);
                transition_buf(list, &mask_vram, src_state_before, D3D12_RESOURCE_STATE_COPY_DEST);
                // SAFETY: valid buffer copies.
                unsafe {
                    list.CopyBufferRegion(&dst_main_vram, 0, &init_main_up, 0, desc_buf_bytes);
                    list.CopyBufferRegion(&dst_twin_vram, 0, &init_twin_up, 0, desc_buf_bytes);
                    list.CopyBufferRegion(&mask_vram, 0, &zero_mask_up, 0, mask_bytes);
                }
                transition_buf(
                    list,
                    &dst_main_vram,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                transition_buf(
                    list,
                    &dst_twin_vram,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                transition_buf(
                    list,
                    &mask_vram,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                // SAFETY: all buffers transitioned and live.
                unsafe {
                    pipeline.dispatch(
                        list,
                        COUNT as u32,
                        cbv_gpu,
                        src_gpu,
                        l1_gpu,
                        l2_gpu,
                        main_gpu,
                        twin_gpu,
                        mask_gpu,
                    );
                }
                transition_buf(
                    list,
                    &dst_main_vram,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                transition_buf(
                    list,
                    &dst_twin_vram,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                transition_buf(
                    list,
                    &mask_vram,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                // SAFETY: valid readback copies.
                unsafe {
                    list.CopyBufferRegion(&rb_main, 0, &dst_main_vram, 0, desc_buf_bytes);
                    list.CopyBufferRegion(&rb_twin, 0, &dst_twin_vram, 0, desc_buf_bytes);
                    list.CopyBufferRegion(&rb_mask, 0, &mask_vram, 0, mask_bytes);
                }
                transition_buf(
                    list,
                    &dst_main_vram,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                transition_buf(
                    list,
                    &dst_twin_vram,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                transition_buf(
                    list,
                    &mask_vram,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
            });

            // Compute pure-Rust reference matching `descriptor/host.rs::make_amd_buffer_rec`.
            let mut ref_main = init_main.clone();
            let mut ref_twin = init_twin.clone();
            let mut ref_mask = vec![0u32; mask_words];
            relocate_descriptors_cpu_ref(&slots, &pt, &params, &mut ref_main, &mut ref_twin, &mut ref_mask);

            // Compare ALL 50,000 × 32B main + 50,000 × 32B twin + fallback_mask bit-for-bit!
            let mut main_diffs = 0usize;
            let mut twin_diffs = 0usize;
            let mut mask_diffs = 0usize;
            let (gpu_slot0, gpu_slot25k) = unsafe {
                let mut pm = std::ptr::null_mut();
                rb_main.Map(0, None, Some(&mut pm)).expect("Map rb_main");
                let got_main = std::slice::from_raw_parts(pm.cast::<[u8; 32]>(), COUNT);
                let s0 = got_main[0];
                let s25k = got_main[25_000];
                for i in 0..COUNT {
                    if got_main[i] != ref_main[i] {
                        if main_diffs < 5 {
                            eprintln!(
                                "MAIN_DIFF[{label}] slot={i}: got={:02x?} ref={:02x?}",
                                got_main[i], ref_main[i]
                            );
                        }
                        main_diffs += 1;
                    }
                }
                rb_main.Unmap(0, None);

                let mut pt_ptr = std::ptr::null_mut();
                rb_twin.Map(0, None, Some(&mut pt_ptr)).expect("Map rb_twin");
                let got_twin = std::slice::from_raw_parts(pt_ptr.cast::<[u8; 32]>(), COUNT);
                for i in 0..COUNT {
                    if got_twin[i] != ref_twin[i] {
                        if twin_diffs < 5 {
                            eprintln!(
                                "TWIN_DIFF[{label}] slot={i}: got={:02x?} ref={:02x?}",
                                got_twin[i], ref_twin[i]
                            );
                        }
                        twin_diffs += 1;
                    }
                }
                rb_twin.Unmap(0, None);

                let mut pk = std::ptr::null_mut();
                rb_mask.Map(0, None, Some(&mut pk)).expect("Map rb_mask");
                let got_mask = std::slice::from_raw_parts(pk.cast::<u32>(), mask_words);
                for i in 0..mask_words {
                    if got_mask[i] != ref_mask[i] {
                        if mask_diffs < 5 {
                            eprintln!(
                                "MASK_DIFF[{label}] word={i}: got={:#010x} ref={:#010x}",
                                got_mask[i], ref_mask[i]
                            );
                        }
                        mask_diffs += 1;
                    }
                }
                rb_mask.Unmap(0, None);
                (s0, s25k)
            };

            let fallback_bits: u32 = ref_mask.iter().map(|w| w.count_ones()).sum();
            assert_eq!(main_diffs, 0, "[{label}] expected 0 byte diffs in 50,000 × 32B dst_main");
            assert_eq!(twin_diffs, 0, "[{label}] expected 0 byte diffs in 50,000 × 32B dst_twin");
            assert_eq!(mask_diffs, 0, "[{label}] expected 0 diffs in fallback_mask");

            // Cross-check GPU-produced slot 0 (CBV) and slot 25,000 (Raw SRV) directly against
            // live RX 6800 D3D12 `CreateConstantBufferView` + `CreateShaderResourceView`!
            let check_heap: ID3D12DescriptorHeap = unsafe {
                gpu.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 4,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .expect("check heap")
            };
            let check_cpu = unsafe { check_heap.GetCPUDescriptorHandleForHeapStart().ptr };
            let (check_rec, _) = probe_amd_linear_bases(check_cpu, 32, &[0, 1, 2, 3])
                .expect("check heap linear bases");
            unsafe {
                let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: real_buf_gpu + 512,
                    SizeInBytes: 1024,
                };
                gpu.device
                    .CreateConstantBufferView(Some(&cbv_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: check_cpu });
                let raw_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 128 / 4,
                            NumElements: 2048 / 4,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                gpu.device.CreateShaderResourceView(
                    &real_buf,
                    Some(&raw_desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: check_cpu + 32 },
                );
            }
            let mut hw_cbv = [0u8; 32];
            let mut hw_raw = [0u8; 32];
            assert!(crate::host::read_into(check_rec as *const u8, &mut hw_cbv));
            assert!(crate::host::read_into((check_rec + 32) as *const u8, &mut hw_raw));
            assert_eq!(
                gpu_slot0, hw_cbv,
                "[{label}] GPU-relocated CBV must be 100% bit-identical to live amdxc64 CreateConstantBufferView!"
            );
            assert_eq!(
                gpu_slot25k, hw_raw,
                "[{label}] GPU-relocated PlacedBufferSRV must be 100% bit-identical to live amdxc64 CreateShaderResourceView(RAW)!"
            );

            // 2. GPU Timestamp Benchmark: WARMUP + ITERS back-to-back dispatches bracketed by timestamps.
            gpu.run_and_wait(|list, pipeline| {
                for iter in 0..TOTAL_RUNS {
                    let q0 = (iter * 2) as u32;
                    let q1 = q0 + 1;
                    // SAFETY: valid timestamp queries and live compute dispatch.
                    unsafe {
                        list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0);
                        pipeline.dispatch(
                            list,
                            COUNT as u32,
                            cbv_gpu,
                            src_gpu,
                            l1_gpu,
                            l2_gpu,
                            main_gpu,
                            twin_gpu,
                            mask_gpu,
                        );
                        uav_barrier(list, None);
                        list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q1);
                    }
                }
                // SAFETY: resolving `query_count` u64 timestamps into readback buffer.
                unsafe {
                    list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, query_count, &ts_readback, 0);
                }
            });

            let mut times_us = Vec::with_capacity(ITERS);
            // SAFETY: fence completed; timestamp readback buffer holds `TOTAL_RUNS * 2` u64 ticks.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                ts_readback.Map(0, None, Some(&mut ptr)).expect("Map ts_readback");
                let ticks = std::slice::from_raw_parts(ptr.cast::<u64>(), TOTAL_RUNS * 2);
                for iter in WARMUP..TOTAL_RUNS {
                    let dt = ticks[iter * 2 + 1].saturating_sub(ticks[iter * 2]);
                    let us = (dt as f64) * 1_000_000.0 / (ts_freq as f64);
                    times_us.push(us);
                }
                ts_readback.Unmap(0, None);
            }
            times_us.sort_by(|a, b| a.total_cmp(b));
            let min_us = times_us[0];
            let med_us = times_us[times_us.len() / 2];
            let p95_us = times_us[(times_us.len() * 95) / 100];
            let mean_us = times_us.iter().sum::<f64>() / (times_us.len() as f64);
            let bytes_written = if emit_twins { 2 * desc_buf_bytes } else { desc_buf_bytes };
            let eff_gb_s = ((src_bytes.len() as u64 + bytes_written) as f64) / (med_us * 1e-6) / 1e9;
            eprintln!(
                "LEAP2_BENCH_50K [{label}]: 0 byte diffs (1.6MB main + 1.6MB twin + mask, fallback_bits={fallback_bits}) | min={min_us:.2}us med={med_us:.2}us ({:.4}ms) p95={p95_us:.2}us mean={mean_us:.2}us | eff_bw={eff_gb_s:.1} GB/s | ts_freq={ts_freq} Hz",
                med_us / 1000.0
            );
            assert!(
                med_us < 200.0,
                "[{label}] expected 50k GPU descriptor relocation < 200us (0.20ms), got {med_us:.2}us"
            );
        }

        let (dbg_errors, dbg_msgs) = gpu.drain_debug_messages();
        for m in &dbg_msgs {
            eprintln!("LEAP2_D3D12_DEBUG: {m}");
        }
        assert_eq!(
            dbg_errors, 0,
            "D3D12 Debug Layer reported {dbg_errors} errors during 50k benchmark!"
        );
        if gpu.info_queue.is_some() {
            eprintln!("LEAP2_DEBUG_LAYER: active, 0 errors verified!");
        } else {
            eprintln!(
                "LEAP2_DEBUG_LAYER: unavailable on host (d3d12SDKLayers.dll not installed); 0 device errors, 0 TDRs!"
            );
        }
    }

    /// CRITICAL HARDWARE CHECK on live AMD RX 6800:
    /// Proves whether a Compute Shader bound with Root UAV = `sv_heap.GetGPUDescriptorHandleForHeapStart().ptr`
    /// can write 32-byte RDNA2 `s#` descriptors DIRECTLY into an `ID3D12DescriptorHeap` in VRAM,
    /// whether a consumer Compute Shader immediately reads the relocated CBV + Raw SRV after a
    /// UAV barrier without stale K$/L2 cache or TDR, AND reports exact D3D12 Debug Layer status!
    #[test]
    fn gpu_desc_reloc_direct_heap_uav_probe_on_rx6800() {
        let mut gpu = TestGpu::open_hw(false).expect("live hardware D3D12 GPU required (AMD RX 6800)");
        let profile = probe_amd_driver_profile(&gpu.device)
            .expect("live AMD RDNA2 amdxc64 descriptor layout probe must succeed on RX 6800");

        // 1. Create target shader-visible CBV/SRV/UAV descriptor heap (`64` slots).
        let sv_heap: ID3D12DescriptorHeap = unsafe {
            gpu.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 64,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("sv_heap")
        };
        let sv_cpu = unsafe { sv_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let sv_gpu = unsafe { sv_heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let (sv_rec, sv_sec) = probe_amd_linear_bases(sv_cpu, 32, &[0, 1, 7, 8, 32, 63])
            .expect("sv_heap linear bases");
        eprintln!(
            "LEAP2_DIRECT_HEAP_PROBE: sv_gpu={sv_gpu:#018x} sv_rec_cpu={sv_rec:#018x} sv_sec_cpu={sv_sec:#018x} diff_sec_rec={:#x}",
            sv_sec.wrapping_sub(sv_rec)
        );

        // 2. Create a target data buffer in DEFAULT VRAM containing known magic u32s at +256 (CBV) and +512 (Raw SRV).
        let mut payload = vec![0u32; 256];
        payload[64] = 0xDEAD_BEEF; // byte +256 (CBV dword 0)
        payload[65] = 0xCAFE_BABE; // byte +260 (CBV dword 1)
        payload[66] = 0x1337_C0DE; // byte +264 (CBV dword 2)
        payload[67] = 0x4242_7777; // byte +268 (CBV dword 3)
        payload[128] = 0xA1B2_C3D4; // byte +512 (Raw SRV dword 0)
        payload[129] = 0x5566_7788; // byte +516 (Raw SRV dword 1)
        payload[130] = 0x99AA_BBCC; // byte +520 (Raw SRV dword 2)
        payload[131] = 0xDDEE_FF01; // byte +524 (Raw SRV dword 3)
        let payload_bytes = unsafe {
            std::slice::from_raw_parts(payload.as_ptr().cast::<u8>(), payload.len() * 4)
        };
        let payload_up = gpu.upload_bytes(payload_bytes);
        let payload_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            4096,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let payload_gpu = unsafe { payload_vram.GetGPUVirtualAddress() };
        gpu.run_and_wait(|list, _| {
            unsafe {
                list.CopyBufferRegion(&payload_vram, 0, &payload_up, 0, payload_bytes.len() as u64);
            }
            transition_buf(
                list,
                &payload_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
        });

        // 3. Map `xbox_va = 0x05_0000_0000 -> payload_gpu` (4096B) and prepare 2 descriptors:
        //    - Slot 0 -> scattered to `sv_heap` slot 7: 256B-aligned CBV at `xbox_va + 256` (256B)
        //    - Slot 1 -> scattered to `sv_heap` slot 8: PlacedBufferSRV at `xbox_va + 512` (256B)
        let mut pt = GpuPageTable::new();
        assert!(pt.map_region(0x0000_0005_0000_0000, payload_gpu, 4096, PT_FLAG_IN_PLACE));
        let slots = [
            XboxDescSlot::cbv(0x0000_0005_0000_0100, 256).with_dst_slot(7),
            XboxDescSlot::placed_buffer_srv(0x0000_0005_0000_0200, 256, false).with_dst_slot(8),
        ];
        let slots_bytes = unsafe {
            std::slice::from_raw_parts(slots.as_ptr().cast::<u8>(), slots.len() * size_of::<XboxDescSlot>())
        };
        let src_up = gpu.upload_bytes(slots_bytes);
        let l1_up = gpu.upload_bytes(pt.l1_bytes());
        let l2_up = gpu.upload_bytes(pt.l2_bytes());
        let params = RelocParams::build(&profile, 2, 0, 32, pt.l2.len() as u32, true, false, true);
        let params_bytes = unsafe {
            std::slice::from_raw_parts((&raw const params).cast::<u8>(), size_of::<RelocParams>())
        };
        let cbv_up = gpu.upload_bytes(params_bytes);
        let dummy_mask = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );

        // Compile a tiny consumer compute shader that binds `sv_heap` via DescriptorTable(CBV(b0), SRV(t0))
        // at slots 7 & 8 and copies the fetched 8 dwords to an output UAV buffer!
        const CONSUMER_HLSL: &str = r#"
#define RS "DescriptorTable(CBV(b0), SRV(t0)), UAV(u0)"
cbuffer TestCbv : register(b0) { uint4 cb_data; };
ByteAddressBuffer test_srv : register(t0);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    out_buf.Store4(0, cb_data);
    out_buf.Store4(16, test_srv.Load4(0));
}
"#;
        let consumer_bc = crate::host::compile(CONSUMER_HLSL, s!("main"), s!("cs_5_1"))
            .expect("consumer shader compile");
        let (consumer_root, consumer_pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = gpu.device.CreateRootSignature(0, &consumer_bc).expect("consumer root");
            let pso: ID3D12PipelineState = gpu
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: consumer_bc.as_ptr().cast(),
                        BytecodeLength: consumer_bc.len(),
                    },
                    ..Default::default()
                })
                .expect("consumer pso");
            (root, pso)
        };

        let out_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let out_rb = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        // Clear Debug Layer queue right before the direct-heap Root UAV test so we measure
        // its exact Debug Layer impact!
        let _ = gpu.drain_debug_messages();

        // Dispatch `CS_RelocateDescriptors` with `dst_main_gpu = sv_gpu` (DIRECTLY into `ID3D12DescriptorHeap`!),
        // emit a UAV barrier, then immediately bind `sv_heap` and run `consumer_pso` on slots 7 & 8!
        let (cbv_gpu, src_gpu, l1_gpu, l2_gpu, mask_gpu, out_gpu) = unsafe {
            (
                cbv_up.GetGPUVirtualAddress(),
                src_up.GetGPUVirtualAddress(),
                l1_up.GetGPUVirtualAddress(),
                l2_up.GetGPUVirtualAddress(),
                dummy_mask.GetGPUVirtualAddress(),
                out_vram.GetGPUVirtualAddress(),
            )
        };
        gpu.run_and_wait(|list, reloc_pipe| {
            unsafe {
                // Step A: GPU Compute Shader writes 32B hardware descriptors directly to `sv_heap` GPUVA!
                reloc_pipe.dispatch(list, 2, cbv_gpu, src_gpu, l1_gpu, l2_gpu, sv_gpu, sv_gpu, mask_gpu);
                // Step B: UAV barrier to flush GL2 / invalidate scalar K$ before consumer reads descriptor table!
                uav_barrier(list, None);
                // Step C: Bind `sv_heap` and execute consumer shader reading GPU-written CBV (slot 7) & SRV (slot 8)!
                list.SetDescriptorHeaps(&[Some(sv_heap.clone())]);
                list.SetComputeRootSignature(&consumer_root);
                list.SetPipelineState(&consumer_pso);
                list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: sv_gpu + 7 * 32 });
                list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.Dispatch(1, 1, 1);
            }
            transition_buf(
                list,
                &out_vram,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            unsafe {
                list.CopyBufferRegion(&out_rb, 0, &out_vram, 0, 32);
            }
        });

        let (dbg_errors, dbg_msgs) = gpu.drain_debug_messages();

        // Inspect CPU-mapped BAR memory at `sv_rec + 7*32` and `sv_rec + 8*32` AND readback consumer output!
        let mut slot7_bar = [0u8; 32];
        let mut slot8_bar = [0u8; 32];
        assert!(crate::host::read_into((sv_rec + 7 * 32) as *const u8, &mut slot7_bar));
        assert!(crate::host::read_into((sv_rec + 8 * 32) as *const u8, &mut slot8_bar));

        let (stride_hi, cbv_w3) = profile.cbv_flags.expect("cbv_flags");
        let exp_slot7 = make_amd_buffer_rec((payload_gpu + 256) | stride_hi, 256 / 16, cbv_w3);
        let exp_slot8 = make_amd_buffer_rec(payload_gpu + 512, 256, profile.raw_srv_flags);

        let mut consumer_out = [0u32; 8];
        unsafe {
            let mut ptr = std::ptr::null_mut();
            out_rb.Map(0, None, Some(&mut ptr)).expect("Map out_rb");
            std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), consumer_out.as_mut_ptr(), 8);
            out_rb.Unmap(0, None);
        }
        let expected_out = [
            0xDEAD_BEEFu32,
            0xCAFE_BABE,
            0x1337_C0DE,
            0x4242_7777,
            0xA1B2_C3D4,
            0x5566_7788,
            0x99AA_BBCC,
            0xDDEE_FF01,
        ];
        eprintln!(
            "LEAP2_DIRECT_HEAP_RESULT: slot7_bar_match={} slot8_bar_match={} consumer_match={} consumer_out={:08x?} debug_layer_active={} dbg_errors={}",
            slot7_bar == exp_slot7,
            slot8_bar == exp_slot8,
            consumer_out == expected_out,
            consumer_out,
            gpu.info_queue.is_some(),
            dbg_errors
        );
        for m in &dbg_msgs {
            eprintln!("LEAP2_DIRECT_HEAP_DEBUG_MSG: {m}");
        }
        assert_eq!(slot7_bar, exp_slot7, "GPU UAV write into sv_heap slot 7 must match expected CBV s#");
        assert_eq!(slot8_bar, exp_slot8, "GPU UAV write into sv_heap slot 8 must match expected Raw SRV s#");
        assert_eq!(
            consumer_out, expected_out,
            "Consumer shader must read exact magic payload via GPU-relocated descriptors in sv_heap!"
        );

        // 4. SAME-COMMAND-LIST IN-PLACE K$ INVALIDATION CHECK:
        //    Overwrite slot 7 (previously CBV @ +256 -> 0xDEADBEEF) with CBV @ +512 (-> 0xA1B2C3D4),
        //    and overwrite slot 8 (previously Raw SRV @ +512 -> 0xA1B2C3D4) with Raw SRV @ +256 (-> 0xDEADBEEF),
        //    all inside ONE command list separated ONLY by a UAV barrier, then verify the consumer shader
        //    sees the updated descriptors with ZERO stale RDNA2 K$/L2 cache reads!
        let slots_v2 = [
            XboxDescSlot::cbv(0x0000_0005_0000_0200, 256).with_dst_slot(7),
            XboxDescSlot::placed_buffer_srv(0x0000_0005_0000_0100, 256, false).with_dst_slot(8),
        ];
        let slots_v2_bytes = unsafe {
            std::slice::from_raw_parts(slots_v2.as_ptr().cast::<u8>(), slots_v2.len() * size_of::<XboxDescSlot>())
        };
        let src_v2_up = gpu.upload_bytes(slots_v2_bytes);
        let src_v2_gpu = unsafe { src_v2_up.GetGPUVirtualAddress() };

        // Also put a real 2D Texture SRV into slot 9 via CPU D3D12 API, then overwrite slot 9 with a
        // buffer SRV via GPU UAV to verify `sec_base` does not corrupt buffer reads!
        let mut tex2d: Option<ID3D12Resource> = None;
        unsafe {
            gpu.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 64,
                        Height: 64,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex2d,
                )
                .expect("tex2d create");
        }
        let tex2d = tex2d.expect("tex2d");
        unsafe {
            gpu.device.CreateShaderResourceView(
                &tex2d,
                None,
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: sv_cpu + 9 * 32 },
            );
        }
        let mut tex9_sec_before = [0u8; 32];
        assert!(crate::host::read_into((sv_sec + 9 * 32) as *const u8, &mut tex9_sec_before));
        let tex9_sec_nonzero = tex9_sec_before != [0u8; 32];

        let out_v2_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let out_v2_rb = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let out_v2_gpu = unsafe { out_v2_vram.GetGPUVirtualAddress() };

        gpu.run_and_wait(|list, reloc_pipe| {
            unsafe {
                // First populate slots 7 & 8 with v1 (+256 / +512) and read with consumer into out_vram (warms K$!).
                reloc_pipe.dispatch(list, 2, cbv_gpu, src_gpu, l1_gpu, l2_gpu, sv_gpu, sv_gpu, mask_gpu);
                uav_barrier(list, None);
                list.SetDescriptorHeaps(&[Some(sv_heap.clone())]);
                list.SetComputeRootSignature(&consumer_root);
                list.SetPipelineState(&consumer_pso);
                list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: sv_gpu + 7 * 32 });
                list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.Dispatch(1, 1, 1);
                uav_barrier(list, None);

                // Now overwrite SAME slots 7 & 8 with v2 (+512 / +256) in the SAME command list!
                reloc_pipe.dispatch(list, 2, cbv_gpu, src_v2_gpu, l1_gpu, l2_gpu, sv_gpu, sv_gpu, mask_gpu);
                uav_barrier(list, None);
                list.SetDescriptorHeaps(&[Some(sv_heap.clone())]);
                list.SetComputeRootSignature(&consumer_root);
                list.SetPipelineState(&consumer_pso);
                list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: sv_gpu + 7 * 32 });
                list.SetComputeRootUnorderedAccessView(1, out_v2_gpu);
                list.Dispatch(1, 1, 1);
            }
            transition_buf(
                list,
                &out_v2_vram,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            unsafe {
                list.CopyBufferRegion(&out_v2_rb, 0, &out_v2_vram, 0, 32);
            }
        });

        let mut consumer_v2_out = [0u32; 8];
        unsafe {
            let mut ptr = std::ptr::null_mut();
            out_v2_rb.Map(0, None, Some(&mut ptr)).expect("Map out_v2_rb");
            std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), consumer_v2_out.as_mut_ptr(), 8);
            out_v2_rb.Unmap(0, None);
        }
        let expected_v2_out = [
            0xA1B2_C3D4u32,
            0x5566_7788,
            0x99AA_BBCC,
            0xDDEE_FF01,
            0xDEAD_BEEF,
            0xCAFE_BABE,
            0x1337_C0DE,
            0x4242_7777,
        ];
        eprintln!(
            "LEAP2_DIRECT_HEAP_K_CACHE_COHERENCY: same_cmdlist_reuse_match={} tex9_sec_nonzero={} v2_out={:08x?}",
            consumer_v2_out == expected_v2_out,
            tex9_sec_nonzero,
            consumer_v2_out
        );
        assert_eq!(
            consumer_v2_out, expected_v2_out,
            "RDNA2 K$ must observe in-place GPU descriptor updates in the same command list after UAV barrier!"
        );

        // 5. LARGE 100,000-SLOT SHADER-VISIBLE HEAP DIRECT BENCHMARK (50,000 main + 50,000 twin):
        //    Measure exact GPU timestamp when writing 50,000 main + 50,000 twin descriptors DIRECTLY
        //    into a real 100,000-slot `ID3D12DescriptorHeap` via `RELOC_FLAG_TWIN_IN_MAIN`!
        const BIG_COUNT: usize = 50_000;
        let big_heap: ID3D12DescriptorHeap = unsafe {
            gpu.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: (BIG_COUNT * 2) as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("100k sv_heap")
        };
        let big_cpu = unsafe { big_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let big_gpu = unsafe { big_heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let (big_rec, big_sec) = probe_amd_linear_bases(big_cpu, 32, &[0, 1, 49_999, 50_000, 99_999])
            .expect("100k sv_heap linear bases");
        let sec_stride = big_sec.wrapping_sub(big_rec);

        let mut big_slots = Vec::with_capacity(BIG_COUNT);
        for i in 0..BIG_COUNT {
            let off = ((i as u64) & 7) * 256;
            if (i & 1) == 0 {
                big_slots.push(XboxDescSlot::cbv(0x0000_0005_0000_0000 + off, 256));
            } else {
                big_slots.push(XboxDescSlot::placed_buffer_srv(0x0000_0005_0000_0000 + off, 512, false));
            }
        }
        let big_src_bytes = unsafe {
            std::slice::from_raw_parts(big_slots.as_ptr().cast::<u8>(), big_slots.len() * size_of::<XboxDescSlot>())
        };
        let big_src_up = gpu.upload_bytes(big_src_bytes);
        let big_src_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            big_src_bytes.len() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let big_l1_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            pt.l1_bytes().len() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let big_l2_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            pt.l2_bytes().len() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        gpu.run_and_wait(|list, _| {
            unsafe {
                list.CopyBufferRegion(&big_src_vram, 0, &big_src_up, 0, big_src_bytes.len() as u64);
                list.CopyBufferRegion(&big_l1_vram, 0, &l1_up, 0, pt.l1_bytes().len() as u64);
                list.CopyBufferRegion(&big_l2_vram, 0, &l2_up, 0, pt.l2_bytes().len() as u64);
            }
            transition_buf(
                list,
                &big_src_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            transition_buf(
                list,
                &big_l1_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            transition_buf(
                list,
                &big_l2_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
        });

        let big_params = RelocParams::build(
            &profile,
            BIG_COUNT as u32,
            0,
            BIG_COUNT as u32,
            pt.l2.len() as u32,
            false,
            true,
            true, // RELOC_FLAG_TWIN_IN_MAIN: writes main to [0..50k) and twin to [50k..100k) inside `big_heap`!
        );
        let big_params_bytes = unsafe {
            std::slice::from_raw_parts((&raw const big_params).cast::<u8>(), size_of::<RelocParams>())
        };
        let big_cbv_up = gpu.upload_bytes(big_params_bytes);
        let big_mask = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            ((BIG_COUNT.div_ceil(32)) * 4) as u64,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );

        let mut qheap: Option<ID3D12QueryHeap> = None;
        const RUNS: usize = 20;
        const WARM: usize = 4;
        unsafe {
            gpu.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: (RUNS * 2) as u32,
                        NodeMask: 0,
                    },
                    &mut qheap,
                )
                .expect("big qheap");
        }
        let qheap = qheap.expect("big qheap");
        let ts_rb = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            (RUNS * 2 * 8) as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let ts_freq = unsafe { gpu.queue.GetTimestampFrequency() }.expect("freq");
        let (b_cbv, b_src, b_l1, b_l2, b_mask) = unsafe {
            (
                big_cbv_up.GetGPUVirtualAddress(),
                big_src_vram.GetGPUVirtualAddress(),
                big_l1_vram.GetGPUVirtualAddress(),
                big_l2_vram.GetGPUVirtualAddress(),
                big_mask.GetGPUVirtualAddress(),
            )
        };
        gpu.run_and_wait(|list, reloc_pipe| {
            for r in 0..RUNS {
                let q0 = (r * 2) as u32;
                unsafe {
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0);
                    reloc_pipe.dispatch(list, BIG_COUNT as u32, b_cbv, b_src, b_l1, b_l2, big_gpu, big_gpu, b_mask);
                    uav_barrier(list, None);
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);
                }
            }
            unsafe {
                list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, (RUNS * 2) as u32, &ts_rb, 0);
            }
        });

        let mut times_us = Vec::with_capacity(RUNS - WARM);
        unsafe {
            let mut ptr = std::ptr::null_mut();
            ts_rb.Map(0, None, Some(&mut ptr)).expect("map ts_rb");
            let ticks = std::slice::from_raw_parts(ptr.cast::<u64>(), RUNS * 2);
            for r in WARM..RUNS {
                let dt = ticks[r * 2 + 1].saturating_sub(ticks[r * 2]);
                times_us.push((dt as f64) * 1_000_000.0 / (ts_freq as f64));
            }
            ts_rb.Unmap(0, None);
        }
        times_us.sort_by(|a, b| a.total_cmp(b));
        let med_us = times_us[times_us.len() / 2];

        // Spot-check first, middle, and last slots in live `big_rec` GPU-BAR (both main and twin)!
        let mut bar_slot = [0u8; 32];
        for check_i in [0usize, 1, 24_999, 25_000, 49_998, 49_999] {
            let off = ((check_i as u64) & 7) * 256;
            let pc_va = payload_gpu + off;
            assert!(crate::host::read_into((big_rec + check_i * 32) as *const u8, &mut bar_slot));
            let exp_main = if (check_i & 1) == 0 {
                make_amd_buffer_rec(pc_va | stride_hi, 256 / 16, cbv_w3)
            } else {
                make_amd_buffer_rec(pc_va, 512, profile.raw_srv_flags)
            };
            assert_eq!(bar_slot, exp_main, "100k heap direct main slot {check_i} mismatch");

            assert!(crate::host::read_into((big_rec + (BIG_COUNT + check_i) * 32) as *const u8, &mut bar_slot));
            let exp_twin = make_amd_buffer_rec(pc_va, if (check_i & 1) == 0 { 256 } else { 512 }, profile.raw_srv_flags);
            assert_eq!(bar_slot, exp_twin, "100k heap direct twin slot {check_i} mismatch");
        }
        eprintln!(
            "LEAP2_DIRECT_HEAP_50K_TWIN_IN_MAIN: 100k-slot ID3D12DescriptorHeap (sec_stride={sec_stride:#x}) | med={med_us:.2}us ({:.4}ms) | main+twin BAR spot-checks=100% EXACT!",
            med_us / 1000.0
        );
        assert!(med_us < 200.0, "direct-to-heap 50k dual main+twin must be < 200us, got {med_us:.2}us");
    }

    #[test]
    fn page_table_incremental_dirty_tracking() {
        let mut pt = GpuPageTable::new();
        let mut l1_runs = Vec::new();
        let mut l2_blocks = Vec::new();

        // First drain uploads full L1 directory + initial block 0.
        assert!(pt.is_dirty());
        assert!(pt.drain_dirty(&mut l1_runs, &mut l2_blocks));
        assert_eq!(l1_runs, vec![(0, L1_ENTRIES as u32)]);
        assert_eq!(l2_blocks, vec![0]);
        assert!(!pt.is_dirty());
        assert!(!pt.drain_dirty(&mut l1_runs, &mut l2_blocks));

        // Map 8 MiB spanning 2 adjacent L1 entries -> 1 contiguous L1 run of length 2 + 2 L2 blocks.
        assert!(pt.map_region(0x0000_0005_0000_0000, 0x0000_0010_0000_0000, 8 * 1024 * 1024, PT_FLAG_IN_PLACE));
        assert!(pt.drain_dirty(&mut l1_runs, &mut l2_blocks));
        let l1_base = (0x0000_0005_0000_0000u64 >> L1_SHIFT) as u32;
        assert_eq!(l1_runs, vec![(l1_base, 2)]);
        assert_eq!(l2_blocks, vec![1, 2]);
        assert!(!pt.is_dirty());

        // Idempotent re-map of identical bytes -> 0 dirty blocks!
        assert!(pt.map_region(0x0000_0005_0000_0000, 0x0000_0010_0000_0000, 8 * 1024 * 1024, PT_FLAG_IN_PLACE));
        assert!(!pt.is_dirty());

        // Overwrite first 64 KiB page -> 0 L1 dwords dirty, only block 1 dirty!
        assert!(pt.map_region(0x0000_0005_0000_0000, 0x0000_0020_0000_0000, 64 * 1024, PT_FLAG_IN_PLACE));
        assert!(pt.drain_dirty(&mut l1_runs, &mut l2_blocks));
        assert!(l1_runs.is_empty());
        assert_eq!(l2_blocks, vec![1]);

        // Unmap second 4 MiB half -> 0 L1 dwords dirty, only block 2 dirty!
        pt.unmap_region(0x0000_0005_0040_0000, 4 * 1024 * 1024);
        assert!(pt.drain_dirty(&mut l1_runs, &mut l2_blocks));
        assert!(l1_runs.is_empty());
        assert_eq!(l2_blocks, vec![2]);
        assert_eq!(pt.lookup(0x0000_0005_0040_0000), None);
    }

    /// Live RX 6800 end-to-end test for production `GpuRelocEngine`:
    /// exercises 2 simulated frames with dirty incremental PT updates, parallel multi-threaded
    /// lock-free `RelocBatchRing::enqueue`, direct Root UAV `record_prelude` into a live
    /// shader-visible `ID3D12DescriptorHeap`, consumer compute shader magic verification,
    /// `RELOC_FLAG_TWIN_IN_MAIN` twin verification, and empty-frame 0-GPU-work fast path.
    #[test]
    fn gpu_reloc_engine_two_frame_multithread_direct_heap_on_rx6800() {
        let mut gpu = TestGpu::open_hw(false).expect("live hardware D3D12 GPU required (AMD RX 6800)");
        let profile = probe_amd_driver_profile(&gpu.device)
            .expect("live AMD RDNA2 amdxc64 descriptor layout probe must succeed on RX 6800");
        let engine = GpuRelocEngine::new(&gpu.device, profile)
            .expect("GpuRelocEngine::new must succeed on RX 6800");

        // Verify VRAM PT footprint (~4.06 MiB for 16 GiB arenas: 64 KiB L1 + 4 MiB L2).
        assert_eq!(engine.vram_pt_bytes(), 65_536 + 4 * 1024 * 1024);

        // Create live shader-visible descriptor heap (256 slots: main [0..128), twins [128..256)).
        let sv_heap: ID3D12DescriptorHeap = unsafe {
            gpu.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 256,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("sv_heap")
        };
        let sv_cpu = unsafe { sv_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let sv_gpu = unsafe { sv_heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let (sv_rec, _) = probe_amd_linear_bases(sv_cpu, 32, &[0, 10, 11, 138, 139, 255])
            .expect("sv_heap linear bases");

        // Empty prelude must return 0 and emit 0 GPU work / 0 dispatches.
        gpu.run_and_wait(|list, _| {
            assert_eq!(engine.record_prelude(list, sv_gpu, 128, false, true), 0);
        });
        assert_eq!(engine.stats(), (0, 0));

        // Create two distinct VRAM data buffers with distinct magic payloads at +256 and +512.
        let mut data_a = vec![0u32; 256];
        data_a[64..68].copy_from_slice(&[0x1111_AAAA, 0x2222_BBBB, 0x3333_CCCC, 0x4444_DDDD]);
        data_a[128..132].copy_from_slice(&[0x5555_EEEE, 0x6666_FFFF, 0x7777_0001, 0x8888_0002]);
        let mut data_b = vec![0u32; 256];
        data_b[64..68].copy_from_slice(&[0xDEAD_BEEF, 0xCAFE_BABE, 0x1337_C0DE, 0x4242_7777]);
        data_b[128..132].copy_from_slice(&[0xA1B2_C3D4, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF01]);

        let up_a = gpu.upload_bytes(unsafe {
            std::slice::from_raw_parts(data_a.as_ptr().cast::<u8>(), data_a.len() * 4)
        });
        let up_b = gpu.upload_bytes(unsafe {
            std::slice::from_raw_parts(data_b.as_ptr().cast::<u8>(), data_b.len() * 4)
        });
        let buf_a = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            65_536,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let buf_b = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            65_536,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (buf_a_gpu, buf_b_gpu) = unsafe { (buf_a.GetGPUVirtualAddress(), buf_b.GetGPUVirtualAddress()) };
        gpu.run_and_wait(|list, _| {
            unsafe {
                list.CopyBufferRegion(&buf_a, 0, &up_a, 0, (data_a.len() * 4) as u64);
                list.CopyBufferRegion(&buf_b, 0, &up_b, 0, (data_b.len() * 4) as u64);
            }
            transition_buf(list, &buf_a, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ);
            transition_buf(list, &buf_b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ);
        });

        // Consumer compute shader reading CBV(b0) at slot 10 and ByteAddressBuffer(t0) at slot 11.
        const CONSUMER_HLSL: &str = r#"
#define RS "DescriptorTable(CBV(b0), SRV(t0)), UAV(u0)"
cbuffer TestCbv : register(b0) { uint4 cb_data; };
ByteAddressBuffer test_srv : register(t0);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    out_buf.Store4(0, cb_data);
    out_buf.Store4(16, test_srv.Load4(0));
}
"#;
        let bc = crate::host::compile(CONSUMER_HLSL, s!("main"), s!("cs_5_1")).expect("consumer compile");
        let (consumer_root, consumer_pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = gpu.device.CreateRootSignature(0, &bc).expect("consumer root");
            let pso: ID3D12PipelineState = gpu
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bc.as_ptr().cast(),
                        BytecodeLength: bc.len(),
                    },
                    ..Default::default()
                })
                .expect("consumer pso");
            (root, pso)
        };
        let out_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let out_rb = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let out_gpu = unsafe { out_vram.GetGPUVirtualAddress() };

        // ==================== FRAME 1 ====================
        // Map Xbox VA `0x05_0000_0000 -> buf_a_gpu` (64 KiB).
        assert!(engine.map_region(0x0000_0005_0000_0000, buf_a_gpu, 65_536, PT_FLAG_IN_PLACE));

        // 4 parallel recording threads lock-free enqueue 64 descriptors (16 each) into Frame 1 ring!
        std::thread::scope(|s| {
            for t in 0..4u32 {
                let eng = &engine;
                s.spawn(move || {
                    for k in 0..16u32 {
                        let dst = t * 16 + k;
                        let slot = if dst == 10 {
                            XboxDescSlot::cbv(0x0000_0005_0000_0100, 256).with_dst_slot(10)
                        } else if dst == 11 {
                            XboxDescSlot::placed_buffer_srv(0x0000_0005_0000_0200, 256, false).with_dst_slot(11)
                        } else if (dst & 1) == 0 {
                            XboxDescSlot::cbv(0x0000_0005_0000_0100, 256).with_dst_slot(dst)
                        } else {
                            XboxDescSlot::placed_buffer_srv(0x0000_0005_0000_0200, 256, false).with_dst_slot(dst)
                        };
                        assert!(eng.enqueue(slot).is_some());
                    }
                });
            }
        });
        assert_eq!(engine.pending_count(), 64);

        // Record Frame 1 prelude (`native_cbv_256=true, emit_twins=false`) + consumer shader!
        gpu.run_and_wait(|list, _| {
            let relocated = engine.record_prelude(list, sv_gpu, 128, false, true);
            assert_eq!(relocated, 64);
            unsafe {
                list.SetDescriptorHeaps(&[Some(sv_heap.clone())]);
                list.SetComputeRootSignature(&consumer_root);
                list.SetPipelineState(&consumer_pso);
                list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: sv_gpu + 10 * 32 });
                list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.Dispatch(1, 1, 1);
            }
            transition_buf(list, &out_vram, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            unsafe { list.CopyBufferRegion(&out_rb, 0, &out_vram, 0, 32) };
            transition_buf(list, &out_vram, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        });
        assert_eq!(engine.pending_count(), 0);
        let f1_pt_counts = engine.pt_dirty_upload_counts();
        assert_eq!(f1_pt_counts.0, L1_ENTRIES as u64, "Frame 1 initial upload initializes full L1");
        assert_eq!(f1_pt_counts.1, 2, "Frame 1 uploads only dummy block 0 + newly mapped block 1");

        let mut got_f1 = [0u32; 8];
        unsafe {
            let mut ptr = std::ptr::null_mut();
            out_rb.Map(0, None, Some(&mut ptr)).expect("Map out_rb f1");
            std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), got_f1.as_mut_ptr(), 8);
            out_rb.Unmap(0, None);
        }
        assert_eq!(
            got_f1,
            [
                0x1111_AAAA, 0x2222_BBBB, 0x3333_CCCC, 0x4444_DDDD,
                0x5555_EEEE, 0x6666_FFFF, 0x7777_0001, 0x8888_0002,
            ],
            "Frame 1 consumer shader must read exact buf_a magic values"
        );

        // ==================== FRAME 2 ====================
        // Incremental dirty PT update:
        // - Unmap + remap `0x05_0000_0000 -> buf_b_gpu` (0 dirty L1 dwords, 1 dirty L2 block!)
        // - Map brand-new `0x06_0000_0000 -> buf_a_gpu` (1 dirty L1 dword, 1 dirty L2 block!)
        engine.unmap_region(0x0000_0005_0000_0000, 65_536);
        assert!(engine.map_region(0x0000_0005_0000_0000, buf_b_gpu, 65_536, PT_FLAG_IN_PLACE));
        assert!(engine.map_region(0x0000_0006_0000_0000, buf_a_gpu, 65_536, PT_FLAG_IN_PLACE));

        // 4 parallel threads lock-free enqueue 64 descriptors overwriting the SAME slots 10 & 11:
        //   slot 10 = CBV @ 0x05_0000_0100 (now remapped to buf_b +256 -> DEADBEEF...)
        //   slot 11 = Raw SRV @ 0x06_0000_0200 (newly mapped to buf_a +512 -> 5555EEEE...)
        std::thread::scope(|s| {
            for t in 0..4u32 {
                let eng = &engine;
                s.spawn(move || {
                    for k in 0..16u32 {
                        let dst = t * 16 + k;
                        let slot = if dst == 10 {
                            XboxDescSlot::cbv(0x0000_0005_0000_0100, 256).with_dst_slot(10)
                        } else if dst == 11 {
                            XboxDescSlot::placed_buffer_srv(0x0000_0006_0000_0200, 256, false).with_dst_slot(11)
                        } else {
                            XboxDescSlot::placed_buffer_srv(0x0000_0005_0000_0200, 256, false).with_dst_slot(dst)
                        };
                        assert!(eng.enqueue(slot).is_some());
                    }
                });
            }
        });
        assert_eq!(engine.pending_count(), 64);

        // Record Frame 2 prelude (`emit_twins=true, native_cbv_256=false`) + consumer shader!
        gpu.run_and_wait(|list, _| {
            let relocated = engine.record_prelude(list, sv_gpu, 128, true, false);
            assert_eq!(relocated, 64);
            unsafe {
                list.SetDescriptorHeaps(&[Some(sv_heap.clone())]);
                list.SetComputeRootSignature(&consumer_root);
                list.SetPipelineState(&consumer_pso);
                list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: sv_gpu + 10 * 32 });
                list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.Dispatch(1, 1, 1);
            }
            transition_buf(list, &out_vram, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            unsafe { list.CopyBufferRegion(&out_rb, 0, &out_vram, 0, 32) };
            transition_buf(list, &out_vram, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        });

        let f2_pt_counts = engine.pt_dirty_upload_counts();
        assert_eq!(
            f2_pt_counts.0 - f1_pt_counts.0,
            1,
            "Frame 2 incremental upload must copy ONLY 1 newly dirty L1 dword"
        );
        assert_eq!(
            f2_pt_counts.1 - f1_pt_counts.1,
            2,
            "Frame 2 incremental upload must copy ONLY 2 dirty 1 KiB L2 blocks"
        );

        let mut got_f2 = [0u32; 8];
        unsafe {
            let mut ptr = std::ptr::null_mut();
            out_rb.Map(0, None, Some(&mut ptr)).expect("Map out_rb f2");
            std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), got_f2.as_mut_ptr(), 8);
            out_rb.Unmap(0, None);
        }
        assert_eq!(
            got_f2,
            [
                0xDEAD_BEEF, 0xCAFE_BABE, 0x1337_C0DE, 0x4242_7777,
                0x5555_EEEE, 0x6666_FFFF, 0x7777_0001, 0x8888_0002,
            ],
            "Frame 2 consumer shader must see remapped buf_b CBV + new buf_a SRV with 0 stale K$ reads"
        );

        // Verify `RELOC_FLAG_TWIN_IN_MAIN` wrote exact raw twin descriptors at slots `128 + 10` & `128 + 11`!
        let mut twin10 = [0u8; 32];
        let mut twin11 = [0u8; 32];
        assert!(crate::host::read_into((sv_rec + (128 + 10) * 32) as *const u8, &mut twin10));
        assert!(crate::host::read_into((sv_rec + (128 + 11) * 32) as *const u8, &mut twin11));
        assert_eq!(twin10, make_amd_buffer_rec(buf_b_gpu + 256, 256, profile.raw_srv_flags));
        assert_eq!(twin11, make_amd_buffer_rec(buf_a_gpu + 512, 256, profile.raw_srv_flags));

        // ==================== FRAME 3 (CLEAN PT) ====================
        // Enqueue 2 slots without touching PT -> 0 dirty PT bytes copied!
        assert!(engine
            .enqueue_batch(&[
                XboxDescSlot::cbv(0x0000_0005_0000_0200, 256).with_dst_slot(10),
                XboxDescSlot::placed_buffer_srv(0x0000_0005_0000_0100, 256, false).with_dst_slot(11),
            ])
            .is_some());
        gpu.run_and_wait(|list, _| {
            assert_eq!(engine.record_prelude(list, sv_gpu, 128, false, true), 2);
            unsafe {
                list.SetDescriptorHeaps(&[Some(sv_heap.clone())]);
                list.SetComputeRootSignature(&consumer_root);
                list.SetPipelineState(&consumer_pso);
                list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: sv_gpu + 10 * 32 });
                list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.Dispatch(1, 1, 1);
            }
            transition_buf(list, &out_vram, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            unsafe { list.CopyBufferRegion(&out_rb, 0, &out_vram, 0, 32) };
            transition_buf(list, &out_vram, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        });
        assert_eq!(
            engine.pt_dirty_upload_counts(),
            f2_pt_counts,
            "Clean PT frame must upload 0 L1 dwords and 0 L2 blocks"
        );
        let mut got_f3 = [0u32; 8];
        unsafe {
            let mut ptr = std::ptr::null_mut();
            out_rb.Map(0, None, Some(&mut ptr)).expect("Map out_rb f3");
            std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), got_f3.as_mut_ptr(), 8);
            out_rb.Unmap(0, None);
        }
        assert_eq!(
            got_f3,
            [
                0xA1B2_C3D4, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF01,
                0xDEAD_BEEF, 0xCAFE_BABE, 0x1337_C0DE, 0x4242_7777,
            ],
            "Frame 3 clean-PT dispatch must read exact swapped buf_b payloads"
        );
        assert_eq!(engine.stats(), (130, 3));
        eprintln!(
            "LEAP2_ENGINE_LIVE_OK: 3 frames (64+64+2=130 slots, 3 dispatches, 4-thread lock-free ring, incremental PT delta=+1 L1 dw / +2 L2 blks, clean frame=0 PT copies, twin+consumer=100% EXACT)"
        );
    }

    /// Live RX 6800 stress test exercising **32 consecutive rapid flight dispatches**
    /// (`32 × 8,192 = 262,144` slots = full 8 MiB ring wrap!) with overlapping in-flight
    /// submissions and partial fence reclamation (flights `0..24` submitted back-to-back,
    /// partial `reclaim(8)` while `8..23` remain in flight, then flights `24..32` wrapping
    /// cleanly to slot 0 without overwriting any in-flight GPU input slots or CBVs).
    /// Verifies 0 overwrites, 0 byte diffs on live main+twin BAR descriptors, and exact
    /// consumer compute shader reads across all 32 flights.
    #[test]
    fn gpu_reloc_engine_32_rapid_flights_fence_reclaim_on_rx6800() {
        const NUM_FLIGHTS: usize = 32;
        const SLOTS_PER_FLIGHT: usize = 8_192; // 24 * 8192 = 196,608 == RELOC_RING_WRAP_THRESHOLD!
        const HEAP_MAIN_SLOTS: u32 = 256;
        const TWIN_BASE: u32 = HEAP_MAIN_SLOTS;

        let mut gpu = TestGpu::open_hw(false).expect("live hardware D3D12 GPU required (AMD RX 6800)");
        let profile = probe_amd_driver_profile(&gpu.device)
            .expect("live AMD RDNA2 amdxc64 descriptor layout probe must succeed on RX 6800");
        let engine = GpuRelocEngine::new(&gpu.device, profile)
            .expect("GpuRelocEngine::new must succeed on RX 6800");

        let sv_heap: ID3D12DescriptorHeap = unsafe {
            gpu.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: HEAP_MAIN_SLOTS * 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("sv_heap")
        };
        let sv_cpu = unsafe { sv_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let sv_gpu = unsafe { sv_heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let (sv_rec, _) = probe_amd_linear_bases(sv_cpu, 32, &[0, 63, 255, 256, 319, 511])
            .expect("sv_heap linear bases");

        // Prepare 64 KiB VRAM payload with unique 256B CBV + 256B SRV magic per flight `f in 0..32`:
        //   CBV(f) at offset `f * 512`
        //   SRV(f) at offset `f * 512 + 256`
        let mut payload = vec![0u32; 65_536 / 4];
        for f in 0..NUM_FLIGHTS {
            let cbv_base = (f * 512) / 4;
            let srv_base = (f * 512 + 256) / 4;
            let fu = f as u32;
            payload[cbv_base..cbv_base + 4].copy_from_slice(&[
                0xC000_0000 | fu,
                0xC111_0000 | (fu * 7),
                0xC222_0000 | (fu ^ 0x5A),
                0xC333_0000 | (fu + 0x100),
            ]);
            payload[srv_base..srv_base + 4].copy_from_slice(&[
                0x5000_0000 | fu,
                0x5111_0000 | (fu * 13),
                0x5222_0000 | (fu ^ 0xA5),
                0x5333_0000 | (fu + 0x200),
            ]);
        }
        let payload_up = gpu.upload_bytes(unsafe {
            std::slice::from_raw_parts(payload.as_ptr().cast::<u8>(), payload.len() * 4)
        });
        let payload_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            65_536,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let payload_gpu = unsafe { payload_vram.GetGPUVirtualAddress() };
        gpu.run_and_wait(|list, _| {
            unsafe { list.CopyBufferRegion(&payload_vram, 0, &payload_up, 0, 65_536) };
            transition_buf(
                list,
                &payload_vram,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
        });

        const XBOX_BASE: u64 = 0x0000_0007_0000_0000;
        assert!(engine.map_region(XBOX_BASE, payload_gpu, 65_536, PT_FLAG_IN_PLACE));

        // Consumer shader reading CBV(b0) + Raw SRV(t0) from flight `f`'s descriptor table
        // and writing 8 u32s into `out_buf` at byte offset `flight_idx * 32`.
        const FLIGHT_CONSUMER_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b1), DescriptorTable(CBV(b0), SRV(t0)), UAV(u0)"
cbuffer FlightId : register(b1) { uint flight_idx; };
cbuffer TestCbv : register(b0) { uint4 cb_data; };
ByteAddressBuffer test_srv : register(t0);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint off = flight_idx * 32u;
    out_buf.Store4(off, cb_data);
    out_buf.Store4(off + 16u, test_srv.Load4(0));
}
"#;
        let bc = crate::host::compile(FLIGHT_CONSUMER_HLSL, s!("main"), s!("cs_5_1"))
            .expect("flight consumer compile");
        let (consumer_root, consumer_pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = gpu.device.CreateRootSignature(0, &bc).expect("root");
            let pso: ID3D12PipelineState = gpu
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bc.as_ptr().cast(),
                        BytecodeLength: bc.len(),
                    },
                    ..Default::default()
                })
                .expect("pso");
            (root, pso)
        };

        let out_bytes = (NUM_FLIGHTS * 32) as u64;
        let out_vram = gpu.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            out_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let out_rb = gpu.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            out_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let out_gpu = unsafe { out_vram.GetGPUVirtualAddress() };

        // Allocate 32 independent command allocators + lists so flights overlap genuinely on RX 6800!
        let mut allocs = Vec::with_capacity(NUM_FLIGHTS);
        let mut lists = Vec::with_capacity(NUM_FLIGHTS);
        for _ in 0..NUM_FLIGHTS {
            unsafe {
                let a: ID3D12CommandAllocator = gpu
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("flight alloc");
                let l: ID3D12GraphicsCommandList = gpu
                    .device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None)
                    .expect("flight list");
                l.Close().expect("close");
                allocs.push(a);
                lists.push(l);
            }
        }

        let mut flight_fences = [0u64; NUM_FLIGHTS];
        let mut batch_buf = Vec::with_capacity(SLOTS_PER_FLIGHT);
        let submit_flight = |f: usize, gpu: &mut TestGpu, batch_buf: &mut Vec<XboxDescSlot>| -> u64 {
            batch_buf.clear();
            let cbv_slot = (f * 2) as u32;
            let srv_slot = (f * 2 + 1) as u32;
            let cbv_va = XBOX_BASE + (f as u64) * 512;
            let srv_va = XBOX_BASE + (f as u64) * 512 + 256;
            // Fill 8,190 scratch slots targeting scratch bank [128..256) + the 2 verified flight slots!
            for k in 0..(SLOTS_PER_FLIGHT - 2) {
                let dst = 128 + (k as u32 & 127);
                batch_buf.push(XboxDescSlot::placed_buffer_srv(srv_va, 256, false).with_dst_slot(dst));
            }
            batch_buf.push(XboxDescSlot::cbv(cbv_va, 256).with_dst_slot(cbv_slot));
            batch_buf.push(XboxDescSlot::placed_buffer_srv(srv_va, 256, false).with_dst_slot(srv_slot));
            assert!(
                engine.enqueue_batch(batch_buf).is_some(),
                "flight {f} enqueue_batch must succeed inside fence-gated 8 MiB ring"
            );

            unsafe {
                lists[f].Reset(&allocs[f], None).expect("reset flight list");
                let relocated = engine.record_prelude(&lists[f], sv_gpu, TWIN_BASE, true, false);
                assert_eq!(relocated, SLOTS_PER_FLIGHT as u32);
                lists[f].SetDescriptorHeaps(&[Some(sv_heap.clone())]);
                lists[f].SetComputeRootSignature(&consumer_root);
                lists[f].SetPipelineState(&consumer_pso);
                lists[f].SetComputeRoot32BitConstant(0, f as u32, 0);
                lists[f].SetComputeRootDescriptorTable(
                    1,
                    D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: sv_gpu + u64::from(cbv_slot) * 32,
                    },
                );
                lists[f].SetComputeRootUnorderedAccessView(2, out_gpu);
                lists[f].Dispatch(1, 1, 1);
                lists[f].Close().expect("close flight list");
                let cmd: ID3D12CommandList = lists[f].cast().expect("cast");
                gpu.queue.ExecuteCommandLists(&[Some(cmd)]);
                gpu.submitted += 1;
                gpu.queue.Signal(&gpu.fence, gpu.submitted).expect("signal");
            }
            engine.commit_flight(gpu.submitted);
            gpu.submitted
        };

        // Wave 1: submit 24 rapid flights back-to-back WITHOUT waiting (filling 196,608 slots == wrap threshold!).
        for f in 0..24 {
            flight_fences[f] = submit_flight(f, &mut gpu, &mut batch_buf);
        }
        assert_eq!(engine.in_flight_dispatches(), 24);
        assert_eq!(engine.ring_cursor_pos(), 196_608);

        // Wait ONLY for flight 7 (first 8 flights = 65,536 slots) so flights 8..23 remain tracked in flight,
        // then reclaim(flight_fences[7]) — must wrap cursor cleanly back to 0 with limit = 65,536!
        unsafe {
            gpu.fence
                .SetEventOnCompletion(flight_fences[7], gpu.event)
                .expect("wait wave1 partial");
            WaitForSingleObject(gpu.event, INFINITE);
        }
        engine.reclaim(flight_fences[7]);
        assert_eq!(engine.in_flight_dispatches(), 16);
        assert_eq!(engine.ring_cursor_pos(), 0, "ring must wrap cleanly to 0 after partial fence reclaim");

        // Wave 2: submit flights 24..32 (8 × 8,192 = 65,536 slots) right up to oldest_start = 65,536!
        for f in 24..NUM_FLIGHTS {
            flight_fences[f] = submit_flight(f, &mut gpu, &mut batch_buf);
        }
        assert_eq!(engine.in_flight_dispatches(), 24);

        // Wait for all 32 flights and copy out_vram -> out_rb.
        gpu.run_and_wait(|list, _| {
            transition_buf(
                list,
                &out_vram,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            unsafe { list.CopyBufferRegion(&out_rb, 0, &out_vram, 0, out_bytes) };
        });
        engine.reclaim(flight_fences[NUM_FLIGHTS - 1]);
        assert_eq!(engine.in_flight_dispatches(), 0);
        assert_eq!(engine.ring_cursor_pos(), 0);
        assert_eq!(engine.stats(), ((NUM_FLIGHTS * SLOTS_PER_FLIGHT) as u64, NUM_FLIGHTS as u64));

        // Verify ALL 32 flights' consumer shader readback (0 overwrites, 0 byte diffs)!
        let mut got = vec![0u32; NUM_FLIGHTS * 8];
        unsafe {
            let mut ptr = std::ptr::null_mut();
            out_rb.Map(0, None, Some(&mut ptr)).expect("map out_rb");
            std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), got.as_mut_ptr(), got.len());
            out_rb.Unmap(0, None);
        }
        for f in 0..NUM_FLIGHTS {
            let fu = f as u32;
            let expected = [
                0xC000_0000 | fu,
                0xC111_0000 | (fu * 7),
                0xC222_0000 | (fu ^ 0x5A),
                0xC333_0000 | (fu + 0x100),
                0x5000_0000 | fu,
                0x5111_0000 | (fu * 13),
                0x5222_0000 | (fu ^ 0xA5),
                0x5333_0000 | (fu + 0x200),
            ];
            assert_eq!(
                &got[f * 8..f * 8 + 8],
                &expected,
                "flight {f} consumer shader output mismatch (ring overwrite or K$ hazard)"
            );
        }

        // Verify live GPU-BAR main + twin descriptors for all 32 flights (0 byte diffs)!
        let (stride_hi, cbv_w3) = profile.cbv_flags.expect("AMD CBV flags required");
        let mut bar_rec = [0u8; 32];
        for f in 0..NUM_FLIGHTS {
            let cbv_slot = f * 2;
            let srv_slot = f * 2 + 1;
            let cbv_gpu = payload_gpu + (f as u64) * 512;
            let srv_gpu = payload_gpu + (f as u64) * 512 + 256;

            assert!(crate::host::read_into((sv_rec + cbv_slot * 32) as *const u8, &mut bar_rec));
            assert_eq!(bar_rec, make_amd_buffer_rec(cbv_gpu | stride_hi, 256 / 16, cbv_w3));
            assert!(crate::host::read_into(
                (sv_rec + (TWIN_BASE as usize + cbv_slot) * 32) as *const u8,
                &mut bar_rec
            ));
            assert_eq!(bar_rec, make_amd_buffer_rec(cbv_gpu, 256, profile.raw_srv_flags));

            assert!(crate::host::read_into((sv_rec + srv_slot * 32) as *const u8, &mut bar_rec));
            assert_eq!(bar_rec, make_amd_buffer_rec(srv_gpu, 256, profile.raw_srv_flags));
            assert!(crate::host::read_into(
                (sv_rec + (TWIN_BASE as usize + srv_slot) * 32) as *const u8,
                &mut bar_rec
            ));
            assert_eq!(bar_rec, make_amd_buffer_rec(srv_gpu, 256, profile.raw_srv_flags));
        }

        eprintln!(
            "LEAP2_32_RAPID_FLIGHTS_LIVE_OK: 32 flights (262,144 slots = full 8 MiB ring wrap, 24 simultaneous in-flight + partial fence reclaim -> wrap -> 8 wrapped flights) | 0 overwrites, 0 byte diffs, all 32 consumer shader outputs & 128 BAR main+twin descriptors 100% EXACT!"
        );
    }

    #[test]
    fn test_gpu_pt_resident_table_and_reserve_batch() {
        let rt = GpuPtResidentTable::new();
        assert_eq!(rt.lookup(0x10_0000, 256, 1), None);

        rt.insert(
            0x10_0000,
            0x10_0000,
            0x30_0000,
            0x20_0000_0000,
            42,
            7,
            RESIDENT_FLAG_IN_PLACE,
        );
        let hit = rt.lookup(0x10_0100, 512, 7).expect("must hit cached page");
        assert_eq!(hit.shadow_id, 42);
        assert_eq!(hit.pc_gpuva_base, 0x20_0000_0000);
        assert_eq!(hit.flags, RESIDENT_FLAG_IN_PLACE);
        // Stale refresh_gen must miss.
        assert_eq!(rt.lookup(0x10_0100, 512, 8), None);
        // Out-of-bounds length must miss.
        assert_eq!(rt.lookup(0x10_0000, 0x20_0001, 7), None);
        // O(1) table invalidation must clear all entries immediately.
        rt.invalidate();
        assert_eq!(rt.lookup(0x10_0100, 512, 7), None);
    }

    #[test]
    fn test_small_batch_cpu_bar_zero_byte_diffs_live_rx6800() {
        let Some(mut gpu) = TestGpu::open_hw(false) else {
            eprintln!("SKIP: no hardware D3D12 GPU");
            return;
        };
        if gpu.vendor_id != 0x1002 {
            eprintln!("SKIP: non-AMD GPU ({})", gpu.name);
            return;
        }
        let Some(profile) = probe_amd_driver_profile(&gpu.device) else {
            eprintln!("SKIP: AMD driver profile probe unavailable");
            return;
        };

        const SLOTS: u32 = 512;
        const TWIN_BASE: u32 = 256;
        const XBOX_BASE: u64 = 0x05_0000_0000;
        const ARENA_BYTES: u64 = 256 * 1024;

        let make_sv_heap = |device: &ID3D12Device| -> (ID3D12DescriptorHeap, u64, usize) {
            unsafe {
                let h: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: SLOTS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .expect("sv heap");
                let gpu_va = h.GetGPUDescriptorHandleForHeapStart().ptr;
                let cpu_start = h.GetCPUDescriptorHandleForHeapStart().ptr;
                let (rec, _sec) = probe_amd_linear_bases(cpu_start, 32, &[0, 1, 255, 256, 511])
                    .expect("probe_amd_linear_bases");
                (h, gpu_va, rec)
            }
        };

        let (_heap_gpu, sv_gpu_va, sv_gpu_rec) = make_sv_heap(&gpu.device);
        let (_heap_cpu, _sv_cpu_va, sv_cpu_rec) = make_sv_heap(&gpu.device);

        // Pre-fill both heaps with identical sentinel bytes to prove untouched slots stay identical.
        let sentinel = [0xA5u8; 32];
        for i in 0..SLOTS as usize {
            unsafe {
                std::ptr::copy_nonoverlapping(sentinel.as_ptr(), (sv_gpu_rec + i * 32) as *mut u8, 32);
                std::ptr::copy_nonoverlapping(sentinel.as_ptr(), (sv_cpu_rec + i * 32) as *mut u8, 32);
            }
        }

        let backing = create_buffer(
            &gpu.device,
            D3D12_HEAP_TYPE_DEFAULT,
            ARENA_BYTES,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .expect("backing buf");
        let backing_gpu = unsafe { backing.GetGPUVirtualAddress() };

        let engine_gpu = GpuRelocEngine::new(&gpu.device, profile).expect("engine_gpu");
        let engine_cpu = GpuRelocEngine::new(&gpu.device, profile).expect("engine_cpu");
        assert!(engine_gpu.map_region(XBOX_BASE, backing_gpu, ARENA_BYTES, PT_FLAG_IN_PLACE));
        assert!(engine_cpu.map_region(XBOX_BASE, backing_gpu, ARENA_BYTES, PT_FLAG_IN_PLACE));

        // Build a diverse 64-slot (< 128 min_batch) table covering CBV, PlacedBufferSrv, TypedBuffer, Null, OOB.
        let mut batch: Vec<XboxDescSlot> = Vec::with_capacity(64);
        for k in 0..64u32 {
            let slot = match k % 6 {
                0 => XboxDescSlot::cbv(XBOX_BASE + u64::from(k) * 256, 256),
                1 => XboxDescSlot::cbv(XBOX_BASE + u64::from(k) * 256 + 16, 128),
                2 => XboxDescSlot::placed_buffer_srv(XBOX_BASE + u64::from(k) * 512 + 4, 512, false),
                3 => XboxDescSlot::typed_buffer(
                    XBOX_BASE + u64::from(k) * 256,
                    0x0010_0000,
                    64,
                    0x0002_0FAC,
                    16,
                ),
                4 => XboxDescSlot::cbv(0, 0),
                _ => XboxDescSlot::null(),
            }
            .with_dst_slot(k);
            batch.push(slot);
        }

        // Test `reserve_batch` + `write_slice` (1 lock + 1 CAS for all 64 slots).
        {
            let mut r = engine_gpu.reserve_batch(batch.len() as u32).expect("reserve gpu");
            r.write_slice(&batch);
        }
        {
            let mut r = engine_cpu.reserve_batch(batch.len() as u32).expect("reserve cpu");
            r.write_slice(&batch);
        }

        // Run BOTH modes: PORT_CBV=1 (emit_twins=true, native_256=false) and native_256=true!
        for &(emit_twins, native_256, label) in &[
            (true, false, "PORT_CBV=1"),
            (true, true, "NATIVE_CBV_256=1"),
        ] {
            if label == "NATIVE_CBV_256=1" {
                for i in 0..SLOTS as usize {
                    unsafe {
                        std::ptr::copy_nonoverlapping(sentinel.as_ptr(), (sv_gpu_rec + i * 32) as *mut u8, 32);
                        std::ptr::copy_nonoverlapping(sentinel.as_ptr(), (sv_cpu_rec + i * 32) as *mut u8, 32);
                    }
                }
                assert!(engine_gpu.enqueue_slice(&batch).is_some());
                assert!(engine_cpu.enqueue_slice(&batch).is_some());
            }

            // 1. GPU path (`CS_RelocateDescriptors` + `UAV(NULL)`)
            gpu.run_and_wait(|list, _| {
                let n = engine_gpu.record_prelude(list, sv_gpu_va, TWIN_BASE, emit_twins, native_256);
                assert_eq!(n, 64);
            });
            engine_gpu.reclaim_sync(gpu.submitted);

            // 2. Small-batch CPU BAR path (`count = 64 < 128` -> 0 GPU dispatches, 0 `UAV(NULL)`!)
            let cpu_flushed = unsafe {
                engine_cpu.flush_small_cpu_bar(sv_cpu_rec, TWIN_BASE, TWIN_BASE, emit_twins, native_256, 128)
            };
            assert_eq!(cpu_flushed, 64, "{label}: expected 64 slots flushed on CPU BAR");
            assert_eq!(engine_cpu.pending_count(), 0, "{label}: ring must be empty after CPU flush");
            assert_eq!(engine_cpu.ring_cursor_pos(), 0, "{label}: ring cursor must rewind to 0");
            assert_eq!(engine_cpu.in_flight_dispatches(), 0, "{label}: 0 GPU flights consumed");
            assert_eq!(engine_cpu.stats().1, 0, "{label}: 0 GPU dispatches allowed below min_batch");

            // Compare ALL 512 slots (main + twin + untouched sentinel slots): must be 0 byte diffs!
            let mut got_gpu = [0u8; 32];
            let mut got_cpu = [0u8; 32];
            for i in 0..SLOTS as usize {
                assert!(crate::host::read_into((sv_gpu_rec + i * 32) as *const u8, &mut got_gpu));
                assert!(crate::host::read_into((sv_cpu_rec + i * 32) as *const u8, &mut got_cpu));
                assert_eq!(
                    got_cpu, got_gpu,
                    "{label}: byte mismatch at descriptor slot {i} between CPU small-batch BAR flush and GPU CS_RelocateDescriptors"
                );
            }
        }
        assert_eq!(engine_cpu.small_cpu_stats(), (2, 128));

        // 3. Verify batch >= min_batch (128 slots) is NOT drained by CPU flush and DOES dispatch on GPU!
        let large: Vec<XboxDescSlot> = (0..128u32)
            .map(|k| XboxDescSlot::placed_buffer_srv(XBOX_BASE + u64::from(k) * 256, 256, false).with_dst_slot(k))
            .collect();
        assert!(engine_cpu.enqueue_slice(&large).is_some());
        let drained = unsafe {
            engine_cpu.flush_small_cpu_bar(sv_cpu_rec, TWIN_BASE, TWIN_BASE, true, false, 128)
        };
        assert_eq!(drained, 0, ">= min_batch must stay queued for GPU dispatch");
        assert_eq!(engine_cpu.pending_count(), 128);
        gpu.run_and_wait(|list, _| {
            let n = engine_cpu.record_prelude(list, _sv_cpu_va, TWIN_BASE, true, false);
            assert_eq!(n, 128);
        });
        engine_cpu.reclaim_sync(gpu.submitted);
        assert_eq!(engine_cpu.stats(), (256, 1));

        eprintln!(
            "SMALL_BATCH_CPU_BAR_ZERO_DIFF_RX6800_OK: 64-slot (<128) PORT_CBV=1 + NATIVE_CBV_256=1 CPU BAR flushes matched GPU CS_RelocateDescriptors across all 512 main+twin slots with 0 byte diffs & 0 GPU dispatches; 128-slot (>=128) dispatched cleanly on GPU!"
        );
    }
}
