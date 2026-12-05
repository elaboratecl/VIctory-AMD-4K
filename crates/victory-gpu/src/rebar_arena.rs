//! Resizable BAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`) direct-mapping and slab arena
//! infrastructure for Project Native Leap Phase 2 (Track C1).
//!
//! Hardware invariants proven live on AMD Radeon RX 6800 (16 GB, Agility SDK 1.620):
//! - Single `GPU_UPLOAD` `ID3D12Heap` / `ID3D12Resource` MUST be strictly
//!   `<= 2048 MiB` (`MAX_SINGLE_REBAR_ALLOC_BYTES`); `4096 MiB` immediately triggers
//!   `DXGI_ERROR_DEVICE_REMOVED (0x887A0005)` / `0x887A0020` on AMD WDDM.
//! - CPU readback from `GPU_UPLOAD` is `5.6 MB/s` scalar (`1,242x-3,914x` slower
//!   than WB DRAM); NEVER place CPU-read pools (`Pool 1`, `Pool 3 <4 GiB`, `0x42404`
//!   fence mailbox, `0x22004` coherent, Pool 4 `Op-1` `CPU_ARENA`) in `GPU_UPLOAD`.
//! - GPU compute read from `GPU_UPLOAD` runs at `497.95 GB/s` (`99.2%` of `DEFAULT`,
//!   `35.0x` faster than L0 `UPLOAD` `14.26 GB/s`), and CPU writes run at `11.29 GB/s`
//!   with zero-copy coherency via `_mm_sfence()`.
//! - All allocations strictly respect DXGI `LOCAL <= 86%` headroom so `pool.rs`'s
//!   `88/92` texture pool (`87%`) is never starved.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of_val;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// Hard AMD WDDM single-allocation ceiling for `D3D12_HEAP_TYPE_GPU_UPLOAD`
/// heaps and resources (`2048 MiB`). `4096 MiB` triggers `0x887A0005`/`0x887A0020`.
pub const MAX_SINGLE_REBAR_ALLOC_BYTES: u64 = 2048 << 20;

/// Minimum alignment for D3D12 placed resources and `RebarSlabPool` slices (`64 KiB`).
pub const REBAR_SLICE_ALIGN: u64 = 64 << 10;

/// Maximum number of direct-mapped ReBAR regions (`VICTORY_REBAR_SLOT2=1`).
pub const MAX_DIRECT_REGIONS: usize = 8;

/// Default slab size for [`RebarSlabPool`] (`256 MiB`).
pub const REBAR_SLAB_BYTES: u64 = 256 << 20;

/// Maximum number of `256 MiB` slabs in [`RebarSlabPool`] (`8 * 256 MiB = 2048 MiB`).
pub const MAX_REBAR_SLABS: usize = 8;

/// Hard DXGI `LOCAL` VRAM occupancy ceiling (`86%`) so `pool.rs`'s `88/92`
/// (`87%`) texture pool is never starved.
pub const MAX_LOCAL_VRAM_PERCENT: u64 = 86;

/// Free-space low-water mark (`64 MiB`) below which `POOL4_SLABS` triggers
/// an asynchronous background pre-warm of the next `256 MiB` `GPU_UPLOAD` slab
/// so allocating threads never hit a synchronous mid-frame `CreateHeap` stall.
pub const REBAR_PREWARM_LOW_WATER_BYTES: u64 = 64 << 20;

/// Default initial number of `256 MiB` slabs lazily pre-warmed in the background
/// on first `VICTORY_REBAR_POOL4=1` use (`2 * 256 MiB = 512 MiB`).
/// Override with `VICTORY_REBAR_POOL4_PREWARM=0..=4`.
pub const DEFAULT_POOL4_PREWARM_SLABS: usize = 2;

/// Summary telemetry logging interval (`30s`).
const REBAR_SUMMARY_INTERVAL_MS: u64 = 30_000;

/// Global counter of guarded CPU WC-BAR read attempts intercepted across
/// `shadow.rs` and `land.rs` (must remain `0` in steady-state gameplay).
static CPU_READ_GUARDS_HIT: AtomicU64 = AtomicU64::new(0);

/// Records an intercepted CPU WC-BAR read attempt (guard hit in `shadow.rs`/`land.rs`).
#[inline]
pub fn note_cpu_read_guard_hit() {
    CPU_READ_GUARDS_HIT.fetch_add(1, Ordering::Relaxed);
}

/// Total intercepted CPU WC-BAR read attempts since process start.
#[inline]
pub fn cpu_read_guards_hit() -> u64 {
    CPU_READ_GUARDS_HIT.load(Ordering::Relaxed)
}

/// Configured initial Pool-4 pre-warm slab target (`VICTORY_REBAR_POOL4_PREWARM`,
/// default [`DEFAULT_POOL4_PREWARM_SLABS`] = `2`, clamped to `0..=4`).
#[inline]
pub fn pool4_prewarm_target() -> usize {
    static TARGET: OnceLock<usize> = OnceLock::new();
    *TARGET.get_or_init(|| {
        std::env::var("VICTORY_REBAR_POOL4_PREWARM")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_POOL4_PREWARM_SLABS)
            .min(4)
            .min(MAX_REBAR_SLABS)
    })
}

/// Opt-in toggle for direct Slot-2 `XMemVirtualAlloc` -> `GPU_UPLOAD` mapping
/// (`VICTORY_REBAR_SLOT2=1`, default `0`).
#[inline]
pub fn slot2_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REBAR_SLOT2").is_some_and(|v| v == "1"))
}

/// Opt-in toggle for Pool-4 `Op-2` (`GPU_ARENA`-only) `RebarSlabPool` routing
/// (`VICTORY_REBAR_POOL4=1`, default `0`).
#[inline]
pub fn pool4_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REBAR_POOL4").is_some_and(|v| v == "1"))
}

/// Opt-in toggle for the `32 MiB` `GPU_UPLOAD` source ring in `gpudetile.rs`
/// (`VICTORY_REBAR_DETILE=1`, default `0`).
#[inline]
pub fn detile_ring_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REBAR_DETILE").is_some_and(|v| v == "1"))
}

/// Flushes x86-64 write-combining buffers so CPU writes to `GPU_UPLOAD` ReBAR
/// VRAM are globally visible to subsequent GPU submissions.
#[inline]
pub fn sfence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence` is baseline SSE on all x86-64 CPUs.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

/// Streaming non-temporal read from write-combined (`GPU_UPLOAD` BAR) memory into
/// regular write-back `dst` using `vmovntdqa` (`454 MB/s` vs `5.6 MB/s` scalar /
/// `24.6 MB/s` `vmovdqu`).
///
/// Only intended for rare bounded edge/diagnostic spans when a WC BAR readback
/// cannot be avoided entirely; normal `Op-2` / Slot-2 paths perform zero CPU reads.
///
/// # Safety
/// `src` must be readable for `len` bytes, `dst` must be writable for `len` bytes,
/// and the two ranges must not overlap.
pub unsafe fn read_wc_nt(dst: *mut u8, src: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked dynamically; caller upholds pointer validity.
            unsafe { read_wc_nt_avx2(dst, src, len) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: SSE4.1 checked dynamically; caller upholds pointer validity.
            unsafe { read_wc_nt_sse41(dst, src, len) };
            return;
        }
    }
    // SAFETY: caller upholds non-overlapping readable/writable spans.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, len);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn read_wc_nt_avx2(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    use std::arch::x86_64::{__m256i, _mm_mfence, _mm256_storeu_si256, _mm256_stream_load_si256};

    // Ensure prior WC writes are globally visible before streaming loads.
    _mm_mfence();

    // Align `src` to 32 bytes for `vmovntdqa`.
    let misalign = (src as usize) & 31;
    if misalign != 0 {
        let head = (32 - misalign).min(len);
        // SAFETY: `head <= len`, non-overlapping.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        src = unsafe { src.add(head) };
        dst = unsafe { dst.add(head) };
        len -= head;
    }

    while len >= 128 {
        // SAFETY: `src` is 32-byte aligned and has >= 128 bytes remaining.
        unsafe {
            let v0 = _mm256_stream_load_si256(src.cast::<__m256i>());
            let v1 = _mm256_stream_load_si256(src.add(32).cast::<__m256i>());
            let v2 = _mm256_stream_load_si256(src.add(64).cast::<__m256i>());
            let v3 = _mm256_stream_load_si256(src.add(96).cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(dst.add(64).cast::<__m256i>(), v2);
            _mm256_storeu_si256(dst.add(96).cast::<__m256i>(), v3);
            src = src.add(128);
            dst = dst.add(128);
        }
        len -= 128;
    }
    while len >= 32 {
        // SAFETY: `src` is 32-byte aligned and has >= 32 bytes remaining.
        unsafe {
            let v = _mm256_stream_load_si256(src.cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v);
            src = src.add(32);
            dst = dst.add(32);
        }
        len -= 32;
    }
    if len > 0 {
        // SAFETY: remaining tail `< 32` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn read_wc_nt_sse41(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    use std::arch::x86_64::{__m128i, _mm_mfence, _mm_storeu_si128, _mm_stream_load_si128};

    _mm_mfence();
    let misalign = (src as usize) & 15;
    if misalign != 0 {
        let head = (16 - misalign).min(len);
        // SAFETY: `head <= len`, non-overlapping.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        src = unsafe { src.add(head) };
        dst = unsafe { dst.add(head) };
        len -= head;
    }
    while len >= 16 {
        // SAFETY: `src` is 16-byte aligned and has >= 16 bytes remaining.
        unsafe {
            let v = _mm_stream_load_si128(src.cast::<__m128i>());
            _mm_storeu_si128(dst.cast::<__m128i>(), v);
            src = src.add(16);
            dst = dst.add(16);
        }
        len -= 16;
    }
    if len > 0 {
        // SAFETY: remaining tail `< 16` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

/// Pure guard enforcing the AMD WDDM single-allocation ceiling (`1..=2048 MiB`).
#[inline]
pub const fn check_single_rebar_alloc_size(bytes: u64) -> Result<u64, u64> {
    if bytes == 0 || bytes > MAX_SINGLE_REBAR_ALLOC_BYTES {
        Err(bytes)
    } else {
        Ok(bytes)
    }
}

/// Pure DXGI `LOCAL` VRAM headroom check (`(used + add) <= budget * 86 / 100`).
/// Returns `true` when `budget == 0` (e.g. adapters without DXGI memory telemetry).
#[inline]
pub const fn local_vram_fits(budget: u64, used: u64, add: u64) -> bool {
    if budget == 0 {
        return true;
    }
    let ceiling = (budget / 100).saturating_mul(MAX_LOCAL_VRAM_PERCENT);
    used.saturating_add(add) <= ceiling
}

/// Runtime probe checking `D3D12_FEATURE_DATA_D3D12_OPTIONS16::GPUUploadHeapSupported`,
/// cached per adapter LUID (lock-free fast path on primary adapter).
pub fn gpu_upload_heap_supported(device: &ID3D12Device) -> bool {
    // Primary adapter cache: `CACHED_STATE`: 0 = unset, 1 = false, 2 = true.
    static CACHED_LUID: AtomicU64 = AtomicU64::new(0);
    static CACHED_STATE: AtomicU8 = AtomicU8::new(0);

    // SAFETY: `GetAdapterLuid` is a plain read-only query on a live `ID3D12Device`.
    let luid = unsafe { device.GetAdapterLuid() };
    let luid_key = (u64::from(luid.HighPart as u32) << 32) | u64::from(luid.LowPart);
    let state = CACHED_STATE.load(Ordering::Acquire);
    if state != 0 && CACHED_LUID.load(Ordering::Relaxed) == luid_key {
        return state == 2;
    }

    let mut opts16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: writes `opts16` of the exact declared byte size.
    let ok = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                (&raw mut opts16).cast(),
                size_of_val(&opts16) as u32,
            )
            .is_ok()
    };
    let supported = ok && opts16.GPUUploadHeapSupported.as_bool();

    if state == 0 && luid_key != 0 {
        CACHED_LUID.store(luid_key, Ordering::Relaxed);
        let next = if supported { 2 } else { 1 };
        let _ = CACHED_STATE.compare_exchange(0, next, Ordering::Release, Ordering::Relaxed);
    }
    supported
}

fn gpu_upload_heap_flags(device: &ID3D12Device) -> D3D12_HEAP_FLAGS {
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: plain feature query on a live device.
    let tier2 = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                size_of_val(&opts) as u32,
            )
            .is_ok()
    } && opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;

    if tier2 {
        D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES
    } else {
        D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS
    }
}

fn gpu_upload_heap_props() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

fn whole_buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    }
}

/// Allocates one `D3D12_HEAP_TYPE_GPU_UPLOAD` heap (`<= 2048 MiB`, 64 KiB aligned),
/// places one whole-heap `ALLOW_UNORDERED_ACCESS` buffer at offset 0, and maps it.
fn create_rebar_heap_and_buffer(
    device: &ID3D12Device,
    size: u64,
    label: &str,
) -> Option<(ID3D12Heap, ID3D12Resource, *mut u8, u64)> {
    let aligned_size = size.checked_next_multiple_of(REBAR_SLICE_ALIGN)?;
    if check_single_rebar_alloc_size(aligned_size).is_err() {
        tracing::warn!(
            requested = size,
            aligned = aligned_size,
            max = MAX_SINGLE_REBAR_ALLOC_BYTES,
            label,
            "rebar_arena: refusing GPU_UPLOAD allocation exceeding 2048 MiB AMD WDDM limit"
        );
        return None;
    }
    if !gpu_upload_heap_supported(device) {
        return None;
    }

    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: aligned_size,
        Properties: gpu_upload_heap_props(),
        Alignment: 0,
        Flags: gpu_upload_heap_flags(device),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: valid D3D12 heap description with size `<= 2048 MiB` aligned to 64 KiB.
    if let Err(e) = unsafe { device.CreateHeap(&heap_desc, &mut heap) } {
        tracing::warn!(
            error = %e,
            size_mb = aligned_size >> 20,
            label,
            "rebar_arena: CreateHeap(GPU_UPLOAD) failed"
        );
        return None;
    }
    let heap = heap?;

    let buf_desc = whole_buffer_desc(aligned_size);
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: whole-heap placed buffer at offset 0 inside `heap` of exact `aligned_size`.
    if let Err(e) = unsafe {
        device.CreatePlacedResource(
            &heap,
            0,
            &buf_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    } {
        tracing::warn!(
            error = %e,
            size_mb = aligned_size >> 20,
            label,
            "rebar_arena: CreatePlacedResource(GPU_UPLOAD) failed"
        );
        return None;
    }
    let buffer = buffer?;

    let mut cpu_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: newly created `GPU_UPLOAD` buffer; kept persistently mapped until drop.
    if let Err(e) = unsafe { buffer.Map(0, None, Some(&mut cpu_ptr)) } {
        tracing::warn!(
            error = %e,
            size_mb = aligned_size >> 20,
            label,
            "rebar_arena: Map(GPU_UPLOAD) failed"
        );
        return None;
    }
    if cpu_ptr.is_null() {
        return None;
    }
    // SAFETY: live D3D12 buffer.
    let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
    if gpu_va == 0 {
        // SAFETY: paired with `Map` above.
        unsafe { buffer.Unmap(0, None) };
        return None;
    }

    crate::host::name(&buffer, || format!("rebar {label} ({} MiB)", aligned_size >> 20));
    Some((heap, buffer, cpu_ptr.cast::<u8>(), gpu_va))
}

// ===========================================================================
// Part A: `REBAR_DIRECT_REGIONS` (lock-free Slot-2 direct ReBAR VA table)
// ===========================================================================

struct DirectSlot {
    cpu_base: AtomicU64,
    cpu_end: AtomicU64,
    gpu_base: AtomicU64,
    size: AtomicU64,
    /// Monotonic seqlock/generation counter (odd while mutating, even when stable).
    generation: AtomicU64,
}

impl DirectSlot {
    const fn empty() -> Self {
        Self {
            cpu_base: AtomicU64::new(0),
            cpu_end: AtomicU64::new(0),
            gpu_base: AtomicU64::new(0),
            size: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        }
    }
}

/// Active direct-mapped ReBAR region count (`0` when inactive -> 1 relaxed load).
static REBAR_DIRECT_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Lock-free static table of up to 8 direct-mapped `GPU_UPLOAD` regions.
static REBAR_DIRECT_REGIONS: [DirectSlot; MAX_DIRECT_REGIONS] =
    [const { DirectSlot::empty() }; MAX_DIRECT_REGIONS];

/// Owns the D3D12 heap and mapped buffer backing a `REBAR_DIRECT_REGIONS` slot.
struct DirectBacking {
    _heap: ID3D12Heap,
    buffer: ID3D12Resource,
    cpu_base: u64,
    size: u64,
    generation: u64,
}

// SAFETY: D3D12 heaps and buffers are free-threaded COM objects.
unsafe impl Send for DirectBacking {}
// SAFETY: as above.
unsafe impl Sync for DirectBacking {}

impl Drop for DirectBacking {
    fn drop(&mut self) {
        // SAFETY: `buffer` was persistently mapped once in `create_rebar_heap_and_buffer`.
        unsafe { self.buffer.Unmap(0, None) };
    }
}

static DIRECT_BACKING: Mutex<[Option<DirectBacking>; MAX_DIRECT_REGIONS]> =
    Mutex::new([const { None }; MAX_DIRECT_REGIONS]);

static DIRECT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Fast lock-free O(1) lookup of a title VA in `REBAR_DIRECT_REGIONS`.
///
/// Returns `Some((host_gpu_va, avail_bytes))` where:
/// - `host_gpu_va = region.gpu_base + (title_va - region.cpu_base)`
/// - `avail_bytes = region.cpu_end - title_va`
///
/// Costs 1 relaxed atomic load when no direct regions are active (`VICTORY_REBAR_SLOT2=0`),
/// and ~2 ns with zero locks when active.
#[inline]
pub fn lookup_rebar_va(title_va: u64) -> Option<(u64, u64)> {
    if REBAR_DIRECT_COUNT.load(Ordering::Relaxed) == 0 {
        return None;
    }
    for slot in &REBAR_DIRECT_REGIONS {
        let base = slot.cpu_base.load(Ordering::Acquire);
        if base == 0 {
            continue;
        }
        let gen1 = slot.generation.load(Ordering::Acquire);
        if (gen1 & 1) != 0 {
            continue;
        }
        let end = slot.cpu_end.load(Ordering::Relaxed);
        if title_va >= base && title_va < end {
            let gpu_base = slot.gpu_base.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            if slot.generation.load(Ordering::Relaxed) == gen1
                && slot.cpu_base.load(Ordering::Relaxed) == base
            {
                let off = title_va - base;
                return Some((gpu_base.wrapping_add(off), end - title_va));
            }
        }
    }
    None
}

/// Internal lock-free lookup returning `(slot_idx, cpu_base, gpu_base, size, generation)`
/// for `shadow.rs` to bind the pre-built `Arc<Shadow>` without touching `BUFFERS`/`LOOSE`.
#[inline]
pub(crate) fn lookup_rebar_slot(title_va: u64) -> Option<(usize, u64, u64, u64, u64)> {
    if REBAR_DIRECT_COUNT.load(Ordering::Relaxed) == 0 {
        return None;
    }
    for (idx, slot) in REBAR_DIRECT_REGIONS.iter().enumerate() {
        let base = slot.cpu_base.load(Ordering::Acquire);
        if base == 0 {
            continue;
        }
        let gen1 = slot.generation.load(Ordering::Acquire);
        if (gen1 & 1) != 0 {
            continue;
        }
        let end = slot.cpu_end.load(Ordering::Relaxed);
        if title_va >= base && title_va < end {
            let gpu_base = slot.gpu_base.load(Ordering::Relaxed);
            let size = slot.size.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            if slot.generation.load(Ordering::Relaxed) == gen1
                && slot.cpu_base.load(Ordering::Relaxed) == base
            {
                return Some((idx, base, gpu_base, size, gen1));
            }
        }
    }
    None
}

/// Clones the whole-heap `ID3D12Resource` backing `slot_idx` if `(cpu_base, generation)`
/// still matches (called once on first touch per Slot-2 region).
pub(crate) fn direct_region_buffer(
    slot_idx: usize,
    cpu_base: u64,
    generation: u64,
) -> Option<ID3D12Resource> {
    let table = DIRECT_BACKING.lock().unwrap_or_else(|e| e.into_inner());
    let backing = table.get(slot_idx)?.as_ref()?;
    if backing.cpu_base == cpu_base && backing.generation == generation {
        Some(backing.buffer.clone())
    } else {
        None
    }
}

/// Total bytes currently held by active direct-mapped ReBAR regions.
#[inline]
pub fn direct_allocated_bytes() -> u64 {
    DIRECT_BYTES.load(Ordering::Relaxed)
}

/// Allocates a direct-mapped `GPU_UPLOAD` region on a specific D3D12 `device`,
/// checking `size <= 2048 MiB`, `gpu_upload_heap_supported`, and `local_mem`
/// (`(budget, used)`) against `MAX_LOCAL_VRAM_PERCENT` (`86%`).
pub fn alloc_rebar_direct_on(
    device: &ID3D12Device,
    local_mem: Option<(u64, u64)>,
    size: usize,
) -> Option<*mut u8> {
    let req_bytes = u64::try_from(size).ok()?;
    let aligned_size = req_bytes.checked_next_multiple_of(REBAR_SLICE_ALIGN)?;
    if check_single_rebar_alloc_size(aligned_size).is_err() {
        tracing::warn!(
            size_mb = req_bytes >> 20,
            max_mb = MAX_SINGLE_REBAR_ALLOC_BYTES >> 20,
            "rebar_arena: alloc_rebar_direct rejected (> 2048 MiB)"
        );
        return None;
    }
    if let Some((budget, used)) = local_mem
        && !local_vram_fits(budget, used, aligned_size)
    {
        tracing::info!(
            size_mb = aligned_size >> 20,
            local_used_mb = used >> 20,
            local_budget_mb = budget >> 20,
            cap_pct = MAX_LOCAL_VRAM_PERCENT,
            "rebar_arena: alloc_rebar_direct deferred (DXGI LOCAL > 86%)"
        );
        return None;
    }
    if !gpu_upload_heap_supported(device) {
        return None;
    }

    // Reserve a free table slot before creating the D3D12 heap so we never
    // leak a 1+ GiB VRAM allocation when all 8 slots are already occupied.
    {
        let table = DIRECT_BACKING.lock().unwrap_or_else(|e| e.into_inner());
        if !table.iter().any(Option::is_none) {
            tracing::warn!(
                max_regions = MAX_DIRECT_REGIONS,
                "rebar_arena: REBAR_DIRECT_REGIONS table full"
            );
            return None;
        }
    }

    let (heap, buffer, cpu_ptr, gpu_va) =
        create_rebar_heap_and_buffer(device, aligned_size, "direct")?;
    let cpu_base = cpu_ptr as u64;
    let cpu_end = cpu_base.checked_add(aligned_size)?;

    let mut table = DIRECT_BACKING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(slot_idx) = table.iter().position(Option::is_none) else {
        // Raced with another thread filling the last slot; drop cleanly.
        drop(table);
        // SAFETY: mapped once in `create_rebar_heap_and_buffer`.
        unsafe { buffer.Unmap(0, None) };
        drop(buffer);
        drop(heap);
        return None;
    };

    let slot = &REBAR_DIRECT_REGIONS[slot_idx];
    let prev_gen = slot.generation.load(Ordering::Relaxed);
    let odd_gen = (prev_gen + 1) | 1;
    let pub_gen = odd_gen + 1;

    slot.generation.store(odd_gen, Ordering::Release);
    slot.cpu_end.store(cpu_end, Ordering::Relaxed);
    slot.gpu_base.store(gpu_va, Ordering::Relaxed);
    slot.size.store(aligned_size, Ordering::Relaxed);
    slot.generation.store(pub_gen, Ordering::Release);
    slot.cpu_base.store(cpu_base, Ordering::Release);
    REBAR_DIRECT_COUNT.fetch_add(1, Ordering::Release);
    DIRECT_BYTES.fetch_add(aligned_size, Ordering::Relaxed);

    table[slot_idx] = Some(DirectBacking {
        _heap: heap,
        buffer,
        cpu_base,
        size: aligned_size,
        generation: pub_gen,
    });

    tracing::info!(
        slot = slot_idx,
        cpu_base = format_args!("{cpu_base:#x}"),
        gpu_base = format_args!("{gpu_va:#x}"),
        size_mb = aligned_size >> 20,
        "rebar_arena: direct GPU_UPLOAD region mapped"
    );
    Some(cpu_ptr)
}

/// Allocates a direct-mapped `GPU_UPLOAD` region on the global host D3D12 device
/// (`VICTORY_REBAR_SLOT2=1`), returning `cpu_base` to hand directly to the title.
pub fn alloc_rebar_direct(size: usize) -> Option<*mut u8> {
    let req_bytes = u64::try_from(size).ok()?;
    let aligned_size = req_bytes.checked_next_multiple_of(REBAR_SLICE_ALIGN)?;
    if check_single_rebar_alloc_size(aligned_size).is_err() {
        return None;
    }
    let host = crate::host::host()?;
    let local_mem = host.video_memory().map(|[budget, used, ..]| (budget, used));
    alloc_rebar_direct_on(&host.device, local_mem, size)
}

/// Frees a direct-mapped `GPU_UPLOAD` region previously returned by
/// [`alloc_rebar_direct`] or [`alloc_rebar_direct_on`].
///
/// Returns `true` if `ptr` matched an active direct region (retired safely via
/// `host::retire` after clearing the lock-free lookup slot), or `false` if `ptr`
/// is not a direct ReBAR region.
pub fn free_rebar_direct(ptr: *mut u8) -> bool {
    if ptr.is_null() || REBAR_DIRECT_COUNT.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let target = ptr as u64;
    let removed = {
        let mut table = DIRECT_BACKING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot_idx) = table
            .iter()
            .position(|entry| entry.as_ref().is_some_and(|b| b.cpu_base == target))
        else {
            return false;
        };
        let slot = &REBAR_DIRECT_REGIONS[slot_idx];
        slot.cpu_base.store(0, Ordering::Release);
        let next_gen = slot.generation.load(Ordering::Relaxed).wrapping_add(2);
        slot.generation.store(next_gen, Ordering::Release);
        REBAR_DIRECT_COUNT.fetch_sub(1, Ordering::Release);
        let backing = table[slot_idx].take();
        (slot_idx, backing)
    };
    let (slot_idx, backing) = removed;
    crate::shadow::invalidate_rebar_direct_slot(slot_idx);
    if let Some(backing) = backing {
        DIRECT_BYTES.fetch_sub(backing.size, Ordering::Relaxed);
        tracing::info!(
            cpu_base = format_args!("{:#x}", backing.cpu_base),
            size_mb = backing.size >> 20,
            "rebar_arena: direct GPU_UPLOAD region freed"
        );
        crate::host::retire(backing);
        true
    } else {
        false
    }
}

// ===========================================================================
// Part B: `RebarSlabPool` (lazy 256 MiB `GPU_UPLOAD` slab sub-allocator)
// ===========================================================================

/// Best-fit, coalescing free-range map for a single ReBAR slab (`64 KiB` aligned).
struct FreeRanges {
    map: BTreeMap<u64, u64>,
}

impl FreeRanges {
    fn new(size: u64) -> Self {
        let mut map = BTreeMap::new();
        if size > 0 {
            map.insert(0, size);
        }
        Self { map }
    }

    /// Best-fit allocation (smallest free span that fits `len` aligned to `align`,
    /// tie-breaking by lowest offset).
    fn alloc_best_fit(&mut self, len: u64, align: u64) -> Option<u64> {
        if len == 0 || align == 0 {
            return None;
        }
        let mut best: Option<(u64, u64, u64)> = None;
        for (&start, &span) in &self.map {
            let at = start.checked_next_multiple_of(align)?;
            let end = at.checked_add(len)?;
            let span_end = start.checked_add(span)?;
            if end <= span_end && best.is_none_or(|(_, best_span, _)| span < best_span) {
                best = Some((start, span, at));
            }
        }
        let (start, span, at) = best?;
        let span_end = start + span;
        self.map.remove(&start);
        if at > start {
            self.map.insert(start, at - start);
        }
        let end = at + len;
        if end < span_end {
            self.map.insert(end, span_end - end);
        }
        Some(at)
    }

    /// Returns `[offset, offset + len)` to the free list, coalescing with
    /// adjacent left and/or right free spans.
    fn free(&mut self, offset: u64, len: u64) {
        if len == 0 {
            return;
        }
        let mut start = offset;
        let mut end = offset.saturating_add(len);

        // Coalesce with immediate predecessor if contiguous.
        if let Some((&prev_start, &prev_len)) = self.map.range(..=start).next_back()
            && prev_start.saturating_add(prev_len) == start
        {
            self.map.remove(&prev_start);
            start = prev_start;
        }

        // Coalesce with immediate successor if contiguous.
        if let Some(&next_len) = self.map.get(&end) {
            self.map.remove(&end);
            end = end.saturating_add(next_len);
        }

        self.map.insert(start, end - start);
    }

    #[cfg(test)]
    fn free_bytes(&self) -> u64 {
        self.map.values().sum()
    }

    #[cfg(test)]
    fn span_count(&self) -> usize {
        self.map.len()
    }
}

/// An allocated sub-slice inside a persistently mapped `RebarSlabPool` slab.
/// Zero `CreatePlacedResource` calls per window: shaders bind `gpu_va` directly
/// (or create views against `buffer` at `offset`).
pub struct RebarSlice {
    pub slab_index: usize,
    pub offset: u64,
    /// Aligned reservation length inside the slab (`>= requested_size`).
    pub size: u64,
    /// Original requested byte length.
    pub requested_size: u64,
    /// Persistently mapped CPU write-combined pointer (`slab_cpu_base + offset`).
    pub cpu_ptr: *mut u8,
    /// Direct GDDR6 GPU virtual address (`slab_gpu_base + offset`).
    pub gpu_va: u64,
    /// Reference to the whole-slab `ID3D12Resource`.
    pub buffer: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded; each `RebarSlice` owns a disjoint
// byte range inside the slab's persistent mapping until freed.
unsafe impl Send for RebarSlice {}
// SAFETY: as above.
unsafe impl Sync for RebarSlice {}

/// Copies `src` straight into `slice.cpu_ptr` (`slab_cpu_base + off` at
/// `11.29 GB/s` PCIe WC speed) and issues `_mm_sfence()` for GPU visibility.
#[inline]
pub fn write_slice(slice: &RebarSlice, src: &[u8]) -> usize {
    let n = src.len().min(slice.size as usize);
    if n == 0 || slice.cpu_ptr.is_null() {
        return 0;
    }
    // SAFETY: `slice.cpu_ptr` is persistently mapped for `slice.size >= n` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), slice.cpu_ptr, n);
    }
    sfence();
    n
}

struct RebarSlab {
    _heap: Option<ID3D12Heap>,
    buffer: ID3D12Resource,
    cpu_base: *mut u8,
    gpu_base: u64,
    size: u64,
    free: FreeRanges,
    used_bytes: u64,
    unmap_on_drop: bool,
}

// SAFETY: D3D12 heaps/buffers are free-threaded; slab free-list is serialized by `Mutex`.
unsafe impl Send for RebarSlab {}
// SAFETY: as above.
unsafe impl Sync for RebarSlab {}

impl Drop for RebarSlab {
    fn drop(&mut self) {
        if self.unmap_on_drop {
            // SAFETY: paired with persistent `Map` at slab creation.
            unsafe { self.buffer.Unmap(0, None) };
        }
    }
}

/// Snapshot of [`RebarSlabPool`] telemetry counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebarPoolStats {
    pub slabs: usize,
    pub max_slabs: usize,
    pub used_bytes: u64,
    pub allocated_bytes: u64,
    pub allocs: u64,
    pub frees: u64,
    pub alloc_us_max: u64,
    pub sync_grows: u64,
    pub async_grows: u64,
    pub cpu_read_guards_hit: u64,
}

/// Lazy `256 MiB` `D3D12_HEAP_TYPE_GPU_UPLOAD` slab pool with a `64 KiB`
/// best-fit range free-list, hard-capped at `<= 8` slabs (`2048 MiB`) and
/// DXGI `LOCAL <= 86%` VRAM headroom.
///
/// Lock invariant: `slabs` protects ONLY fast in-memory free-list operations
/// and is NEVER held across `CreateHeap` / `CreatePlacedResource` / `Map`.
/// Slab creation is serialized separately by `grow_lock` so concurrent
/// `alloc` hits and `free` calls never block on WDDM heap creation.
pub struct RebarSlabPool {
    slab_size: u64,
    max_slabs: usize,
    slabs: Mutex<Vec<RebarSlab>>,
    grow_lock: Mutex<()>,
    allocated_bytes: AtomicU64,
    used_bytes: AtomicU64,
    slab_count: AtomicUsize,
    allocs: AtomicU64,
    frees: AtomicU64,
    alloc_us_max: AtomicU64,
    sync_grows: AtomicU64,
    async_grows: AtomicU64,
    last_log_ms: AtomicU64,
    prewarm_started: AtomicBool,
}

impl Default for RebarSlabPool {
    fn default() -> Self {
        Self::new()
    }
}

impl RebarSlabPool {
    /// Creates a lazy pool with default geometry: `256 MiB` slabs, max `8` slabs (`2048 MiB`).
    pub const fn new() -> Self {
        Self {
            slab_size: REBAR_SLAB_BYTES,
            max_slabs: MAX_REBAR_SLABS,
            slabs: Mutex::new(Vec::new()),
            grow_lock: Mutex::new(()),
            allocated_bytes: AtomicU64::new(0),
            used_bytes: AtomicU64::new(0),
            slab_count: AtomicUsize::new(0),
            allocs: AtomicU64::new(0),
            frees: AtomicU64::new(0),
            alloc_us_max: AtomicU64::new(0),
            sync_grows: AtomicU64::new(0),
            async_grows: AtomicU64::new(0),
            last_log_ms: AtomicU64::new(0),
            prewarm_started: AtomicBool::new(false),
        }
    }

    /// Creates a lazy pool with custom geometry, enforcing `slab_size <= 2048 MiB`,
    /// `64 KiB` alignment, and total cap `<= 2048 MiB`.
    pub fn with_geometry(slab_size: u64, max_slabs: usize) -> Option<Self> {
        if check_single_rebar_alloc_size(slab_size).is_err()
            || !slab_size.is_multiple_of(REBAR_SLICE_ALIGN)
            || max_slabs == 0
            || max_slabs > MAX_REBAR_SLABS
        {
            return None;
        }
        let total = slab_size.checked_mul(max_slabs as u64)?;
        if total > MAX_SINGLE_REBAR_ALLOC_BYTES {
            return None;
        }
        Some(Self {
            slab_size,
            max_slabs,
            slabs: Mutex::new(Vec::new()),
            grow_lock: Mutex::new(()),
            allocated_bytes: AtomicU64::new(0),
            used_bytes: AtomicU64::new(0),
            slab_count: AtomicUsize::new(0),
            allocs: AtomicU64::new(0),
            frees: AtomicU64::new(0),
            alloc_us_max: AtomicU64::new(0),
            sync_grows: AtomicU64::new(0),
            async_grows: AtomicU64::new(0),
            last_log_ms: AtomicU64::new(0),
            prewarm_started: AtomicBool::new(false),
        })
    }

    #[inline]
    fn record_alloc_us(&self, started: Instant) {
        let us = started.elapsed().as_micros() as u64;
        self.alloc_us_max.fetch_max(us, Ordering::Relaxed);
    }

    /// Fast-path allocation from already-committed slabs under `self.slabs`.
    fn try_alloc_existing(
        &self,
        slabs: &mut [RebarSlab],
        aligned: u64,
        requested_size: u64,
    ) -> Option<RebarSlice> {
        for (idx, slab) in slabs.iter_mut().enumerate() {
            if let Some(offset) = slab.free.alloc_best_fit(aligned, REBAR_SLICE_ALIGN) {
                slab.used_bytes += aligned;
                self.used_bytes.fetch_add(aligned, Ordering::Relaxed);
                self.allocs.fetch_add(1, Ordering::Relaxed);
                // SAFETY: `offset + aligned <= slab.size` inside persistent mapping.
                let cpu_ptr = unsafe { slab.cpu_base.add(offset as usize) };
                return Some(RebarSlice {
                    slab_index: idx,
                    offset,
                    size: aligned,
                    requested_size,
                    cpu_ptr,
                    gpu_va: slab.gpu_base + offset,
                    buffer: slab.buffer.clone(),
                });
            }
        }
        None
    }

    /// Internal allocator that NEVER holds `self.slabs` across `build_slab`.
    fn alloc_with_builder<F>(
        &self,
        size: u64,
        local_mem: Option<(u64, u64)>,
        build_slab: F,
    ) -> Option<RebarSlice>
    where
        F: FnOnce(u64) -> Option<RebarSlab>,
    {
        if size == 0 || size > self.slab_size || check_single_rebar_alloc_size(size).is_err() {
            return None;
        }
        let aligned = size.checked_next_multiple_of(REBAR_SLICE_ALIGN)?;
        if aligned > self.slab_size {
            return None;
        }
        let started = Instant::now();

        // Step 1: fast path under brief `self.slabs` lock (0 D3D12 calls).
        {
            let mut slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slice) = self.try_alloc_existing(&mut slabs, aligned, size) {
                drop(slabs);
                self.record_alloc_us(started);
                return Some(slice);
            }
            if slabs.len() >= self.max_slabs {
                return None;
            }
        }

        // Check DXGI LOCAL <= 86% headroom before acquiring `grow_lock`.
        if let Some((budget, used)) = local_mem
            && !local_vram_fits(budget, used, self.slab_size)
        {
            return None;
        }

        // Step 2: serialize slab creation on `grow_lock` while keeping `self.slabs`
        // UNLOCKED during `CreateHeap` + `CreatePlacedResource` + `Map`, so other
        // threads hitting existing slabs or calling `free()` never block.
        let _grow = self.grow_lock.lock().unwrap_or_else(|e| e.into_inner());

        // Re-check fast path under `self.slabs`: a concurrent grower or background
        // pre-warmer may have already pushed a slab or freed a slice while we waited.
        {
            let mut slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slice) = self.try_alloc_existing(&mut slabs, aligned, size) {
                drop(slabs);
                self.record_alloc_us(started);
                return Some(slice);
            }
            if slabs.len() >= self.max_slabs {
                return None;
            }
        }

        // `self.slabs` is NOT held here!
        let mut fresh_slab = build_slab(self.slab_size)?;
        let offset = fresh_slab.free.alloc_best_fit(aligned, REBAR_SLICE_ALIGN)?;
        fresh_slab.used_bytes = aligned;
        let slice_buffer = fresh_slab.buffer.clone();
        // SAFETY: `offset + aligned <= self.slab_size` inside persistent mapping.
        let cpu_ptr = unsafe { fresh_slab.cpu_base.add(offset as usize) };
        let gpu_va = fresh_slab.gpu_base + offset;

        let (slab_index, total_slabs) = {
            let mut slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let idx = slabs.len();
            slabs.push(fresh_slab);
            let total = slabs.len();
            self.slab_count.store(total, Ordering::Release);
            self.allocated_bytes.fetch_add(self.slab_size, Ordering::Relaxed);
            self.used_bytes.fetch_add(aligned, Ordering::Relaxed);
            self.allocs.fetch_add(1, Ordering::Relaxed);
            self.sync_grows.fetch_add(1, Ordering::Relaxed);
            (idx, total)
        };
        self.record_alloc_us(started);

        tracing::info!(
            slab_index,
            slab_mb = self.slab_size >> 20,
            total_slabs,
            max_slabs = self.max_slabs,
            alloc_us = started.elapsed().as_micros() as u64,
            "rebar_arena: grew RebarSlabPool by 1 GPU_UPLOAD slab (sync)"
        );

        Some(RebarSlice {
            slab_index,
            offset,
            size: aligned,
            requested_size: size,
            cpu_ptr,
            gpu_va,
            buffer: slice_buffer,
        })
    }

    /// Allocates a `64 KiB`-aligned slice on an explicit D3D12 `device`, lazily
    /// growing up to `max_slabs` while strictly respecting `local_mem` `<= 86%`.
    /// Never holds `self.slabs` across D3D12 `CreateHeap`/`Map`.
    pub fn alloc_on(
        &self,
        device: &ID3D12Device,
        local_mem: Option<(u64, u64)>,
        size: u64,
    ) -> Option<RebarSlice> {
        self.alloc_with_builder(size, local_mem, |slab_bytes| {
            let (heap, buffer, cpu_base, gpu_base) =
                create_rebar_heap_and_buffer(device, slab_bytes, "pool4-slab")?;
            Some(RebarSlab {
                _heap: Some(heap),
                buffer,
                cpu_base,
                gpu_base,
                size: slab_bytes,
                free: FreeRanges::new(slab_bytes),
                used_bytes: 0,
                unmap_on_drop: true,
            })
        })
    }

    /// Pre-warms slabs up to `target_slabs` on `device` while respecting `local_mem`
    /// `<= 86%` and `max_slabs`, never holding `self.slabs` across `CreateHeap`/`Map`.
    /// Returns the number of slabs newly created.
    pub fn prewarm_on(
        &self,
        device: &ID3D12Device,
        mut local_mem: Option<(u64, u64)>,
        target_slabs: usize,
    ) -> usize {
        let target = target_slabs.min(self.max_slabs);
        let mut added = 0usize;
        while self.slab_count.load(Ordering::Acquire) < target {
            if let Some((budget, used)) = local_mem
                && !local_vram_fits(budget, used, self.slab_size)
            {
                break;
            }
            let _grow = self.grow_lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.slab_count.load(Ordering::Acquire) >= target {
                break;
            }
            // `self.slabs` is NOT held during `create_rebar_heap_and_buffer`!
            let started = Instant::now();
            let Some((heap, buffer, cpu_base, gpu_base)) =
                create_rebar_heap_and_buffer(device, self.slab_size, "pool4-prewarm")
            else {
                break;
            };
            let fresh = RebarSlab {
                _heap: Some(heap),
                buffer,
                cpu_base,
                gpu_base,
                size: self.slab_size,
                free: FreeRanges::new(self.slab_size),
                used_bytes: 0,
                unmap_on_drop: true,
            };
            let (slab_index, total_slabs) = {
                let mut slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
                let idx = slabs.len();
                slabs.push(fresh);
                let total = slabs.len();
                self.slab_count.store(total, Ordering::Release);
                self.allocated_bytes.fetch_add(self.slab_size, Ordering::Relaxed);
                self.async_grows.fetch_add(1, Ordering::Relaxed);
                (idx, total)
            };
            added += 1;
            if let Some((_, ref mut used)) = local_mem {
                *used = used.saturating_add(self.slab_size);
            }
            tracing::info!(
                slab_index,
                slab_mb = self.slab_size >> 20,
                total_slabs,
                max_slabs = self.max_slabs,
                create_us = started.elapsed().as_micros() as u64,
                "rebar_arena: pre-warmed 1 GPU_UPLOAD slab"
            );
        }
        added
    }

    /// Allocates a slice on the global host D3D12 device, triggering asynchronous
    /// background pre-warming on first init and whenever committed free space drops
    /// below [`REBAR_PREWARM_LOW_WATER_BYTES`] (`64 MiB`).
    pub fn alloc(&self, size: u64) -> Option<RebarSlice> {
        let host = crate::host::host()?;
        let local_mem = host.video_memory().map(|[budget, used, ..]| (budget, used));
        let slice = self.alloc_on(&host.device, local_mem, size);
        if slice.is_some() {
            self.maybe_request_bg_prewarm();
            self.maybe_log_summary();
        }
        slice
    }

    /// Triggers background pre-warming of initial slabs on first Pool-4 use and
    /// of the next slab whenever free bytes across committed slabs drop below `64 MiB`.
    fn maybe_request_bg_prewarm(&self) {
        let slabs = self.slab_count.load(Ordering::Acquire);
        if slabs >= self.max_slabs {
            return;
        }
        let mut want = 0usize;
        if !self.prewarm_started.swap(true, Ordering::AcqRel) {
            want = pool4_prewarm_target();
        }
        let committed = self.allocated_bytes.load(Ordering::Relaxed);
        let used = self.used_bytes.load(Ordering::Relaxed);
        let free = committed.saturating_sub(used);
        if free < REBAR_PREWARM_LOW_WATER_BYTES {
            want = want.max(slabs.saturating_add(1));
        }
        let want = want.min(self.max_slabs);
        if want > slabs {
            request_pool4_bg_prewarm(want);
        }
    }

    /// Returns `slice` to its slab's `64 KiB` coalescing free-list.
    /// Caller must ensure all GPU submissions referencing `slice` have retired.
    pub fn free(&self, slice: RebarSlice) {
        let mut slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slab) = slabs.get_mut(slice.slab_index) {
            debug_assert!(slice.offset + slice.size <= slab.size);
            slab.free.free(slice.offset, slice.size);
            slab.used_bytes = slab.used_bytes.saturating_sub(slice.size);
            self.used_bytes.fetch_sub(slice.size, Ordering::Relaxed);
            self.frees.fetch_add(1, Ordering::Relaxed);
        }
        drop(slabs);
        drop(slice);
    }

    /// Copies `src` straight into `slice.cpu_ptr` and issues `_mm_sfence()`.
    #[inline]
    pub fn write_slice(&self, slice: &RebarSlice, src: &[u8]) -> usize {
        write_slice(slice, src)
    }

    /// Number of `GPU_UPLOAD` slabs currently alive.
    #[inline]
    pub fn slab_count(&self) -> usize {
        self.slab_count.load(Ordering::Acquire)
    }

    /// Total committed `GPU_UPLOAD` slab bytes alive.
    #[inline]
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes.load(Ordering::Relaxed)
    }

    /// Active slice bytes currently checked out of the pool.
    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Relaxed)
    }

    /// True when checked-out Pool-4 bytes reach `>= 85%` of the pool's maximum capacity.
    #[inline]
    pub fn is_pressured(&self) -> bool {
        let cap = self.slab_size.saturating_mul(self.max_slabs as u64);
        cap > 0 && self.used_bytes.load(Ordering::Relaxed) >= (cap / 100) * 85
    }

    /// Returns a point-in-time snapshot of pool telemetry counters.
    pub fn stats(&self) -> RebarPoolStats {
        RebarPoolStats {
            slabs: self.slab_count(),
            max_slabs: self.max_slabs,
            used_bytes: self.used_bytes(),
            allocated_bytes: self.allocated_bytes(),
            allocs: self.allocs.load(Ordering::Relaxed),
            frees: self.frees.load(Ordering::Relaxed),
            alloc_us_max: self.alloc_us_max.load(Ordering::Relaxed),
            sync_grows: self.sync_grows.load(Ordering::Relaxed),
            async_grows: self.async_grows.load(Ordering::Relaxed),
            cpu_read_guards_hit: cpu_read_guards_hit(),
        }
    }

    /// Logs a concise `rebar_arena` summary at most once every 30s when active.
    pub fn maybe_log_summary(&self) {
        if self.slab_count() == 0 && cpu_read_guards_hit() == 0 {
            return;
        }
        let now = crate::host::coarse_ms();
        let prev = self.last_log_ms.load(Ordering::Relaxed);
        if prev != 0 && now.saturating_sub(prev) < REBAR_SUMMARY_INTERVAL_MS {
            return;
        }
        if self
            .last_log_ms
            .compare_exchange(prev, now.max(1), Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let st = self.stats();
        let alloc_us_max = self.alloc_us_max.swap(0, Ordering::Relaxed);
        tracing::info!(
            slabs = format_args!("{}/{}", st.slabs, st.max_slabs),
            used_mb = st.used_bytes >> 20,
            committed_mb = st.allocated_bytes >> 20,
            allocs = st.allocs,
            frees = st.frees,
            alloc_us_max,
            sync_grows = st.sync_grows,
            async_grows = st.async_grows,
            cpu_read_guards_hit = st.cpu_read_guards_hit,
            "rebar_arena: summary"
        );
    }
}

/// Persistent single background pre-warmer for [`POOL4_SLABS`] so slab growth
/// (`CreateHeap(256 MiB)`) executes off hot `victory-list-*` / `victory-submit` threads.
struct Pool4Prewarmer {
    target: Mutex<usize>,
    wake: Condvar,
}

static POOL4_PREWARMER: OnceLock<&'static Pool4Prewarmer> = OnceLock::new();

fn request_pool4_bg_prewarm(target_slabs: usize) {
    let pw = *POOL4_PREWARMER.get_or_init(|| {
        let state: &'static Pool4Prewarmer = Box::leak(Box::new(Pool4Prewarmer {
            target: Mutex::new(0),
            wake: Condvar::new(),
        }));
        let _ = std::thread::Builder::new()
            .name("victory-rebar-prewarm".into())
            .spawn(move || {
                loop {
                    let want = {
                        let mut guard = state.target.lock().unwrap_or_else(|e| e.into_inner());
                        while *guard <= POOL4_SLABS.slab_count() {
                            guard = state.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        *guard
                    };
                    let Some(host) = crate::host::host() else {
                        // Reset target until host device exists.
                        let mut guard = state.target.lock().unwrap_or_else(|e| e.into_inner());
                        *guard = POOL4_SLABS.slab_count();
                        continue;
                    };
                    let local_mem = host.video_memory().map(|[budget, used, ..]| (budget, used));
                    let added = POOL4_SLABS.prewarm_on(&host.device, local_mem, want);
                    if added == 0 {
                        // VRAM ceiling or adapter limit reached: back off until next wake.
                        let mut guard = state.target.lock().unwrap_or_else(|e| e.into_inner());
                        if *guard == want {
                            *guard = POOL4_SLABS.slab_count();
                        }
                    }
                }
            });
        state
    });
    let mut guard = pw.target.lock().unwrap_or_else(|e| e.into_inner());
    if target_slabs > *guard {
        *guard = target_slabs;
        pw.wake.notify_one();
    }
}

/// Global Pool-4 `Op-2` (`GPU_ARENA`-only) ReBAR slab pool (`VICTORY_REBAR_POOL4=1`).
static POOL4_SLABS: LazyLock<RebarSlabPool> = LazyLock::new(RebarSlabPool::new);

/// Allocates a Pool-4 `Op-2` slice from the global `RebarSlabPool`.
pub fn alloc_pool4_slice(size: u64) -> Option<RebarSlice> {
    POOL4_SLABS.alloc(size)
}

/// Frees a Pool-4 `Op-2` slice back to the global `RebarSlabPool`.
pub fn free_pool4_slice(slice: RebarSlice) {
    POOL4_SLABS.free(slice);
}

/// Total `GPU_UPLOAD` bytes committed by the global Pool-4 `RebarSlabPool`.
#[inline]
pub fn pool4_allocated_bytes() -> u64 {
    POOL4_SLABS.allocated_bytes()
}

/// Active slice bytes checked out of the global Pool-4 `RebarSlabPool`.
#[inline]
pub fn pool4_used_bytes() -> u64 {
    POOL4_SLABS.used_bytes()
}

/// True when Pool-4 ReBAR checked-out bytes reach `>= 85%` of the pool's hard cap.
#[inline]
pub fn pool4_is_pressured() -> bool {
    POOL4_SLABS.is_pressured()
}

/// Logs the 30-second `rebar_arena` summary if due.
#[inline]
pub fn log_pool4_summary_if_due() {
    POOL4_SLABS.maybe_log_summary();
}

/// Point-in-time telemetry snapshot for the global Pool-4 `RebarSlabPool`.
#[inline]
pub fn pool4_stats() -> RebarPoolStats {
    POOL4_SLABS.stats()
}

#[cfg(test)]
static DIRECT_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Test helper: publishes a synthetic Slot-2 direct ReBAR region into
/// `REBAR_DIRECT_REGIONS[slot_idx]` under `DIRECT_TEST_LOCK`, runs `f`, and
/// clears the slot cleanly (even on unwind via drop guard).
#[cfg(test)]
pub(crate) fn test_with_synthetic_direct_region<R>(
    cpu_base: u64,
    size: u64,
    gpu_base: u64,
    f: impl FnOnce() -> R,
) -> R {
    struct Guard(usize);
    impl Drop for Guard {
        fn drop(&mut self) {
            let s = &REBAR_DIRECT_REGIONS[self.0];
            s.cpu_base.store(0, Ordering::Release);
            s.generation.fetch_add(2, Ordering::Release);
            REBAR_DIRECT_COUNT.fetch_sub(1, Ordering::Release);
        }
    }
    let _lock = DIRECT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let idx = REBAR_DIRECT_REGIONS
        .iter()
        .position(|s| s.cpu_base.load(Ordering::Acquire) == 0)
        .expect("free direct slot for test");
    let s = &REBAR_DIRECT_REGIONS[idx];
    let g = (s.generation.load(Ordering::Relaxed) + 2) & !1;
    s.cpu_end.store(cpu_base + size, Ordering::Relaxed);
    s.gpu_base.store(gpu_base, Ordering::Relaxed);
    s.size.store(size, Ordering::Relaxed);
    s.generation.store(g, Ordering::Release);
    s.cpu_base.store(cpu_base, Ordering::Release);
    REBAR_DIRECT_COUNT.fetch_add(1, Ordering::Release);
    let _cleanup = Guard(idx);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::mem::ManuallyDrop;
    use std::path::PathBuf;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, PCSTR, s};

    /// Compute shader that reads `num_dwords` u32s from `ByteAddressBuffer t0`
    /// and verifies `got == seed ^ (idx * 0x85EBCA6Bu)`, accumulating mismatch
    /// count into `u0[0]` and sampled XOR checksum into `u0[4]`.
    const VERIFY_CS_HLSL: &str = r#"
    #define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

    cbuffer Params : register(b0) {
        uint num_dwords;
        uint seed;
        uint pad0;
        uint pad1;
    };

    ByteAddressBuffer src_buf : register(t0);
    RWByteAddressBuffer out_buf : register(u0);

    [RootSignature(RS)]
    [numthreads(256, 1, 1)]
    void main(uint3 dtid : SV_DispatchThreadID) {
        uint idx = dtid.x;
        if (idx >= num_dwords) {
            return;
        }
        uint got = src_buf.Load(idx * 4u);
        uint expected = seed ^ (idx * 0x85EBCA6Bu);
        if (got != expected) {
            uint prev;
            out_buf.InterlockedAdd(0u, 1u, prev);
        }
        if ((idx & 255u) == 0u) {
            uint prev;
            out_buf.InterlockedXor(4u, got, prev);
        }
    }
    "#;

    struct LiveGpu {
        name: String,
        _factory: Option<ID3D12DeviceFactory>,
        adapter: IDXGIAdapter3,
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        event: HANDLE,
        fence_val: u64,
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
    }

    impl Drop for LiveGpu {
        fn drop(&mut self) {
            // SAFETY: close test fence event handle.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }

    impl LiveGpu {
        fn open_hardware() -> Option<Self> {
            // SAFETY: standard DXGI + D3D12 hardware adapter probe.
            unsafe {
                let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter1: IDXGIAdapter1 = factory
                    .EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
                    .or_else(|_| factory.EnumAdapters1(0))
                    .ok()?;
                let desc = adapter1.GetDesc1().ok()?;
                if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                    return None;
                }
                let name_end = desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..name_end]);
                let adapter: IDXGIAdapter3 = adapter1.cast().ok()?;

                let mut dev_factory: Option<ID3D12DeviceFactory> = None;
                let mut device: Option<ID3D12Device> = None;

                // Prefer Agility SDK 1.620 when staged beside the workspace launcher.
                let agility_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("..")
                    .join("..")
                    .join("..")
                    .join("VIctory-Launcher")
                    .join("D3D12");
                if agility_dir.join("D3D12Core.dll").exists() {
                    let dir_str = agility_dir
                        .canonicalize()
                        .unwrap_or(agility_dir)
                        .to_string_lossy()
                        .into_owned();
                    let clean = dir_str.strip_prefix(r"\\?\").unwrap_or(&dir_str).to_owned();
                    if let Ok(c_dir) = CString::new(clean) {
                        let mut cfg: Option<ID3D12SDKConfiguration1> = None;
                        if D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut cfg).is_ok()
                            && let Some(cfg) = cfg
                            && let Ok(df) = cfg.CreateDeviceFactory::<_, ID3D12DeviceFactory>(
                                620,
                                PCSTR(c_dir.as_ptr().cast()),
                            )
                            && df.CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_ok()
                        {
                            dev_factory = Some(df);
                        }
                    }
                }
                if device.is_none() {
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                }
                let device = device?;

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

                let bytes = crate::host::compile(VERIFY_CS_HLSL, s!("main"), s!("cs_5_1")).ok()?;
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &bytes).ok()?;
                let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: ManuallyDrop::new(Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                };
                let pso: ID3D12PipelineState = device.CreateComputePipelineState(&pso_desc).ok()?;
                let _ = ManuallyDrop::into_inner(pso_desc.pRootSignature);

                Some(Self {
                    name,
                    _factory: dev_factory,
                    adapter,
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    event,
                    fence_val: 0,
                    root,
                    pso,
                })
            }
        }

        fn local_mem(&self) -> (u64, u64) {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: valid DXGI memory query.
            if unsafe {
                self.adapter
                    .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            }
            .is_ok()
            {
                (info.Budget, info.CurrentUsage)
            } else {
                (0, 0)
            }
        }

        fn verify_rebar_gpu_va(&mut self, src_gpu_va: u64, num_dwords: u32, seed: u32) -> (u32, u32) {
            let make_buf = |heap_type: D3D12_HEAP_TYPE,
                            flags: D3D12_RESOURCE_FLAGS,
                            state: D3D12_RESOURCE_STATES| {
                let props = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Alignment: 0,
                    Width: 256,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                };
                let mut res: Option<ID3D12Resource> = None;
                // SAFETY: small test buffer creation.
                unsafe {
                    self.device
                        .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
                        .expect("create verify buf");
                }
                res.expect("verify buf")
            };

            let zero_up = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let out_uav = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let readback = make_buf(
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );

            // SAFETY: map and zero the 256-byte upload buffer.
            unsafe {
                let mut p: *mut c_void = std::ptr::null_mut();
                zero_up.Map(0, None, Some(&mut p)).expect("map zero_up");
                std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
                zero_up.Unmap(0, None);
            }

            let out_va = unsafe { out_uav.GetGPUVirtualAddress() };
            let params: [u32; 4] = [num_dwords, seed, 0, 0];

            // SAFETY: synchronous single-shot command list execution.
            unsafe {
                self.allocator.Reset().expect("allocator reset");
                self.list.Reset(&self.allocator, None).expect("list reset");
                self.list.CopyBufferRegion(&out_uav, 0, &zero_up, 0, 256);
                self.list.ResourceBarrier(&[crate::host::transition(
                    &out_uav,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                self.list.SetComputeRootSignature(&self.root);
                self.list.SetPipelineState(&self.pso);
                self.list
                    .SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                self.list.SetComputeRootShaderResourceView(1, src_gpu_va);
                self.list.SetComputeRootUnorderedAccessView(2, out_va);
                self.list.Dispatch(num_dwords.div_ceil(256), 1, 1);
                self.list.ResourceBarrier(&[crate::host::transition(
                    &out_uav,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                self.list.CopyBufferRegion(&readback, 0, &out_uav, 0, 256);
                self.list.Close().expect("list close");

                let cmd: ID3D12CommandList = self.list.cast().expect("cast list");
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.fence_val += 1;
                self.queue.Signal(&self.fence, self.fence_val).expect("signal");
                self.fence
                    .SetEventOnCompletion(self.fence_val, self.event)
                    .expect("event");
                WaitForSingleObject(self.event, INFINITE);
                self.device
                    .GetDeviceRemovedReason()
                    .expect("device must not be removed");

                let mut p: *mut c_void = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut p)).expect("map readback");
                let words = std::slice::from_raw_parts(p.cast::<u32>(), 2);
                let res = (words[0], words[1]);
                readback.Unmap(0, None);
                res
            }
        }
    }

    fn build_pattern(num_dwords: usize, seed: u32) -> (Vec<u8>, u32) {
        let mut bytes = vec![0u8; num_dwords * 4];
        let mut expected_xor = 0u32;
        for i in 0..num_dwords {
            let val = seed ^ (i as u32).wrapping_mul(0x85EB_CA6B);
            bytes[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
            if (i & 255) == 0 {
                expected_xor ^= val;
            }
        }
        (bytes, expected_xor)
    }

    #[test]
    fn lookup_rebar_va_o1_math_and_bounds() {
        let _guard = DIRECT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(lookup_rebar_va(0x9_48a0_0000), None);

        // Publish two synthetic regions directly into slots 0 and 1.
        let r0_cpu = 0x0000_019c_0000_0000u64;
        let r0_size = 512u64 << 20;
        let r0_gpu = 0x0000_0004_0000_0000u64;

        let r1_cpu = 0x0000_0200_1000_0000u64;
        let r1_size = 1280u64 << 20;
        let r1_gpu = 0x0000_0008_4000_0000u64;

        let publish = |idx: usize, cpu: u64, size: u64, gpu: u64| {
            let s = &REBAR_DIRECT_REGIONS[idx];
            let g = (s.generation.load(Ordering::Relaxed) + 2) & !1;
            s.cpu_end.store(cpu + size, Ordering::Relaxed);
            s.gpu_base.store(gpu, Ordering::Relaxed);
            s.size.store(size, Ordering::Relaxed);
            s.generation.store(g, Ordering::Release);
            s.cpu_base.store(cpu, Ordering::Release);
            REBAR_DIRECT_COUNT.fetch_add(1, Ordering::Release);
        };
        let clear = |idx: usize| {
            let s = &REBAR_DIRECT_REGIONS[idx];
            s.cpu_base.store(0, Ordering::Release);
            s.generation.fetch_add(2, Ordering::Release);
            REBAR_DIRECT_COUNT.fetch_sub(1, Ordering::Release);
        };

        publish(0, r0_cpu, r0_size, r0_gpu);
        publish(1, r1_cpu, r1_size, r1_gpu);

        // Exact base, middle, end-1, and out-of-bounds checks.
        assert_eq!(lookup_rebar_va(r0_cpu - 1), None);
        assert_eq!(lookup_rebar_va(r0_cpu), Some((r0_gpu, r0_size)));
        assert_eq!(
            lookup_rebar_va(r0_cpu + 0x1234_5000),
            Some((r0_gpu + 0x1234_5000, r0_size - 0x1234_5000))
        );
        assert_eq!(lookup_rebar_va(r0_cpu + r0_size - 1), Some((r0_gpu + r0_size - 1, 1)));
        assert_eq!(lookup_rebar_va(r0_cpu + r0_size), None);

        assert_eq!(lookup_rebar_va(r1_cpu), Some((r1_gpu, r1_size)));
        assert_eq!(
            lookup_rebar_va(r1_cpu + (100 << 20)),
            Some((r1_gpu + (100 << 20), r1_size - (100 << 20)))
        );
        assert_eq!(lookup_rebar_va(r1_cpu + r1_size), None);

        clear(0);
        assert_eq!(lookup_rebar_va(r0_cpu), None);
        assert_eq!(lookup_rebar_va(r1_cpu), Some((r1_gpu, r1_size)));

        clear(1);
        assert_eq!(lookup_rebar_va(r1_cpu), None);
        assert_eq!(REBAR_DIRECT_COUNT.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn rejects_single_alloc_over_2048_mib_and_enforces_86_pct_ceiling() {
        assert_eq!(MAX_SINGLE_REBAR_ALLOC_BYTES, 2048 << 20);
        assert_eq!(MAX_LOCAL_VRAM_PERCENT, 86);

        assert!(check_single_rebar_alloc_size(0).is_err());
        assert!(check_single_rebar_alloc_size(64 << 10).is_ok());
        assert!(check_single_rebar_alloc_size(2048 << 20).is_ok());
        assert!(check_single_rebar_alloc_size((2048 << 20) + 1).is_err());
        assert!(check_single_rebar_alloc_size(4096 << 20).is_err());

        // `alloc_rebar_direct` MUST reject >2048 MiB immediately before touching D3D12.
        assert!(alloc_rebar_direct((2048usize << 20) + 65536).is_none());
        assert!(alloc_rebar_direct(4096usize << 20).is_none());
        assert!(alloc_rebar_direct(0).is_none());

        // `RebarSlabPool::with_geometry` rejects slabs or totals >2048 MiB.
        assert!(RebarSlabPool::with_geometry(4096 << 20, 1).is_none());
        assert!(RebarSlabPool::with_geometry(512 << 20, 5).is_none());
        assert!(RebarSlabPool::with_geometry(256 << 20, 9).is_none());
        assert!(RebarSlabPool::with_geometry(256 << 20, 8).is_some());

        // DXGI LOCAL <= 86% guard: 15,569 MiB budget -> 86% = ~13,389 MiB.
        let budget = 15_569u64 << 20;
        let cap = (budget / 100) * 86;
        assert!(local_vram_fits(budget, cap - (256 << 20), 256 << 20));
        assert!(!local_vram_fits(budget, cap - (128 << 20), 256 << 20));
        assert!(local_vram_fits(0, 100 << 20, 256 << 20));
    }

    #[test]
    fn free_ranges_best_fit_alignment_and_coalescing() {
        let mut fr = FreeRanges::new(16 << 20);
        let a = fr.alloc_best_fit(4 << 20, REBAR_SLICE_ALIGN).unwrap();
        let b = fr.alloc_best_fit(2 << 20, REBAR_SLICE_ALIGN).unwrap();
        let c = fr.alloc_best_fit(4 << 20, REBAR_SLICE_ALIGN).unwrap();
        assert_eq!((a, b, c), (0, 4 << 20, 6 << 20));

        // Free `a` (4 MiB) and `c` (4 MiB); remaining tail is 6 MiB.
        fr.free(a, 4 << 20);
        fr.free(c, 4 << 20);
        assert_eq!(fr.span_count(), 2); // [0..4M) and [6M..16M) (c coalesced with tail!)

        // A 2 MiB alloc picks best-fit [0..4M) rather than splitting [6M..16M).
        let d = fr.alloc_best_fit(2 << 20, REBAR_SLICE_ALIGN).unwrap();
        assert_eq!(d, 0);

        // Free everything and verify complete coalescing back to 1 span of 16 MiB.
        fr.free(d, 2 << 20);
        fr.free(b, 2 << 20);
        assert_eq!(fr.span_count(), 1);
        assert_eq!(fr.free_bytes(), 16 << 20);
    }

    #[test]
    fn live_rx6800_rebar_slab_pool_and_direct_region_coherency() {
        let _guard = DIRECT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut gpu) = LiveGpu::open_hardware() else {
            eprintln!("[skip] no hardware D3D12 adapter present");
            return;
        };
        let supported = gpu_upload_heap_supported(&gpu.device);
        let (budget, used) = gpu.local_mem();
        println!(
            "[rebar_arena] Adapter={} | GPUUploadHeapSupported={} | LOCAL={}/{} MiB",
            gpu.name,
            supported,
            used >> 20,
            budget >> 20
        );
        if !supported {
            eprintln!("[skip] adapter {} does not report GPUUploadHeapSupported", gpu.name);
            return;
        }

        // 1. Test `RebarSlabPool`: alloc -> write_slice (+ _mm_sfence) -> live CS readback -> free & reuse.
        let pool = RebarSlabPool::with_geometry(16 << 20, 4).expect("valid 16 MiB x 4 test pool");
        let slice_a = pool
            .alloc_on(&gpu.device, Some((budget, used)), 4 << 20)
            .expect("alloc slice_a 4 MiB");
        let slice_b = pool
            .alloc_on(&gpu.device, Some((budget, used)), 2 << 20)
            .expect("alloc slice_b 2 MiB");
        assert_eq!(pool.slab_count(), 1);
        assert_eq!(slice_a.offset, 0);
        assert_eq!(slice_b.offset, 4 << 20);
        assert_eq!(slice_b.gpu_va, slice_a.gpu_va + (4 << 20));
        assert_eq!(slice_b.cpu_ptr as usize, slice_a.cpu_ptr as usize + (4 << 20));

        let dwords_a = (4 << 20) / 4;
        let dwords_b = (2 << 20) / 4;
        let seed_a = 0xA1B2_C3D4u32;
        let seed_b = 0x55AA_1337u32;
        let (pat_a, xor_a) = build_pattern(dwords_a, seed_a);
        let (pat_b, xor_b) = build_pattern(dwords_b, seed_b);

        assert_eq!(pool.write_slice(&slice_a, &pat_a), pat_a.len());
        assert_eq!(pool.write_slice(&slice_b, &pat_b), pat_b.len());

        let (mis_a, got_xor_a) = gpu.verify_rebar_gpu_va(slice_a.gpu_va, dwords_a as u32, seed_a);
        assert_eq!(mis_a, 0, "slice_a live GPU CS readback mismatches");
        assert_eq!(got_xor_a, xor_a, "slice_a live GPU CS XOR mismatch");

        let (mis_b, got_xor_b) = gpu.verify_rebar_gpu_va(slice_b.gpu_va, dwords_b as u32, seed_b);
        assert_eq!(mis_b, 0, "slice_b live GPU CS readback mismatches");
        assert_eq!(got_xor_b, xor_b, "slice_b live GPU CS XOR mismatch");

        println!(
            "[rebar_arena] RebarSlabPool pass 1: slice_a (4 MiB) 0 mismatches xor=0x{got_xor_a:08x}, slice_b (2 MiB) 0 mismatches xor=0x{got_xor_b:08x}"
        );

        // Free `slice_a` and reallocate `slice_c` of identical 4 MiB size -> must reuse offset 0 in slab 0.
        let orig_slab = slice_a.slab_index;
        let orig_off = slice_a.offset;
        pool.free(slice_a);
        assert_eq!(pool.used_bytes(), 2 << 20);

        let slice_c = pool
            .alloc_on(&gpu.device, Some((budget, used)), 4 << 20)
            .expect("reuse slice_c 4 MiB");
        assert_eq!(pool.slab_count(), 1, "reuse must NOT grow a second slab");
        assert_eq!(slice_c.slab_index, orig_slab);
        assert_eq!(slice_c.offset, orig_off);

        let seed_c = 0xDEAD_BEEFu32;
        let (pat_c, xor_c) = build_pattern(dwords_a, seed_c);
        assert_eq!(pool.write_slice(&slice_c, &pat_c), pat_c.len());

        let (mis_c, got_xor_c) = gpu.verify_rebar_gpu_va(slice_c.gpu_va, dwords_a as u32, seed_c);
        assert_eq!(mis_c, 0, "reused slice_c live GPU CS readback mismatches");
        assert_eq!(got_xor_c, xor_c, "reused slice_c live GPU CS XOR mismatch");
        println!(
            "[rebar_arena] RebarSlabPool reuse pass: slice_c reused slab={orig_slab} off={orig_off:#x}, 0 mismatches xor=0x{got_xor_c:08x}"
        );

        pool.free(slice_b);
        pool.free(slice_c);
        assert_eq!(pool.used_bytes(), 0);
        drop(pool);

        // 2. Test Part A `alloc_rebar_direct_on` -> `lookup_rebar_va` -> write + sfence -> live CS readback -> `free_rebar_direct`.
        let direct_size = 64usize << 20;
        let direct_ptr = alloc_rebar_direct_on(&gpu.device, Some((budget, used)), direct_size)
            .expect("alloc_rebar_direct_on 64 MiB");
        let direct_va = direct_ptr as u64;
        let (gpu_base, avail) = lookup_rebar_va(direct_va).expect("direct region must resolve");
        assert_eq!(avail, direct_size as u64);

        let test_off = 16u64 << 20;
        let (gpu_mid, avail_mid) =
            lookup_rebar_va(direct_va + test_off).expect("direct mid VA must resolve");
        assert_eq!(gpu_mid, gpu_base + test_off);
        assert_eq!(avail_mid, direct_size as u64 - test_off);

        let seed_d = 0xCAFE_BABEu32;
        let dwords_d = (4 << 20) / 4;
        let (pat_d, xor_d) = build_pattern(dwords_d, seed_d);
        // SAFETY: `direct_ptr + test_off` is mapped for `direct_size - test_off >= 4 MiB`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pat_d.as_ptr(),
                direct_ptr.add(test_off as usize),
                pat_d.len(),
            );
        }
        sfence();

        let (mis_d, got_xor_d) = gpu.verify_rebar_gpu_va(gpu_mid, dwords_d as u32, seed_d);
        assert_eq!(mis_d, 0, "direct ReBAR region live GPU CS readback mismatches");
        assert_eq!(got_xor_d, xor_d, "direct ReBAR region live GPU CS XOR mismatch");
        println!(
            "[rebar_arena] Direct ReBAR 64 MiB region: cpu=0x{direct_va:x} gpu=0x{gpu_base:x}, mid+16MiB 0 mismatches xor=0x{got_xor_d:08x}"
        );

        assert!(free_rebar_direct(direct_ptr));
        assert!(!free_rebar_direct(direct_ptr));
        assert_eq!(lookup_rebar_va(direct_va), None);
    }

    #[test]
    fn read_wc_nt_matches_exact_bytes_across_alignments_and_sizes() {
        let mut src = vec![0u8; 4096];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 37) ^ (i >> 3) ^ 0xA5) as u8;
        }
        for &offset in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33] {
            for &len in &[0usize, 1, 7, 16, 31, 32, 63, 127, 128, 255, 513, 2048] {
                let mut dst = vec![0xCCu8; len];
                // SAFETY: non-overlapping slices within bounds.
                unsafe {
                    read_wc_nt(dst.as_mut_ptr(), src.as_ptr().add(offset), len);
                }
                assert_eq!(
                    &dst[..],
                    &src[offset..offset + len],
                    "read_wc_nt mismatch at offset={offset} len={len}"
                );
            }
        }
    }

    #[test]
    fn slab_pool_never_holds_slabs_lock_across_heap_creation_and_reuses_cleanly() {
        let _guard = DIRECT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gpu) = LiveGpu::open_hardware() else {
            eprintln!("[skip] no hardware D3D12 adapter present");
            return;
        };
        if !gpu_upload_heap_supported(&gpu.device) {
            eprintln!("[skip] adapter {} does not report GPUUploadHeapSupported", gpu.name);
            return;
        }
        let (budget, used) = gpu.local_mem();
        let pool = RebarSlabPool::with_geometry(16 << 20, 4).expect("valid 16 MiB x 4 pool");

        // 1. Pre-warm 1 slab cleanly; verify `async_grows == 1`, `sync_grows == 0`.
        let added = pool.prewarm_on(&gpu.device, Some((budget, used)), 1);
        assert_eq!(added, 1);
        assert_eq!(pool.slab_count(), 1);
        assert_eq!(pool.stats().async_grows, 1);
        assert_eq!(pool.stats().sync_grows, 0);

        // 2. Allocate 16 MiB out of pre-warmed slab 0 -> zero sync grows!
        let s0 = pool
            .alloc_on(&gpu.device, Some((budget, used)), 16 << 20)
            .expect("fill prewarmed slab 0");
        assert_eq!(s0.slab_index, 0);
        assert_eq!(pool.stats().sync_grows, 0);
        assert_eq!(pool.stats().allocs, 1);

        // 3. Force a slab growth via `alloc_with_builder` and PROVE `pool.slabs`
        //    is UNLOCKED during heap creation (concurrent `alloc` / `free` cannot block).
        let saw_unlocked = AtomicBool::new(false);
        let s1 = pool
            .alloc_with_builder(4 << 20, Some((budget, used)), |slab_bytes| {
                // If `pool.slabs` were held here, `try_lock()` would fail (`WouldBlock`)!
                let guard = pool.slabs.try_lock();
                assert!(
                    guard.is_ok(),
                    "RebarSlabPool MUST NOT hold `slabs` mutex across CreateHeap/Map!"
                );
                saw_unlocked.store(true, Ordering::Release);
                drop(guard);
                let (heap, buffer, cpu_base, gpu_base) =
                    create_rebar_heap_and_buffer(&gpu.device, slab_bytes, "test-lock-free")?;
                Some(RebarSlab {
                    _heap: Some(heap),
                    buffer,
                    cpu_base,
                    gpu_base,
                    size: slab_bytes,
                    free: FreeRanges::new(slab_bytes),
                    used_bytes: 0,
                    unmap_on_drop: true,
                })
            })
            .expect("grow slab 1 via builder");
        assert!(saw_unlocked.load(Ordering::Acquire));
        assert_eq!(s1.slab_index, 1);
        assert_eq!(pool.slab_count(), 2);
        assert_eq!(pool.stats().sync_grows, 1);

        // 4. Free `s0` and `s1` and verify clean reuse without growing slab 2.
        pool.free(s0);
        pool.free(s1);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.stats().frees, 2);

        let s2 = pool
            .alloc_on(&gpu.device, Some((budget, used)), 8 << 20)
            .expect("reuse freed slab 0");
        assert_eq!(s2.slab_index, 0);
        assert_eq!(s2.offset, 0);
        assert_eq!(pool.slab_count(), 2, "reuse must not grow a third slab");
        pool.free(s2);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.stats().allocs, 3);
        assert_eq!(pool.stats().frees, 3);
    }
}
