//! DXR 1.1 Hardware Ray Tracing foundation: `VICTORY_RT_MODE` switch,
//! `RtasRegistry`, lazy GPU-only `DEFAULT` sub-heap (`576–640 MiB` budget,
//! `0 B` Host RAM), Rockstar geometry canonicalization, and FXC-safe `cs_5_1`
//! compute shaders (`RTAS_UNPACK_HLSL` and `TLAS_PATCH_HLSL`).
//!
//! When `VICTORY_RT_MODE=off` (default), this module allocates zero VRAM,
//! zero Host RAM, and zero D3D12 resources.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_IEEE_STRICTNESS, D3DCompile};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D::ID3DBlob;
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::*;
#[cfg(windows)]
use windows::core::{Interface, PCSTR};

/// DXR acceleration structure & scratch alignment (256 bytes).
pub const AS_ALIGN: u64 = 256;

/// Default per-chunk size for the lazy GPU-only `DEFAULT` DXR sub-heap (64 MiB).
pub const DEFAULT_SUBHEAP_CHUNK_BYTES: u64 = 64 << 20;

/// Maximum GPU-only DXR sub-heap budget (`576–640 MiB` verified ceiling, 0 B Host RAM).
pub const MAX_DXR_SUBHEAP_BYTES: u64 = 640 << 20;

/// Soft target DXR sub-heap budget (576 MiB).
pub const TARGET_DXR_SUBHEAP_BYTES: u64 = 576 << 20;

/// Permanent shader-visible RTAS descriptor bank size on `HostHeap`
/// (slot `0` = null RTAS `Location=0`, slots `1..64` = 3x16 double-buffered live PC TLAS + overflow).
pub const RTAS_BANK_SLOTS: u32 = 64;

/// Transient GPU-only `DEFAULT` unpack & patched-instance ring size (64 MiB, 0 B Host RAM).
pub const UNPACK_RING_BYTES: u64 = 64 << 20;

/// Transient GPU-only `DEFAULT` DXR scratch ring size (64 MiB, 0 B Host RAM).
pub const SCRATCH_RING_BYTES: u64 = 64 << 20;

/// Dedicated Q[3] async compute unpack ring size (48 MiB) + Q[0] TLAS-only unpack ring (16 MiB)
/// so total VRAM stays identical (64 MiB) with zero cross-queue ring state sharing.
pub const Q3_UNPACK_RING_BYTES: u64 = 48 << 20;
pub const Q0_ASYNC_UNPACK_RING_BYTES: u64 = 16 << 20;

/// Dedicated Q[3] async compute scratch ring size (48 MiB) + Q[0] TLAS-only scratch ring (16 MiB)
/// so total VRAM stays identical (64 MiB) with zero cross-queue ring state sharing.
pub const Q3_SCRATCH_RING_BYTES: u64 = 48 << 20;
pub const Q0_ASYNC_SCRATCH_RING_BYTES: u64 = 16 << 20;

/// Minimum frames an uncompacted/displaced BLAS slice stays pinned after compaction/replacement
/// before its sub-heap memory may be reused (`0` GPU UAF against in-flight TLASes / `RayQuery`).
pub const BLAS_RETIRE_MIN_FRAMES: u64 = 4;

/// Minimum subsequent GPU-landed TLAS rebuilds required before a displaced BLAS slice may be reused.
pub const BLAS_RETIRE_MIN_TLAS_REBUILDS: u64 = 2;

/// Minimum frames a displaced TLAS slice stays pinned before its sub-heap memory may be reused.
pub const TLAS_RETIRE_MIN_FRAMES: u64 = 2;

/// Sub-heap headroom reserved for TLAS rebuilds so compaction bursts never starve TLAS allocation.
pub const SUBHEAP_TLAS_RESERVE_BYTES: u64 = 16 << 20;

/// Default per-frame compaction cap under `VICTORY_RT_PRESET=rt30` (`<= 4/f` tightened for 30+ FPS pacing).
pub const DEFAULT_MAX_COMPACTS_RT30: u32 = 4;

/// Default per-frame compaction cap under `VICTORY_RT_PRESET=full`.
pub const DEFAULT_MAX_COMPACTS_FULL: u32 = 12;

/// Byte offset inside `SLOT_RT_GEOM_TABLE` (`t252`) where `RtGeomRecord[]` begins
/// (`0x0000..0x10000` holds `blas_geom_base[CommittedInstanceIndex]` as `u32[16384]`).
pub const RT_GEOM_RECORDS_OFFSET: u32 = 65_536;

/// Size in bytes of one [`RtGeomRecord`] inside `SLOT_RT_GEOM_TABLE` (`t252`).
pub const RT_GEOM_RECORD_BYTES: u32 = 32;

/// Maximum resident geometry records in `SLOT_RT_GEOM_TABLE` (`t252`, `2 MiB`).
pub const RT_GEOM_MAX_RECORDS: u32 = 65_536;

/// Maximum instances indexed in `blas_geom_base[inst]` (`0x0000..0x10000`).
pub const RT_MAX_TLAS_INSTANCES: u32 = RT_GEOM_RECORDS_OFFSET / 4;

/// Default burst governor cap on heavy BLAS builds per frame under `VICTORY_RT_PRESET=rt30`
/// (tightened to `16/f` to keep p95 build time `<= 1.0 ms`).
pub const DEFAULT_MAX_BLAS_RT30: u32 = 16;

/// Default burst governor cap on heavy BLAS builds per frame under `VICTORY_RT_PRESET=full`
/// (`VICTORY_RT_MAX_BLAS_PER_FRAME`).
pub const DEFAULT_MAX_BLAS_PER_FRAME: u32 = 24;

/// Default secondary-TLAS rebuild stride under `VICTORY_RT_PRESET=rt30` (`1` = rebuild every
/// frame for UAF safety against per-TLAS compaction retirement; set `VICTORY_RT_TLAS_STRIDE=2`
/// to opt in to staggered secondary-TLAS throttling).
pub const DEFAULT_TLAS_STRIDE_RT30: u64 = 1;

/// Default secondary-TLAS rebuild stride under `VICTORY_RT_PRESET=full` (every frame).
pub const DEFAULT_TLAS_STRIDE_FULL: u64 = 1;

/// Upper clamp for `VICTORY_RT_TLAS_STRIDE` (bounds retirement latency).
pub const MAX_TLAS_STRIDE: u64 = 8;

/// Default pending retired BLAS slice backlog above which secondary-TLAS staggering temporarily
/// yields so all TLASes rebuild every frame to drain retired slices promptly.
/// Configurable via `VICTORY_RT_TLAS_STAGGER_BACKLOG` (default `256`).
pub const TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD: usize = 256;

/// Minimum sub-heap free headroom below which secondary-TLAS staggering temporarily yields
/// so all TLASes rebuild every frame to accelerate BLAS retirement (`32 MiB`).
pub const TLAS_STAGGER_MIN_SUBHEAP_FREE_BYTES: u64 = SUBHEAP_TLAS_RESERVE_BYTES * 2;

/// Maximum plausible byte span for a single BLAS geometry buffer lookup (`64 MiB`),
/// preventing corrupt meshlet headers or vertex/index counts from triggering multi-GB allocations.
pub const MAX_RT_GEOM_BUFFER_BYTES: u64 = 64 << 20;

/// Maximum plausible triangle count in a single Rockstar meshlet IB (`4M` triangles = `16 MiB` prims).
const MAX_MESHLET_TRI_DWORDS: u64 = 4 << 20;

/// Page granularity (`64 KiB`) for [`ReadablePageCache`].
pub const READ_CACHE_PAGE_SHIFT: u32 = 16;

/// Byte size of one cached page in [`ReadablePageCache`] (`64 KiB`).
pub const READ_CACHE_PAGE_BYTES: u64 = 1u64 << READ_CACHE_PAGE_SHIFT;

/// `RT-30` quality/performance preset parsed from `VICTORY_RT_PRESET` (`rt30` | `full`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtPreset {
    /// 30 FPS balanced preset (`VICTORY_RT_PRESET=rt30`, default when RT is active).
    Rt30,
    /// Full-fidelity RT preset (`VICTORY_RT_PRESET=full`).
    Full,
}

/// Parses `VICTORY_RT_PRESET` (`rt30` | `full`; defaults to [`RtPreset::Rt30`]).
pub fn parse_rt_preset(value: Option<&str>) -> RtPreset {
    let Some(v) = value else {
        return RtPreset::Rt30;
    };
    if v.trim().eq_ignore_ascii_case("full") {
        RtPreset::Full
    } else {
        RtPreset::Rt30
    }
}

/// Cached process-wide `VICTORY_RT_PRESET` (`rt30` | `full`).
pub fn rt_preset() -> RtPreset {
    static PRESET: OnceLock<RtPreset> = OnceLock::new();
    *PRESET.get_or_init(|| parse_rt_preset(std::env::var("VICTORY_RT_PRESET").ok().as_deref()))
}

/// Parses `VICTORY_RT_TIER` (`0 | 1 | 2`). When unset, defaults to `0` for [`RtPreset::Rt30`]
/// (matching `victory-loader::resolution::effective_rt_tier`) and `2` for [`RtPreset::Full`].
pub fn parse_rt_tier(value: Option<&str>, preset: RtPreset) -> u8 {
    let default = match preset {
        RtPreset::Rt30 => 0,
        RtPreset::Full => 2,
    };
    value
        .and_then(|v| v.trim().parse::<u8>().ok())
        .map_or(default, |t| t.min(2))
}

/// Cached process-wide `VICTORY_RT_TIER` (`0 | 1 | 2`).
pub fn rt_tier() -> u8 {
    static TIER: OnceLock<u8> = OnceLock::new();
    *TIER.get_or_init(|| {
        parse_rt_tier(std::env::var("VICTORY_RT_TIER").ok().as_deref(), rt_preset())
    })
}

/// Parses `VICTORY_RT_MAX_BLAS_PER_FRAME` for a given [`RtPreset`]
/// (defaults to [`DEFAULT_MAX_BLAS_RT30`] = `16` for `Rt30` and [`DEFAULT_MAX_BLAS_PER_FRAME`] = `24`
/// for `Full`, clamped `1..=4096`).
pub fn parse_max_blas_for_preset(value: Option<&str>, preset: RtPreset) -> u32 {
    let default = match preset {
        RtPreset::Rt30 => DEFAULT_MAX_BLAS_RT30,
        RtPreset::Full => DEFAULT_MAX_BLAS_PER_FRAME,
    };
    value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(default, |n| n.clamp(1, 4096))
}

/// Parses `VICTORY_RT_MAX_BLAS_PER_FRAME` (default [`DEFAULT_MAX_BLAS_PER_FRAME`] = `24`, clamped `1..=4096`).
pub fn parse_max_blas_per_frame(value: Option<&str>) -> u32 {
    parse_max_blas_for_preset(value, RtPreset::Full)
}

/// Cached process-wide `VICTORY_RT_MAX_BLAS_PER_FRAME` burst governor cap.
pub fn max_blas_per_frame() -> u32 {
    static CAP: OnceLock<u32> = OnceLock::new();
    *CAP.get_or_init(|| {
        parse_max_blas_for_preset(
            std::env::var("VICTORY_RT_MAX_BLAS_PER_FRAME").ok().as_deref(),
            rt_preset(),
        )
    })
}

/// Parses `VICTORY_RT_ASYNC_Q` (`0`/`false`/`off`/`no` = disabled; default ON ONLY in [`RtMode::Hw`]).
/// Strictly returns `false` in [`RtMode::Off`], [`RtMode::Sw`], and [`RtMode::Shadow`] (zero cost in RT-OFF!).
pub fn parse_rt_async_q(value: Option<&str>, mode: RtMode) -> bool {
    if mode != RtMode::Hw {
        return false;
    }
    match value.map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no") =>
        {
            false
        }
        _ => true,
    }
}

/// Cached process-wide `VICTORY_RT_ASYNC_Q` switch (default `true` in `RtMode::Hw`, strictly `false` in RT-OFF).
#[inline]
pub fn rt_async_q_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_rt_async_q(std::env::var("VICTORY_RT_ASYNC_Q").ok().as_deref(), rt_mode())
    })
}

/// Parses `VICTORY_RT_TLAS_SKIP` (`0`/`false`/`off`/`no` = disabled; default ON).
pub fn parse_rt_tlas_skip(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no") =>
        {
            false
        }
        _ => true,
    }
}

/// Cached process-wide `VICTORY_RT_TLAS_SKIP` switch (default `true`).
#[inline]
pub fn rt_tlas_skip_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_rt_tlas_skip(std::env::var("VICTORY_RT_TLAS_SKIP").ok().as_deref())
    })
}

/// Parses `VICTORY_RT_TLAS_STRIDE` (`1..=8`): defaults to [`DEFAULT_TLAS_STRIDE_RT30`] (`1`)
/// under [`RtPreset::Rt30`] and [`DEFAULT_TLAS_STRIDE_FULL`] (`1`) under [`RtPreset::Full`].
/// Set `VICTORY_RT_TLAS_STRIDE=2` to opt in to staggered secondary-TLAS throttling.
pub fn parse_rt_tlas_stride(value: Option<&str>, preset: RtPreset) -> u64 {
    let default = match preset {
        RtPreset::Rt30 => DEFAULT_TLAS_STRIDE_RT30,
        RtPreset::Full => DEFAULT_TLAS_STRIDE_FULL,
    };
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(default, |n| n.clamp(1, MAX_TLAS_STRIDE))
}

/// Cached process-wide `VICTORY_RT_TLAS_STRIDE` (defaults to `1` in both `Rt30` and `Full`; opt-in `=2`).
#[inline]
pub fn rt_tlas_stride() -> u64 {
    static STRIDE: OnceLock<u64> = OnceLock::new();
    *STRIDE.get_or_init(|| {
        parse_rt_tlas_stride(
            std::env::var("VICTORY_RT_TLAS_STRIDE").ok().as_deref(),
            rt_preset(),
        )
    })
}

/// Parses `VICTORY_RT_TLAS_STAGGER_BACKLOG` (default [`TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD`] = `256`,
/// clamped `16..=8192`).
pub fn parse_rt_tlas_stagger_backlog(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD, |n| n.clamp(16, 8192))
}

/// Cached process-wide `VICTORY_RT_TLAS_STAGGER_BACKLOG` threshold (default `256`).
#[inline]
pub fn rt_tlas_stagger_backlog() -> usize {
    static THRESHOLD: OnceLock<usize> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        parse_rt_tlas_stagger_backlog(
            std::env::var("VICTORY_RT_TLAS_STAGGER_BACKLOG").ok().as_deref(),
        )
    })
}

/// Pure urgency predicate deciding whether secondary-TLAS staggering must temporarily yield
/// so all TLASes rebuild every frame to drain retired BLAS slices promptly.
///
/// Returns `true` iff `subheap_free_bytes < TLAS_STAGGER_MIN_SUBHEAP_FREE_BYTES` (`32 MiB`)
/// OR `retired_blas_backlog > backlog_threshold` (default `256`).
#[inline]
pub const fn tlas_stagger_retirer_urgent(
    retired_blas_backlog: usize,
    subheap_free_bytes: u64,
    backlog_threshold: usize,
) -> bool {
    subheap_free_bytes < TLAS_STAGGER_MIN_SUBHEAP_FREE_BYTES
        || retired_blas_backlog > backlog_threshold
}

/// Parses `VICTORY_RT_COMPACT` (`1`/`true`/`on`/`yes` = enabled; default `false` so RDNA2/PC
/// avoids AMD GPURT `CopyRaytracingAccelerationStructure(COMPACT)` page faults on sub-allocated heaps).
pub fn parse_rt_compact(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("yes") =>
        {
            true
        }
        _ => false,
    }
}

/// Cached process-wide `VICTORY_RT_COMPACT=0|1` switch (default `false`; opt-in `1`).
pub fn rt_compact_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_rt_compact(std::env::var("VICTORY_RT_COMPACT").ok().as_deref())
    })
}

/// Parses `VICTORY_RT_MAX_COMPACT_PER_FRAME` (`0..=64`).
/// Defaults to [`DEFAULT_MAX_COMPACTS_RT30`] (`6/f`) for [`RtPreset::Rt30`] and
/// [`DEFAULT_MAX_COMPACTS_FULL`] (`12/f`) for [`RtPreset::Full`].
pub fn parse_max_compacts_per_frame(value: Option<&str>, preset: RtPreset) -> u32 {
    let default = match preset {
        RtPreset::Rt30 => DEFAULT_MAX_COMPACTS_RT30,
        RtPreset::Full => DEFAULT_MAX_COMPACTS_FULL,
    };
    value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(default, |n| n.min(64))
}

/// Cached process-wide `VICTORY_RT_MAX_COMPACT_PER_FRAME` compaction governor cap
/// (`0` when `VICTORY_RT_COMPACT=0`).
pub fn max_compacts_per_frame() -> u32 {
    static CAP: OnceLock<u32> = OnceLock::new();
    *CAP.get_or_init(|| {
        if !rt_compact_enabled() {
            return 0;
        }
        parse_max_compacts_per_frame(
            std::env::var("VICTORY_RT_MAX_COMPACT_PER_FRAME").ok().as_deref(),
            rt_preset(),
        )
    })
}

/// Plain-data header serialized into `Front::words` (`list/thin.rs`) for `BUILD_RTAS` and `REHYDRATE_RTAS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodedRtasBuildHeader {
    pub dest_va: u64,
    pub src_va: u64,
    pub scratch_va: u64,
    /// For TLAS (`kind == 0`): title VA of `D3D12_RAYTRACING_INSTANCE_DESC[]`; `0` for BLAS.
    pub instance_descs_va: u64,
    /// `0` = TLAS, `1` = BLAS.
    pub kind: u32,
    /// Raw Xbox build flags (masked to PC bits `0x3F` during execution).
    pub flags: u32,
    /// TLAS instance count (`kind == 0`) or BLAS geometry count (`kind == 1`).
    pub num_descs: u32,
    /// Number of trailing [`RawGeometryDesc`] items serialized after this header.
    pub geom_count: u32,
}
const _: () = assert!(size_of::<EncodedRtasBuildHeader>() == 48);

/// One 32-byte resident geometry record stored in `SLOT_RT_GEOM_TABLE` (`t252`) at
/// `RT_GEOM_RECORDS_OFFSET + (blas_geom_base[inst] + geom_idx) * 32`.
///
/// Always points at resident title VB/IB `HostHeap` raw SRV slots (NEVER the transient 32 MiB unpack ring).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtGeomRecord {
    /// Shader-visible `HostHeap` raw `ByteAddressBuffer` SRV slot for the resident VB (`0` = none).
    pub vb_slot: u32,
    /// Byte offset of vertex 0 inside the resident VB `Shadow` buffer (`vfmt=16` header is at `vb_off - 32`).
    pub vb_off: u32,
    /// Shader-visible `HostHeap` raw `ByteAddressBuffer` SRV slot for the resident IB (`0` = non-indexed).
    pub ib_slot: u32,
    /// Byte offset of index 0 inside the resident IB `Shadow` buffer.
    pub ib_off: u32,
    /// `lo15 = clean_stride`, `bit15 = winding_swap (i0 <-> i2)`.
    pub stride_flags: u32,
    /// `lo16 = orig_vertex_format`, `hi16 = orig_index_format`.
    pub formats: u32,
    pub vertex_count: u32,
    pub index_count: u32,
}
const _: () = assert!(size_of::<RtGeomRecord>() == 32);

/// DXGI format constants used by Rockstar's `XboxBvhBuilder.dll` extensions.
pub mod dxgi_fmt {
    pub const R32G32B32_FLOAT: u32 = 6;
    pub const R16G16B16A16_UNORM: u32 = 11;
    /// Rockstar custom 64-bit quantized `(24, 24, 16)` vertex format with 32B header at `VB - 0x20`.
    pub const R32G32_FLOAT_ROCKSTAR_QUANTIZED: u32 = 16;
    pub const R10G10B10A2_UNORM: u32 = 24;
    pub const R8G8B8A8_UNORM: u32 = 28;
    pub const R8G8B8A8_SNORM: u32 = 31;
    pub const R16G16_UNORM: u32 = 35;
    pub const R32_TYPELESS: u32 = 39;
    pub const R32_UINT: u32 = 42;
    pub const R8G8_UNORM: u32 = 49;
    pub const R8G8_SNORM: u32 = 51;
    /// Rockstar meshlet-compressed index buffer format.
    pub const R16_TYPELESS_MESHLET: u32 = 53;
    pub const R16_UINT: u32 = 57;
}

/// Ray tracing execution mode parsed from `VICTORY_RT_MODE` (default: [`RtMode::Off`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtMode {
    /// Ray tracing disabled (default): zero DXR allocation, lightweight RT-off `memory.rs` path.
    Off,
    /// Software BVH traversal via `memory.rs` + `XboxBvhBuilder.dll`.
    Sw,
    /// Shadow DXR 1.1 builder running alongside validation/telemetry hooks.
    Shadow,
    /// Full native PC DXR 1.1 hardware ray tracing.
    Hw,
}

impl RtMode {
    /// Whether native PC DXR 1.1 interception and sub-heap allocation are active.
    #[inline]
    pub const fn uses_dxr(self) -> bool {
        matches!(self, Self::Shadow | Self::Hw)
    }

    /// Whether any RT mode other than `Off` is active.
    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Parses a `VICTORY_RT_MODE` environment variable value. Unknown/missing values default to [`RtMode::Off`].
pub fn parse_rt_mode(value: Option<&str>) -> RtMode {
    let Some(v) = value else {
        return RtMode::Off;
    };
    let trimmed = v.trim();
    if trimmed.eq_ignore_ascii_case("sw") {
        RtMode::Sw
    } else if trimmed.eq_ignore_ascii_case("shadow") {
        RtMode::Shadow
    } else if trimmed.eq_ignore_ascii_case("hw") {
        RtMode::Hw
    } else {
        RtMode::Off
    }
}

/// Cached process-wide `VICTORY_RT_MODE` (defaults to [`RtMode::Off`]).
pub fn rt_mode() -> RtMode {
    static MODE: OnceLock<RtMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_rt_mode(std::env::var("VICTORY_RT_MODE").ok().as_deref());
        if mode != RtMode::Off {
            tracing::info!(?mode, "ray tracing mode enabled (VICTORY_RT_MODE)");
        }
        mode
    })
}

/// Returns `true` iff native PC DXR 1.1 hardware ray tracing (`VICTORY_RT_MODE=hw`) is active.
#[inline]
pub fn hw_mode() -> bool {
    rt_mode() == RtMode::Hw
}

/// Layout-exact mirror of `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrebuildInfo {
    pub result_data_max_size_in_bytes: u64,
    pub scratch_data_size_in_bytes: u64,
    pub update_scratch_data_size_in_bytes: u64,
}
const _: () = assert!(size_of::<PrebuildInfo>() == 24);

/// Layout-exact mirror of `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes, `0x38`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawGeometryDesc {
    /// `0` = Triangles, `1` = ProceduralPrimitiveAABBs.
    pub geom_type: u32,
    pub flags: u32,
    /// For Triangles: `Transform3x4` (`u64`); for AABBs: `AABBCount` (`u64`).
    pub f0: u64,
    /// For Triangles: `IndexFormat` (`u32`) + `VertexFormat` (`u32`); for AABBs: `AABBs.StartAddress` (`u64`).
    pub f1_lo: u32,
    pub f1_hi: u32,
    /// For Triangles: `IndexCount` (`u32`) + `VertexCount` (`u32`); for AABBs: `AABBs.StrideInBytes` (`u64`).
    pub f2_lo: u32,
    pub f2_hi: u32,
    /// For Triangles: `IndexBuffer` (`u64`).
    pub index_buffer: u64,
    /// For Triangles: `VertexBuffer.StartAddress` (`u64`).
    pub vertex_buffer: u64,
    /// For Triangles: `VertexBuffer.StrideInBytes` (`u64`, Xbox bit 15 = winding swap).
    pub vertex_stride: u64,
}
const _: () = assert!(size_of::<RawGeometryDesc>() == 56);

impl RawGeometryDesc {
    /// Constructs a triangle geometry descriptor.
    #[allow(clippy::too_many_arguments)]
    pub const fn triangles(
        flags: u32,
        transform_3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    ) -> Self {
        Self {
            geom_type: 0,
            flags,
            f0: transform_3x4,
            f1_lo: index_format,
            f1_hi: vertex_format,
            f2_lo: index_count,
            f2_hi: vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
        }
    }

    /// Constructs a procedural AABB geometry descriptor.
    pub const fn aabbs(flags: u32, aabb_count: u64, start_address: u64, stride_in_bytes: u64) -> Self {
        Self {
            geom_type: 1,
            flags,
            f0: aabb_count,
            f1_lo: start_address as u32,
            f1_hi: (start_address >> 32) as u32,
            f2_lo: stride_in_bytes as u32,
            f2_hi: (stride_in_bytes >> 32) as u32,
            index_buffer: 0,
            vertex_buffer: 0,
            vertex_stride: 0,
        }
    }

    #[inline]
    pub const fn index_format(&self) -> u32 {
        self.f1_lo
    }

    #[inline]
    pub const fn vertex_format(&self) -> u32 {
        self.f1_hi
    }

    #[inline]
    pub const fn index_count(&self) -> u32 {
        self.f2_lo
    }

    #[inline]
    pub const fn vertex_count(&self) -> u32 {
        self.f2_hi
    }

    #[inline]
    pub const fn aabb_count(&self) -> u64 {
        self.f0
    }

    #[inline]
    pub const fn aabb_start(&self) -> u64 {
        (self.f1_lo as u64) | ((self.f1_hi as u64) << 32)
    }

    #[inline]
    pub const fn aabb_stride(&self) -> u64 {
        (self.f2_lo as u64) | ((self.f2_hi as u64) << 32)
    }
}

/// Result of [`canonicalize_geometry_desc`]: PC DXR-safe geometry descriptor plus unpack metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalGeometry {
    pub desc: RawGeometryDesc,
    pub needs_vertex_unpack: bool,
    pub needs_index_unpack: bool,
    pub winding_swap: bool,
    pub orig_vertex_format: u32,
    pub orig_index_format: u32,
    pub clean_vertex_stride: u64,
}

impl CanonicalGeometry {
    #[inline]
    pub const fn needs_unpack(&self) -> bool {
        self.needs_vertex_unpack || self.needs_index_unpack || self.winding_swap
    }
}

/// Returns whether `vfmt` is one of the 8 Rockstar/Xbox custom or non-PC-DXR vertex formats
/// that must be unpacked to `DXGI_FORMAT_R32G32B32_FLOAT` (`6`, stride `12`).
#[inline]
pub const fn is_rockstar_unpack_vertex_format(vfmt: u32) -> bool {
    matches!(
        vfmt,
        dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED
            | dxgi_fmt::R16G16B16A16_UNORM
            | dxgi_fmt::R10G10B10A2_UNORM
            | dxgi_fmt::R8G8B8A8_UNORM
            | dxgi_fmt::R8G8B8A8_SNORM
            | dxgi_fmt::R16G16_UNORM
            | dxgi_fmt::R8G8_UNORM
            | dxgi_fmt::R8G8_SNORM
    )
}

/// Canonicalizes an Xbox `D3D12_RAYTRACING_GEOMETRY_DESC` for native PC DXR 1.1:
/// - `VertexFormat ∈ {16, 11, 24, 28, 31, 35, 49, 51}` -> `DXGI_FORMAT_R32G32B32_FLOAT (6)`, stride `12`
/// - `IndexFormat == 53` (`R16_TYPELESS` meshlet IB) -> `DXGI_FORMAT_R16_UINT (57)`
/// - `StrideInBytes &= 0x7FFF` (recording bit 15 as `winding_swap` for `i0 <-> i2`)
/// - Procedural AABB geometries (`Type == 1`) pass through unchanged.
pub fn canonicalize_geometry_desc(raw: &RawGeometryDesc) -> CanonicalGeometry {
    if raw.geom_type != 0 {
        return CanonicalGeometry {
            desc: *raw,
            needs_vertex_unpack: false,
            needs_index_unpack: false,
            winding_swap: false,
            orig_vertex_format: 0,
            orig_index_format: 0,
            clean_vertex_stride: 0,
        };
    }

    let orig_vfmt = raw.vertex_format();
    let orig_ifmt = raw.index_format();
    let winding_swap = (raw.vertex_stride & 0x8000) != 0;
    let clean_stride = raw.vertex_stride & 0x7FFF;

    let (canonical_vfmt, canonical_stride, needs_vertex_unpack) =
        if is_rockstar_unpack_vertex_format(orig_vfmt) {
            (dxgi_fmt::R32G32B32_FLOAT, 12u64, true)
        } else {
            (orig_vfmt, clean_stride, false)
        };

    let (canonical_ifmt, needs_index_unpack) = if orig_ifmt == dxgi_fmt::R16_TYPELESS_MESHLET {
        (dxgi_fmt::R16_UINT, true)
    } else {
        (orig_ifmt, false)
    };

    let mut desc = *raw;
    desc.f1_lo = canonical_ifmt;
    desc.f1_hi = canonical_vfmt;
    desc.vertex_stride = canonical_stride;

    CanonicalGeometry {
        desc,
        needs_vertex_unpack,
        needs_index_unpack,
        winding_swap,
        orig_vertex_format: orig_vfmt,
        orig_index_format: orig_ifmt,
        clean_vertex_stride: clean_stride,
    }
}

/// Computes the exact byte span of a Rockstar meshlet-compressed index buffer (`IndexFormat == 53`).
///
/// Layout verified from `XboxBvhBuilder.dll` `LoadTriangles.dxil:162-218`:
/// - `IB + 0`: `w0` (`num_clusters = w0 & 0x1FFFF`), `w1` (`num_tri_dwords`)
/// - `IB + 12`: `num_clusters` × 16-byte cluster headers, each encoding 17-bit
///   `vert_off = ((c0 << 2) & 0x10000) | (c1 & 0xFFFF)` (in `u16` elements)
/// - `prim_base = 12 + (num_clusters << 4)`: `num_tri_dwords` × 4-byte packed triangles
///   `(cluster_id:11 | i2:7 | i1:7 | i0:7)`
/// - `vert_table_base = prim_base + (num_tri_dwords << 2)`: `u16` vertex index table where each
///   local index is 7-bit (`0..=127`), so max referenced element is `max_vert_off + 128`.
///
/// `read_u32` reads a little-endian `u32` at byte offset `off` from `IB` (returning `None` if unmapped).
pub fn meshlet_ib_byte_span(index_count: u32, mut read_u32: impl FnMut(u64) -> Option<u32>) -> u64 {
    let fallback = 2u64
        .saturating_mul(u64::from(index_count))
        .min(MAX_RT_GEOM_BUFFER_BYTES);
    let (Some(w0), Some(w1)) = (read_u32(0), read_u32(4)) else {
        return fallback;
    };
    let num_clusters = u64::from(w0 & 0x1_FFFF);
    let num_tri_dwords = u64::from(w1);
    // Match `RTAS_UNPACK_HLSL` (`num_clusters == 0 || num_clusters > 2048`) and reject
    // uninitialized/corrupt `w1` headers (e.g. `0xffcc_0000 << 2` = ~17 GB!) cleanly.
    if num_clusters == 0
        || num_clusters > 2048
        || num_tri_dwords == 0
        || num_tri_dwords > MAX_MESHLET_TRI_DWORDS
    {
        return fallback;
    }
    let prim_base = 12u64.saturating_add(num_clusters << 4);
    let vert_table_base = prim_base.saturating_add(num_tri_dwords << 2);

    // Cluster ID in packed triangle dwords is 11 bits (`tri_word >> 21`, max 2048 clusters).
    let scan_clusters = num_clusters.min(2048);
    let mut max_vert_off: u64 = 0;
    let mut saw_cluster = false;
    for c in 0..scan_clusters {
        let base = 12u64 + (c << 4);
        if let (Some(c0), Some(c1)) = (read_u32(base), read_u32(base + 4)) {
            let vert_off = u64::from(((c0 << 2) & 0x1_0000) | (c1 & 0xFFFF));
            if !saw_cluster || vert_off > max_vert_off {
                max_vert_off = vert_off;
                saw_cluster = true;
            }
        }
    }
    let vert_table_bytes = if saw_cluster {
        max_vert_off.saturating_add(128).saturating_mul(2)
    } else {
        u64::from(index_count).saturating_mul(2)
    };
    vert_table_base
        .saturating_add(vert_table_bytes)
        .max(fallback)
        .min(MAX_RT_GEOM_BUFFER_BYTES)
}

/// Converts a [`RawGeometryDesc`] into a Windows D3D12 [`D3D12_RAYTRACING_GEOMETRY_DESC`].
#[cfg(windows)]
pub fn to_d3d12_geometry_desc(raw: &RawGeometryDesc) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    if raw.geom_type == 1 {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(raw.flags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: raw.aabb_count(),
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: raw.aabb_start(),
                        StrideInBytes: raw.aabb_stride(),
                    },
                },
            },
        }
    } else {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(raw.flags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: raw.f0,
                    IndexFormat: DXGI_FORMAT(raw.index_format() as i32),
                    VertexFormat: DXGI_FORMAT(raw.vertex_format() as i32),
                    IndexCount: raw.index_count(),
                    VertexCount: raw.vertex_count(),
                    IndexBuffer: raw.index_buffer,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: raw.vertex_buffer,
                        StrideInBytes: raw.vertex_stride,
                    },
                },
            },
        }
    }
}

/// Entry in [`RtasRegistry`] mapping a 40-bit Xbox acceleration structure VA to its native PC DXR AS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtasEntry {
    pub pc_gpuva: u64,
    pub geom_base: u32,
    pub geom_count: u32,
    pub compacted: bool,
    pub generation: u64,
    pub size_bytes: u64,
    pub is_tlas: bool,
    pub last_used_frame: u64,
    /// `true` once the GPU submission that built `pc_gpuva` has completed (prevents out-of-order
    /// parallel-translated TLAS lists from referencing an unbuilt BLAS slice!).
    pub ready_on_gpu: bool,
    /// Raw pointer identity of the command list that recorded the build (allows same-list TLAS
    /// builds to reference BLASes recorded earlier on the exact same command list).
    pub origin_list_raw: usize,
    /// Non-zero once this BLAS build has been submitted on async compute `Q[3]` with this fence
    /// value (allows Q[0] TLAS builds that `q0.Wait(&q3_fence, q3_fence_val)` to safely reference it
    /// on the same frame without CPU-stalling Q[0]!). Cleared to `0` once `ready_on_gpu == true`.
    pub q3_fence_val: u64,
}

/// One 32-byte slot in the open-addressed GPU hash table read by [`TLAS_PATCH_HLSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlasHashEntry {
    pub title_va_lo: u32,
    pub title_va_hi: u32,
    pub pc_gpuva_lo: u32,
    pub pc_gpuva_hi: u32,
    pub geom_base: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}
const _: () = assert!(size_of::<TlasHashEntry>() == 32);

/// Identical hash function used by both Rust `build_gpu_hash_table` and HLSL [`TLAS_PATCH_HLSL`].
#[inline]
pub const fn hash_title_va(title_va: u64) -> u32 {
    let va_lo = title_va as u32;
    let va_hi = (title_va >> 32) as u32;
    let key32 = (va_lo >> 8) | (va_hi << 24);
    let mut h = (key32 ^ (key32 >> 16)).wrapping_mul(0x45d9_f3bu32);
    h = (h ^ (h >> 16)).wrapping_mul(0x45d9_f3bu32);
    h ^ (h >> 16)
}

/// An allocated 256-byte-aligned slice inside the lazy GPU-only `DEFAULT` DXR sub-heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsSlice {
    pub chunk_idx: usize,
    pub offset: u64,
    pub size: u64,
    pub pc_gpuva: u64,
}

#[derive(Clone, Copy, Debug)]
struct RingAllocEntry {
    id: u64,
    new_tail: u64,
    bytes: u64,
    /// Number of uncommitted `HostList` flights still holding a reference to this slice (`0` once all committed/cancelled).
    pending_owners: u32,
    /// Highest committed GPU fence across all owners (`0` when cancelled/never submitted).
    max_fence: u64,
}

/// Pure fence-gated contiguous ring allocator for transient GPU buffers (`unpack_ring`,
/// `scratch_ring`, `geom_upload`, `tlas_hash_upload`).
///
/// Tracks per-allocation IDs (`alloc_id`) so parallel/speculative `thin` command lists NEVER
/// have their ring slices prematurely stamped or reclaimed by an unrelated earlier submission!
/// Returns `None` when saturated so the caller can fall back to a transient buffer pinned
/// directly on the owning `HostList`.
#[derive(Clone, Debug)]
pub struct FenceGatedRing {
    capacity: u64,
    head: u64,
    tail: u64,
    used: u64,
    next_id: u64,
    in_flight: VecDeque<RingAllocEntry>,
}

impl FenceGatedRing {
    pub fn new(capacity: u64) -> Self {
        Self {
            capacity,
            head: 0,
            tail: 0,
            used: 0,
            next_id: 1,
            in_flight: VecDeque::new(),
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn used_bytes(&self) -> u64 {
        self.used
    }

    /// Allocates a contiguous `align`-aligned slice of `size` bytes, returning
    /// `(offset, wrapped, alloc_id)`. The slice stays pinned until `alloc_id` is explicitly
    /// committed behind its owning submission's GPU fence (or cancelled) AND that fence lands.
    pub fn alloc_tracked(&mut self, size: u64, align: u64) -> Option<(u64, bool, u64)> {
        let align = align.max(1);
        let aligned = size.max(align).next_multiple_of(align);
        if aligned > self.capacity || aligned > self.capacity.saturating_sub(self.used) {
            return None;
        }
        let (off, wrapped, total) = if self.used == 0 {
            self.head = if aligned == self.capacity { 0 } else { aligned };
            self.tail = 0;
            self.used = aligned;
            (0, false, aligned)
        } else if self.head > self.tail {
            // Live bytes occupy [tail, head). Free space is [head, capacity) U [0, tail).
            if self.head.saturating_add(aligned) <= self.capacity {
                let off = self.head;
                self.head = (self.head + aligned) % self.capacity;
                self.used += aligned;
                (off, false, aligned)
            } else if aligned <= self.tail {
                let waste = self.capacity - self.head;
                let total = waste + aligned;
                if total > self.capacity.saturating_sub(self.used) {
                    return None;
                }
                self.head = aligned % self.capacity;
                self.used += total;
                (0, true, total)
            } else {
                return None;
            }
        } else {
            // Live bytes occupy [tail, capacity) U [0, head). Free space is [head, tail).
            if self.head.saturating_add(aligned) <= self.tail {
                let off = self.head;
                self.head += aligned;
                self.used += aligned;
                (off, false, aligned)
            } else {
                return None;
            }
        };
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.in_flight.push_back(RingAllocEntry {
            id,
            new_tail: self.head,
            bytes: total,
            pending_owners: 1,
            max_fence: 0,
        });
        Some((off, wrapped, id))
    }

    /// Retains an existing still-live ring allocation `alloc_id` for an additional uncommitted
    /// `HostList` flight (e.g. sharing one `tlas_hash_upload` slice across multiple TLAS builds
    /// in the same frame at the same `blas_gen`). Returns `false` if `alloc_id` was already reclaimed.
    pub fn retain_id(&mut self, alloc_id: u64) -> bool {
        if alloc_id == 0 {
            return false;
        }
        for entry in &mut self.in_flight {
            if entry.id == alloc_id {
                entry.pending_owners = entry.pending_owners.saturating_add(1);
                return true;
            }
        }
        false
    }

    /// Allocates a contiguous `align`-aligned slice of `size` bytes, returning `(offset, wrapped)`.
    /// Returns `None` if no non-overlapping range is free without overwriting in-flight GPU memory.
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<(u64, bool)> {
        self.alloc_tracked(size, align).map(|(off, wrapped, _)| (off, wrapped))
    }

    /// Seals all uncommitted entries behind `fence_value` (single-threaded / direct test path).
    pub fn commit_flight(&mut self, fence_value: u64) {
        for entry in &mut self.in_flight {
            if entry.pending_owners > 0 {
                entry.pending_owners = 0;
                entry.max_fence = entry.max_fence.max(fence_value);
            }
        }
    }

    /// Seals ONLY the exact allocation IDs owned by the submitted `HostList`s behind `fence_value`.
    pub fn commit_ids(&mut self, ids: &[u64], fence_value: u64) {
        if ids.is_empty() {
            return;
        }
        for &id in ids {
            if let Some(entry) = self.in_flight.iter_mut().find(|e| e.id == id) {
                if entry.pending_owners > 0 {
                    entry.pending_owners -= 1;
                }
                entry.max_fence = entry.max_fence.max(fence_value);
            }
        }
    }

    /// Releases allocation IDs belonging to an unsubmitted/cancelled speculative `HostList`.
    pub fn cancel_ids(&mut self, ids: &[u64]) {
        if ids.is_empty() {
            return;
        }
        for &id in ids {
            if let Some(entry) = self.in_flight.iter_mut().find(|e| e.id == id) {
                if entry.pending_owners > 0 {
                    entry.pending_owners -= 1;
                }
            }
        }
    }

    /// Reclaims all contiguous head-of-queue flights whose owners have all committed/cancelled
    /// AND whose highest GPU fence has completed (`pending_owners == 0 && max_fence <= completed_fence`).
    /// Stops immediately at any uncommitted or still-in-flight entry so out-of-order parallel
    /// submissions NEVER overwrite live slices!
    pub fn reclaim(&mut self, completed_fence: u64) -> u64 {
        let mut freed = 0u64;
        while let Some(front) = self.in_flight.front() {
            if front.pending_owners == 0 && front.max_fence <= completed_fence {
                let entry = self.in_flight.pop_front().unwrap();
                self.tail = entry.new_tail;
                self.used = self.used.saturating_sub(entry.bytes);
                freed += entry.bytes;
            } else {
                break;
            }
        }
        if self.used == 0 {
            self.head = 0;
            self.tail = 0;
        }
        freed
    }
}

/// Coalescing best-fit free-list backing one `DxrSubHeap` chunk (prevents fragmentation OOM on
/// 3–5 MiB TLAS rebuilds after thousands of BLAS compactions).
#[derive(Clone, Debug)]
pub struct SubHeapFreeList {
    capacity: u64,
    bump: u64,
    /// Strictly sorted, disjoint, coalesced `(offset, size)` free intervals within `0..bump`.
    free: Vec<(u64, u64)>,
    live_bytes: u64,
}

impl SubHeapFreeList {
    pub fn new(capacity: u64) -> Self {
        Self {
            capacity,
            bump: 0,
            free: Vec::new(),
            live_bytes: 0,
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn bump(&self) -> u64 {
        self.bump
    }

    pub fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    pub fn free_bytes(&self) -> u64 {
        self.capacity.saturating_sub(self.live_bytes)
    }

    pub fn free_fragment_count(&self) -> usize {
        self.free.len()
    }

    /// Returns the size of the largest single contiguous free block in this chunk.
    pub fn largest_free_run(&self) -> u64 {
        let tail_free = self.capacity.saturating_sub(self.bump);
        self.free
            .iter()
            .map(|&(_, sz)| sz)
            .max()
            .unwrap_or(0)
            .max(tail_free)
    }

    /// Finds the best-fit free hole `(index, hole_size)` for `size` bytes (smallest `hole >= size`).
    pub fn find_best_fit(&self, size: u64) -> Option<(usize, u64)> {
        let mut best: Option<(usize, u64)> = None;
        for (idx, &(_, sz)) in self.free.iter().enumerate() {
            if sz >= size && best.is_none_or(|(_, bsz)| sz < bsz) {
                best = Some((idx, sz));
                if sz == size {
                    break;
                }
            }
        }
        best
    }

    /// Allocates from a previously located free-list index `pos`.
    pub fn take_free_at(&mut self, pos: usize, size: u64) -> u64 {
        let (off, avail) = self.free[pos];
        if avail == size {
            self.free.remove(pos);
        } else {
            self.free[pos] = (off + size, avail - size);
        }
        self.live_bytes += size;
        off
    }

    /// Allocates from the bump tail if room remains.
    pub fn alloc_bump(&mut self, size: u64) -> Option<u64> {
        if self.bump.saturating_add(size) <= self.capacity {
            let off = self.bump;
            self.bump += size;
            self.live_bytes += size;
            Some(off)
        } else {
            None
        }
    }

    /// Convenience best-fit-then-bump allocator.
    pub fn allocate(&mut self, size: u64) -> Option<u64> {
        let size = size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        if let Some((pos, _)) = self.find_best_fit(size) {
            return Some(self.take_free_at(pos, size));
        }
        self.alloc_bump(size)
    }

    /// Frees `[offset, offset + size)`, rejecting double-frees/overlaps, coalescing adjacent
    /// free intervals, and rewinding `bump` whenever the tail becomes free.
    pub fn free(&mut self, offset: u64, size: u64) -> bool {
        if size == 0 || !offset.is_multiple_of(AS_ALIGN) || !size.is_multiple_of(AS_ALIGN) {
            return false;
        }
        let Some(end) = offset.checked_add(size) else {
            return false;
        };
        if end > self.bump {
            return false;
        }
        let pos = self.free.partition_point(|&(off, _)| off < offset);
        // Reject overlap with preceding or following free range (double-free guard).
        if pos > 0 {
            let (p_off, p_sz) = self.free[pos - 1];
            if p_off + p_sz > offset {
                return false;
            }
        }
        if pos < self.free.len() && end > self.free[pos].0 {
            return false;
        }
        self.free.insert(pos, (offset, size));
        // Coalesce with following range.
        if pos + 1 < self.free.len() && self.free[pos].0 + self.free[pos].1 == self.free[pos + 1].0 {
            let next_sz = self.free.remove(pos + 1).1;
            self.free[pos].1 += next_sz;
        }
        // Coalesce with preceding range.
        if pos > 0 && self.free[pos - 1].0 + self.free[pos - 1].1 == self.free[pos].0 {
            let cur_sz = self.free.remove(pos).1;
            self.free[pos - 1].1 += cur_sz;
        }
        // Rewind bump pointer if the highest free range reaches `bump`.
        while let Some(&(last_off, last_sz)) = self.free.last() {
            if last_off + last_sz == self.bump {
                self.free.pop();
                self.bump = last_off;
            } else {
                break;
            }
        }
        self.live_bytes = self.live_bytes.saturating_sub(size);
        true
    }
}

/// One displaced acceleration-structure slice (and optional `t252` geometry-table range)
/// pinned until GPU fence completion, frame grace period, AND subsequent TLAS rebuilds land.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetiredAsSlice {
    pub slice: AsSlice,
    pub is_blas: bool,
    pub retire_fence: u64,
    pub retire_frame: u64,
    pub min_frames: u64,
    pub retire_tlas_epoch: u64,
    pub min_tlas_rebuilds: u64,
    /// Optional `(geom_base, geom_count)` to return to `RtasRegistry` once safe.
    pub geom_range: Option<(u32, u32)>,
}

/// Deferred slice & geometry-slot retirer preventing compacted/replaced BLAS UAF against
/// active TLASes and in-flight `RayQuery` dispatches.
///
/// - **Displaced BLAS slices** stay pinned until ALL THREE hold:
///   1. `completed_fence >= retire_fence`
///   2. `current_frame >= retire_frame + min_frames` (`+4` frames at `stride=1`, scaled to
///      `+4 + (stride - 1)` when secondary TLASes stagger across `stride > 1` frames!)
///   3. `completed_tlas_epoch >= retire_tlas_epoch + min_tlas_rebuilds` (`>= max(2, live_tlas)` at
///      `stride=1`, scaled to `>= live_tlas * stride` when `live_tlas >= 2 && stride > 1` so EVERY
///      staggered secondary TLAS is mathematically guaranteed to have rebuilt at least once after
///      retirement before any displaced BLAS slice is freed!)
/// - **Displaced TLAS slices** stay pinned until `completed_fence >= retire_fence` AND
///   `current_frame >= retire_frame + TLAS_RETIRE_MIN_FRAMES` (`+2` frames).
#[derive(Default, Debug)]
pub struct DeferredSliceRetirer {
    uncommitted: Vec<(AsSlice, bool, u64, u64, Option<(u32, u32)>)>,
    in_flight: VecDeque<RetiredAsSlice>,
    tlas_build_epoch: u64,
    uncommitted_tlas_builds: u64,
    in_flight_tlas_epochs: VecDeque<(u64, u64)>,
    completed_tlas_epoch: u64,
    tlas_stride: u64,
}

impl DeferredSliceRetirer {
    pub fn new() -> Self {
        Self::with_tlas_stride(1)
    }

    pub fn with_tlas_stride(stride: u64) -> Self {
        Self {
            tlas_stride: stride.clamp(1, MAX_TLAS_STRIDE),
            ..Self::default()
        }
    }

    pub fn set_tlas_stride(&mut self, stride: u64) {
        self.tlas_stride = stride.clamp(1, MAX_TLAS_STRIDE);
    }

    pub fn tlas_stride(&self) -> u64 {
        self.tlas_stride.max(1)
    }

    fn compute_blas_guards(&self, live_tlas_count: usize) -> (u64, u64) {
        let stride = self.tlas_stride.max(1);
        if live_tlas_count >= 2 && stride > 1 {
            let min_frames = BLAS_RETIRE_MIN_FRAMES.saturating_add(stride - 1);
            let min_tlas = ((live_tlas_count.min(8) as u64).saturating_mul(stride))
                .max(BLAS_RETIRE_MIN_TLAS_REBUILDS);
            (min_frames, min_tlas)
        } else {
            let min_tlas = if live_tlas_count > 0 || self.tlas_build_epoch > 0 {
                (live_tlas_count as u64).clamp(BLAS_RETIRE_MIN_TLAS_REBUILDS, 8)
            } else {
                // Even before the first TLAS exists, require at least BLAS_RETIRE_MIN_FRAMES (+4 frames).
                0
            };
            (BLAS_RETIRE_MIN_FRAMES, min_tlas)
        }
    }

    pub fn tlas_build_epoch(&self) -> u64 {
        self.tlas_build_epoch
    }

    pub fn completed_tlas_epoch(&self) -> u64 {
        self.completed_tlas_epoch
    }

    pub fn pending_count(&self) -> usize {
        self.uncommitted.len() + self.in_flight.len()
    }

    /// Number of displaced BLAS slices currently awaiting retirement (uncommitted + in-flight).
    pub fn pending_blas_count(&self) -> usize {
        self.uncommitted.iter().filter(|x| x.1).count()
            + self.in_flight.iter().filter(|x| x.is_blas).count()
    }

    /// Returns `true` if retired BLAS backlog exceeds `backlog_threshold` and staggering should
    /// temporarily yield so all TLASes rebuild every frame and drain retired slices promptly.
    pub fn needs_urgent_tlas_rebuild(&self, backlog_threshold: usize) -> bool {
        self.pending_blas_count() > backlog_threshold
    }

    /// Returns `true` if any retired BLAS slice still requires additional TLAS rebuilds before it
    /// can safely be freed (prevents unchanged-TLAS skipping from starving BLAS slice retirement).
    pub fn needs_tlas_rebuild(&self) -> bool {
        self.in_flight.iter().any(|item| {
            item.is_blas
                && self.tlas_build_epoch
                    < item.retire_tlas_epoch.saturating_add(item.min_tlas_rebuilds)
        })
    }

    /// Records that a TLAS rebuild was encoded onto the current submission.
    pub fn note_tlas_built(&mut self) {
        self.tlas_build_epoch = self.tlas_build_epoch.saturating_add(1);
        self.uncommitted_tlas_builds = self.uncommitted_tlas_builds.saturating_add(1);
    }

    /// Queues a displaced AS slice (and optional `t252` geom range) for deferred retirement.
    pub fn retire_slice(
        &mut self,
        slice: AsSlice,
        is_blas: bool,
        live_tlas_count: usize,
        geom_range: Option<(u32, u32)>,
    ) {
        let (min_frames, min_tlas) = if is_blas {
            self.compute_blas_guards(live_tlas_count)
        } else {
            (TLAS_RETIRE_MIN_FRAMES, 0)
        };
        self.uncommitted
            .push((slice, is_blas, min_frames, min_tlas, geom_range));
    }

    /// Tags all slices and TLAS rebuilds recorded since the previous submission with `(fence_value, current_frame)`.
    pub fn commit_flight(&mut self, fence_value: u64, current_frame: u64) {
        if self.uncommitted_tlas_builds > 0 {
            self.in_flight_tlas_epochs
                .push_back((fence_value, self.tlas_build_epoch));
            self.uncommitted_tlas_builds = 0;
        }
        let retire_epoch = self.tlas_build_epoch;
        for (slice, is_blas, min_frames, min_tlas_rebuilds, geom_range) in self.uncommitted.drain(..)
        {
            self.in_flight.push_back(RetiredAsSlice {
                slice,
                is_blas,
                retire_fence: fence_value,
                retire_frame: current_frame,
                min_frames,
                retire_tlas_epoch: retire_epoch,
                min_tlas_rebuilds,
                geom_range,
            });
        }
    }

    /// Records `count` TLAS rebuilds committed directly on `fence_value` (per-`HostList` path).
    pub fn note_tlas_built_committed(&mut self, count: u64, fence_value: u64) {
        if count == 0 {
            return;
        }
        self.tlas_build_epoch = self.tlas_build_epoch.saturating_add(count);
        self.in_flight_tlas_epochs
            .push_back((fence_value, self.tlas_build_epoch));
    }

    /// Retires a displaced AS slice directly behind `(fence_value, current_frame)` (used by
    /// per-`HostList` commit AND post-fence two-stage compaction publication!).
    pub fn retire_committed(
        &mut self,
        slice: AsSlice,
        is_blas: bool,
        live_tlas_count: usize,
        geom_range: Option<(u32, u32)>,
        fence_value: u64,
        current_frame: u64,
    ) {
        let (min_frames, min_tlas) = if is_blas {
            self.compute_blas_guards(live_tlas_count)
        } else {
            (TLAS_RETIRE_MIN_FRAMES, 0)
        };
        self.in_flight.push_back(RetiredAsSlice {
            slice,
            is_blas,
            retire_fence: fence_value,
            retire_frame: current_frame,
            min_frames,
            retire_tlas_epoch: self.tlas_build_epoch,
            min_tlas_rebuilds: min_tlas,
            geom_range,
        });
    }

    /// Returns all slices (and optional `t252` geom ranges) that are now 100% safe to reuse,
    /// keeping any slice pinned while `is_pinned(slice.pc_gpuva)` is true (e.g. active source of
    /// an in-flight `CopyRaytracingAccelerationStructure(COMPACT)`).
    pub fn reclaim_with_pins(
        &mut self,
        completed_fence: u64,
        current_frame: u64,
        is_pinned: impl Fn(u64) -> bool,
    ) -> Vec<(AsSlice, Option<(u32, u32)>)> {
        while let Some(&(fence, epoch)) = self.in_flight_tlas_epochs.front() {
            if fence <= completed_fence {
                self.in_flight_tlas_epochs.pop_front();
                self.completed_tlas_epoch = self.completed_tlas_epoch.max(epoch);
            } else {
                break;
            }
        }
        let mut ready = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.in_flight.len());
        while let Some(item) = self.in_flight.pop_front() {
            let fence_ok = completed_fence >= item.retire_fence;
            let not_pinned = !is_pinned(item.slice.pc_gpuva);
            let frame_ok = current_frame >= item.retire_frame.saturating_add(item.min_frames);
            let ready_now = if item.is_blas {
                let tlas_ok = self.completed_tlas_epoch
                    >= item.retire_tlas_epoch.saturating_add(item.min_tlas_rebuilds);
                fence_ok && frame_ok && tlas_ok && not_pinned
            } else {
                fence_ok && frame_ok && not_pinned
            };
            if ready_now {
                ready.push((item.slice, item.geom_range));
            } else {
                remaining.push_back(item);
            }
        }
        self.in_flight = remaining;
        ready
    }

    /// Returns all slices (and optional `t252` geom ranges) that are now 100% safe to reuse.
    pub fn reclaim(
        &mut self,
        completed_fence: u64,
        current_frame: u64,
    ) -> Vec<(AsSlice, Option<(u32, u32)>)> {
        self.reclaim_with_pins(completed_fence, current_frame, |_| false)
    }
}

/// Validates an Enhanced Barrier `(sync_before, sync_after, access_before, access_after)` tuple
/// against ALL 4 RX 6800 hardware/driver legality rules AND D3D12 Enhanced Barrier sync/access rules.
pub const fn validate_rx6800_barrier(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) -> Result<(), &'static str> {
    #[cfg(windows)]
    const S_NONE: u32 = D3D12_BARRIER_SYNC_NONE.0 as u32;
    #[cfg(not(windows))]
    const S_NONE: u32 = 0x0;
    #[cfg(windows)]
    const S_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    #[cfg(not(windows))]
    const S_ALL: u32 = 0x1;
    #[cfg(windows)]
    const S_COMPUTE: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    #[cfg(not(windows))]
    const S_COMPUTE: u32 = 0x20;
    #[cfg(windows)]
    const S_RAYTRACING: u32 = D3D12_BARRIER_SYNC_RAYTRACING.0 as u32;
    #[cfg(not(windows))]
    const S_RAYTRACING: u32 = 0x40;
    #[cfg(windows)]
    const S_COPY: u32 = D3D12_BARRIER_SYNC_COPY.0 as u32;
    #[cfg(not(windows))]
    const S_COPY: u32 = 0x80;
    #[cfg(windows)]
    const S_ALL_SHADING: u32 = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    #[cfg(not(windows))]
    const S_ALL_SHADING: u32 = 0x1000;
    #[cfg(windows)]
    const S_BUILD_RTAS: u32 = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    #[cfg(not(windows))]
    const S_BUILD_RTAS: u32 = 0x80_0000;
    #[cfg(windows)]
    const S_COPY_RTAS: u32 = D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    #[cfg(not(windows))]
    const S_COPY_RTAS: u32 = 0x100_0000;
    #[cfg(windows)]
    const S_EMIT_POSTBUILD: u32 =
        D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0 as u32;
    #[cfg(not(windows))]
    const S_EMIT_POSTBUILD: u32 = 0x200_0000;

    #[cfg(windows)]
    const A_COMMON: u32 = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
    #[cfg(not(windows))]
    const A_COMMON: u32 = 0x0;
    #[cfg(windows)]
    const A_UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    #[cfg(not(windows))]
    const A_UAV: u32 = 0x10;
    #[cfg(windows)]
    const A_DSW: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
    #[cfg(not(windows))]
    const A_DSW: u32 = 0x20;
    #[cfg(windows)]
    const A_SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    #[cfg(not(windows))]
    const A_SRV: u32 = 0x80;
    #[cfg(windows)]
    const A_COPY_DEST: u32 = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
    #[cfg(not(windows))]
    const A_COPY_DEST: u32 = 0x400;
    #[cfg(windows)]
    const A_COPY_SOURCE: u32 = D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
    #[cfg(not(windows))]
    const A_COPY_SOURCE: u32 = 0x800;
    #[cfg(windows)]
    const A_RTAS_READ: u32 = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32;
    #[cfg(not(windows))]
    const A_RTAS_READ: u32 = 0x4000;
    #[cfg(windows)]
    const A_RTAS_WRITE: u32 = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32;
    #[cfg(not(windows))]
    const A_RTAS_WRITE: u32 = 0x8000;
    #[cfg(windows)]
    const A_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    #[cfg(not(windows))]
    const A_NO_ACCESS: u32 = 0x8000_0000;

    // Rule 1 (RX 6800): NEVER OR S_ALL with any other sync bit.
    if (sync_before & S_ALL) != 0 && sync_before != S_ALL {
        return Err("RX 6800 rule 1: SyncBefore ORs D3D12_BARRIER_SYNC_ALL with other bits");
    }
    if (sync_after & S_ALL) != 0 && sync_after != S_ALL {
        return Err("RX 6800 rule 1: SyncAfter ORs D3D12_BARRIER_SYNC_ALL with other bits");
    }

    // Rule 2 (RX 6800): NEVER put A_DSW in AccessBefore.
    if (access_before & A_DSW) != 0 {
        return Err("RX 6800 rule 2: AccessBefore contains D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE");
    }

    // Rule 3: NO_ACCESS must never be OR'd with other access bits and pairs only with SYNC_NONE.
    if (access_before & A_NO_ACCESS) != 0 && access_before != A_NO_ACCESS {
        return Err("RX 6800 rule 3: AccessBefore ORs NO_ACCESS with other bits");
    }
    if (access_after & A_NO_ACCESS) != 0 && access_after != A_NO_ACCESS {
        return Err("RX 6800 rule 3: AccessAfter ORs NO_ACCESS with other bits");
    }
    if (sync_before == S_NONE) != (access_before == A_NO_ACCESS) {
        return Err("RX 6800 rule 3: SyncBefore==NONE must pair exclusively with AccessBefore==NO_ACCESS");
    }
    if (sync_after == S_NONE) != (access_after == A_NO_ACCESS) {
        return Err("RX 6800 rule 3: SyncAfter==NONE must pair exclusively with AccessAfter==NO_ACCESS");
    }

    // Rule 4: Access bits must match their Sync stage; COMMON (0) is only valid with S_ALL.
    const fn check_pair(sync: u32, access: u32) -> Result<(), &'static str> {
        if sync == S_NONE && access == A_NO_ACCESS {
            return Ok(());
        }
        if sync == S_ALL {
            return Ok(());
        }
        if access == A_COMMON {
            return Err("RX 6800 rule 4: ACCESS_COMMON is illegal with non-ALL specific sync stages");
        }
        if (access & (A_COPY_SOURCE | A_COPY_DEST)) != 0 && (sync & S_COPY) == 0 {
            return Err("RX 6800 rule 4: COPY_SOURCE/COPY_DEST requires SYNC_COPY");
        }
        if (access & A_RTAS_WRITE) != 0 && (sync & (S_BUILD_RTAS | S_COPY_RTAS)) == 0 {
            return Err("RX 6800 rule 4: RTAS_WRITE requires SYNC_BUILD_RTAS or SYNC_COPY_RTAS");
        }
        if (access & A_RTAS_READ) != 0
            && (sync & (S_BUILD_RTAS | S_COPY_RTAS | S_EMIT_POSTBUILD | S_ALL_SHADING | S_COMPUTE | S_RAYTRACING)) == 0
        {
            return Err("RX 6800 rule 4: RTAS_READ requires RTAS/postbuild/shading sync");
        }
        if (access & A_UAV) != 0
            && (sync & (S_ALL_SHADING | S_COMPUTE | S_RAYTRACING | S_BUILD_RTAS | S_EMIT_POSTBUILD)) == 0
        {
            return Err("RX 6800 rule 4: UAV access requires shading/RTAS-build/postbuild sync");
        }
        if (access & A_SRV) != 0
            && (sync & (S_ALL_SHADING | S_COMPUTE | S_RAYTRACING | S_BUILD_RTAS)) == 0
        {
            return Err("RX 6800 rule 4: SRV access requires shading or BUILD_RTAS sync");
        }
        Ok(())
    }

    if let Err(e) = check_pair(sync_before, access_before) {
        return Err(e);
    }
    if let Err(e) = check_pair(sync_after, access_after) {
        return Err(e);
    }
    Ok(())
}

/// Validates an Enhanced Barrier tuple specifically for `D3D12_COMMAND_LIST_TYPE_COMPUTE` (`Q[3]`):
/// enforces all 4 RX 6800 rules PLUS strictly rejects graphics-only `D3D12_BARRIER_SYNC` stages
/// (`ALL_SHADING`, `VERTEX_SHADING`, `PIXEL_SHADING`, `RENDER_TARGET`, `DEPTH_STENCIL`, `DRAW`,
/// `INPUT_ASSEMBLER`, `INDEX_INPUT`, `RESOLVE`, `SHADING_RATE_IMAGE`) that D3D12 forbids on compute queues.
pub const fn validate_rx6800_compute_barrier(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) -> Result<(), &'static str> {
    if let Err(e) = validate_rx6800_barrier(sync_before, sync_after, access_before, access_after) {
        return Err(e);
    }
    #[cfg(windows)]
    const GFX_ONLY_SYNC: u32 = (D3D12_BARRIER_SYNC_DRAW.0
        | D3D12_BARRIER_SYNC_INDEX_INPUT.0
        | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
        | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
        | D3D12_BARRIER_SYNC_RENDER_TARGET.0
        | D3D12_BARRIER_SYNC_RESOLVE.0
        | D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0) as u32;
    #[cfg(not(windows))]
    const GFX_ONLY_SYNC: u32 = 0x0000_0002
        | 0x0000_0004
        | 0x0000_0008
        | 0x0000_0010
        | 0x0000_0100
        | 0x0000_0200
        | 0x0000_0400
        | 0x0000_1000
        | 0x0000_2000;

    if (sync_before & GFX_ONLY_SYNC) != 0 {
        return Err("RX 6800 Q[3] compute barrier: SyncBefore contains graphics-only sync bits");
    }
    if (sync_after & GFX_ONLY_SYNC) != 0 {
        return Err("RX 6800 Q[3] compute barrier: SyncAfter contains graphics-only sync bits");
    }
    Ok(())
}

/// Cached signature of a live TLAS's last GPU build, used to skip redundant unchanged TLAS rebuilds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlasBuildSignature {
    pub instance_count: u32,
    pub inst_hash: u64,
    pub blas_gen: u64,
    pub pc_gpuva: u64,
}

/// Lightweight 64 KiB-page readability cache invalidated whenever `(buffers_changed, remap_epoch)`
/// advances, preventing repeated `VirtualQuery` PTE walks across huge committed title pools.
#[derive(Default, Debug)]
pub struct ReadablePageCache {
    epoch: (u64, u64),
    pages: HashSet<u64>,
}

impl ReadablePageCache {
    const MAX_PAGES: usize = 4096;
    const MAX_INSERT_PER_QUERY: u64 = 256;

    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn epoch(&self) -> (u64, u64) {
        self.epoch
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Synchronizes cache epoch, clearing stale cached pages whenever `epoch` changes.
    /// Returns `true` if the cache was invalidated.
    pub fn sync_epoch(&mut self, epoch: (u64, u64)) -> bool {
        if self.epoch != epoch {
            self.pages.clear();
            self.epoch = epoch;
            true
        } else {
            false
        }
    }

    /// Returns `true` iff every 64 KiB page overlapping `[va, va + bytes)` is already verified
    /// readable at `epoch`.
    pub fn covers(&self, va: u64, bytes: u64, epoch: (u64, u64)) -> bool {
        if self.epoch != epoch || va == 0 || bytes == 0 {
            return false;
        }
        let Some(end) = va.checked_add(bytes) else {
            return false;
        };
        let first_p = va >> READ_CACHE_PAGE_SHIFT;
        let last_p = (end - 1) >> READ_CACHE_PAGE_SHIFT;
        (first_p..=last_p).all(|p| self.pages.contains(&p))
    }

    /// Caches fully-covered 64 KiB pages within a verified readable region `[r_lo, r_hi)`,
    /// centered around `[focus_va, focus_end)` and capped to avoid unbounded HashSet growth.
    pub fn insert_verified_region(
        &mut self,
        r_lo: u64,
        r_hi: u64,
        focus_va: u64,
        focus_end: u64,
        epoch: (u64, u64),
    ) {
        self.sync_epoch(epoch);
        if r_lo >= r_hi {
            return;
        }
        let reg_first = r_lo.div_ceil(READ_CACHE_PAGE_BYTES);
        let reg_last_excl = r_hi >> READ_CACHE_PAGE_SHIFT;
        if reg_first >= reg_last_excl {
            return;
        }
        let focus_first = (focus_va >> READ_CACHE_PAGE_SHIFT).max(reg_first);
        let focus_last_excl = focus_end
            .div_ceil(READ_CACHE_PAGE_BYTES)
            .min(reg_last_excl);
        let lo_p = focus_first;
        let hi_p = focus_last_excl
            .max(lo_p.saturating_add(16).min(reg_last_excl))
            .min(lo_p.saturating_add(Self::MAX_INSERT_PER_QUERY))
            .min(reg_last_excl);
        if self.pages.len().saturating_add((hi_p - lo_p) as usize) > Self::MAX_PAGES {
            self.pages.clear();
        }
        for p in lo_p..hi_p {
            self.pages.insert(p);
        }
    }

    /// Verifies `[va, va + bytes)` is readable at `epoch`, invoking `query_region(addr)` ONLY on
    /// uncached 64 KiB pages. `query_region` returns `Some((region_lo, region_hi))` for a
    /// committed, non-guard readable region covering `addr`, or `None` if unreadable.
    pub fn verify_range_with(
        &mut self,
        va: u64,
        bytes: u64,
        epoch: (u64, u64),
        mut query_region: impl FnMut(u64) -> Option<(u64, u64)>,
    ) -> bool {
        if va == 0 || bytes == 0 || bytes > (32 << 20) {
            return false;
        }
        let Some(end) = va.checked_add(bytes) else {
            return false;
        };
        self.sync_epoch(epoch);
        let mut cur = va;
        while cur < end {
            let p = cur >> READ_CACHE_PAGE_SHIFT;
            if self.pages.contains(&p) {
                cur = (p.saturating_add(1)) << READ_CACHE_PAGE_SHIFT;
                continue;
            }
            let Some((r_lo, r_hi)) = query_region(cur) else {
                return false;
            };
            if r_lo > cur || r_hi <= cur {
                return false;
            }
            self.insert_verified_region(r_lo, r_hi, cur, end, epoch);
            cur = r_hi;
        }
        true
    }
}

/// Fast 64-bit content hash over raw `D3D12_RAYTRACING_INSTANCE_DESC[]` bytes (8-byte word loop).
pub fn hash_tlas_instance_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (bytes.len() as u64);
    let mut chunks = bytes.chunks_exact(8);
    for c in chunks.by_ref() {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h ^= w.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h ^= tail.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Exact outcome of evaluating whether a TLAS rebuild can be skipped (for telemetry diagnostics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlasSkipDecision {
    /// Identical inputs & BLAS generation, no retiring BLAS needs epochs -> skip rebuild!
    Skip,
    /// `VICTORY_RT_TLAS_SKIP=0` disabled skipping.
    Disabled,
    /// First build of this TLAS (or live TLAS/bank slot invalid).
    NoPriorSignature,
    /// No CPU content hash available (instance buffer GPU-written / unreadable).
    NoHash,
    /// A displaced BLAS slice still requires subsequent TLAS rebuild epochs before safe freeing.
    RetirerNeedsEpoch,
    /// Global `RtasRegistry::blas_gen` advanced since the previous build of this TLAS.
    BlasGenChanged,
    /// Instance count changed since the previous build of this TLAS.
    CountChanged,
    /// Instance descriptor bytes changed since the previous build of this TLAS.
    HashChanged,
}

/// Pure decision predicate returning the exact skip/reject reason for a TLAS rebuild.
#[allow(clippy::too_many_arguments)]
pub fn tlas_skip_decision(
    skip_enabled: bool,
    cached: Option<TlasBuildSignature>,
    instance_count: u32,
    inst_hash: Option<u64>,
    blas_gen: u64,
    existing_gpuva: u64,
    bank_slot: u32,
    bank_gpuva: u64,
    retirer_needs_tlas: bool,
) -> TlasSkipDecision {
    if !skip_enabled {
        return TlasSkipDecision::Disabled;
    }
    let Some(prev) = cached else {
        return TlasSkipDecision::NoPriorSignature;
    };
    if existing_gpuva == 0
        || bank_slot == 0
        || bank_gpuva != existing_gpuva
        || prev.pc_gpuva != existing_gpuva
    {
        return TlasSkipDecision::NoPriorSignature;
    }
    let Some(hash) = inst_hash else {
        return TlasSkipDecision::NoHash;
    };
    if retirer_needs_tlas {
        return TlasSkipDecision::RetirerNeedsEpoch;
    }
    if prev.blas_gen != blas_gen {
        return TlasSkipDecision::BlasGenChanged;
    }
    if prev.instance_count != instance_count {
        return TlasSkipDecision::CountChanged;
    }
    if prev.inst_hash != hash {
        return TlasSkipDecision::HashChanged;
    }
    TlasSkipDecision::Skip
}

/// Pure decision predicate for skipping a redundant unchanged TLAS rebuild.
#[allow(clippy::too_many_arguments)]
pub fn should_skip_tlas_rebuild(
    skip_enabled: bool,
    cached: Option<TlasBuildSignature>,
    instance_count: u32,
    inst_hash: Option<u64>,
    blas_gen: u64,
    existing_gpuva: u64,
    bank_slot: u32,
    bank_gpuva: u64,
    retirer_needs_tlas: bool,
) -> bool {
    tlas_skip_decision(
        skip_enabled,
        cached,
        instance_count,
        inst_hash,
        blas_gen,
        existing_gpuva,
        bank_slot,
        bank_gpuva,
        retirer_needs_tlas,
    ) == TlasSkipDecision::Skip
}

/// Decision returned by [`TlasStaggerTracker::evaluate`] for secondary-TLAS staggered throttling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlasStaggerDecision {
    /// Must rebuild this TLAS on the current frame (primary, first build, urgent retire, or scheduled turn).
    Build,
    /// Already-live secondary TLAS skipped on this staggered frame (reuses valid live GPUVA & bank slot).
    StaggerSkip,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TlasTrackEntry {
    slot_idx: u64,
    last_instance_count: u32,
    last_seen_frame: u64,
    last_built_frame: u64,
}

/// Tracks active TLASes (`title_tlas_va`), identifies the primary TLAS (largest `instance_count`),
/// and schedules staggered rebuilds (`(frame + tlas_slot_idx) % stride == 0`) for already-live
/// secondary TLASes when `VICTORY_RT_TLAS_STRIDE > 1` (default `2` in `Rt30`, `1` in `Full`).
#[derive(Default, Debug)]
pub struct TlasStaggerTracker {
    tracks: HashMap<u64, TlasTrackEntry>,
    next_slot_idx: u64,
    primary_va: u64,
}

impl TlasStaggerTracker {
    const STALE_FRAMES: u64 = 120;

    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the currently elected primary TLAS `title_va` (largest `instance_count`), or `0` if none.
    #[inline]
    pub fn primary_va(&self) -> u64 {
        self.primary_va
    }

    /// Returns the stable stagger `slot_idx` assigned to `title_tlas_va`, if tracked.
    #[inline]
    pub fn slot_idx(&self, title_tlas_va: u64) -> Option<u64> {
        self.tracks.get(&title_tlas_va).map(|e| e.slot_idx)
    }

    fn elect_primary(&mut self) {
        let mut best_va = 0u64;
        let mut best_count = 0u32;
        let mut best_slot = u64::MAX;
        for (&va, e) in &self.tracks {
            if e.last_instance_count > best_count
                || (e.last_instance_count == best_count && e.slot_idx < best_slot)
            {
                best_va = va;
                best_count = e.last_instance_count;
                best_slot = e.slot_idx;
            }
        }
        self.primary_va = best_va;
    }

    fn observe(&mut self, title_tlas_va: u64, instance_count: u32, cur_frame: u64) -> TlasTrackEntry {
        // Prune long-unseen TLAS VAs (e.g., across level/resolution reallocations).
        if self.tracks.len() > 8 {
            self.tracks.retain(|&va, e| {
                va == title_tlas_va || cur_frame.saturating_sub(e.last_seen_frame) <= Self::STALE_FRAMES
            });
        }
        let next_slot = &mut self.next_slot_idx;
        let entry = *self.tracks.entry(title_tlas_va).and_modify(|e| {
            e.last_instance_count = instance_count;
            e.last_seen_frame = cur_frame;
        }).or_insert_with(|| {
            let slot_idx = *next_slot;
            *next_slot = next_slot.saturating_add(1);
            TlasTrackEntry {
                slot_idx,
                last_instance_count: instance_count,
                last_seen_frame: cur_frame,
                last_built_frame: 0,
            }
        });
        self.elect_primary();
        entry
    }

    /// Evaluates whether `title_tlas_va` can be stagger-skipped on `cur_frame`.
    ///
    /// ALWAYS returns [`TlasStaggerDecision::Build`] when:
    /// - `stride <= 1` (`Full` preset or `VICTORY_RT_TLAS_STRIDE=1` rollback), OR
    /// - `!is_live` (`ready_on_gpu == false`, `pc_gpuva == 0`, or bank slot invalid), OR
    /// - `title_tlas_va` is the primary TLAS (largest `instance_count`), OR
    /// - `retirer_urgent` (`retired_backlog > threshold` or low sub-heap headroom), OR
    /// - `(cur_frame + slot_idx) % stride == 0`, OR
    /// - this TLAS has gone `>= stride` frames without a build, OR was already built on `cur_frame`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        title_tlas_va: u64,
        instance_count: u32,
        cur_frame: u64,
        stride: u64,
        is_live: bool,
        retirer_urgent: bool,
    ) -> TlasStaggerDecision {
        if title_tlas_va == 0 || instance_count == 0 {
            return TlasStaggerDecision::Build;
        }
        let entry = self.observe(title_tlas_va, instance_count, cur_frame);
        if stride <= 1 || !is_live || retirer_urgent || title_tlas_va == self.primary_va {
            return TlasStaggerDecision::Build;
        }
        if cur_frame == entry.last_built_frame
            || cur_frame.saturating_sub(entry.last_built_frame) >= stride
        {
            return TlasStaggerDecision::Build;
        }
        if cur_frame.wrapping_add(entry.slot_idx).is_multiple_of(stride) {
            TlasStaggerDecision::Build
        } else {
            TlasStaggerDecision::StaggerSkip
        }
    }

    /// Records that `title_tlas_va` was actually built on `cur_frame`.
    pub fn note_built(&mut self, title_tlas_va: u64, instance_count: u32, cur_frame: u64) {
        if title_tlas_va == 0 {
            return;
        }
        let _ = self.observe(title_tlas_va, instance_count, cur_frame);
        if let Some(e) = self.tracks.get_mut(&title_tlas_va) {
            e.last_built_frame = cur_frame;
        }
    }

    /// Removes `title_tlas_va` (e.g., when cleared to 0 instances) and re-elects primary TLAS.
    pub fn remove(&mut self, title_tlas_va: u64) {
        if self.tracks.remove(&title_tlas_va).is_some() {
            self.elect_primary();
        }
    }
}

/// Coalescing slot allocator for `t252` (`SLOT_RT_GEOM_TABLE`) geometry records in
/// `1..RT_GEOM_MAX_RECORDS` (`0` is reserved as the null/sentinel record).
#[derive(Clone, Debug)]
pub struct GeomSlotAllocator {
    capacity: u32,
    next: u32,
    /// Sorted, disjoint, coalesced `(base, count)` free intervals within `1..next`.
    free: Vec<(u32, u32)>,
}

impl GeomSlotAllocator {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity: capacity.max(2),
            next: 1,
            free: Vec::new(),
        }
    }

    /// Allocates `count` contiguous slots strictly within `1..capacity`. Returns `0` if full
    /// (NEVER returns an out-of-bounds `geom_base`).
    pub fn allocate(&mut self, count: u32) -> u32 {
        let count = count.max(1);
        if count >= self.capacity {
            return 0;
        }
        // Best-fit free interval.
        let mut best: Option<(usize, u32)> = None;
        for (idx, &(_, sz)) in self.free.iter().enumerate() {
            if sz >= count && best.is_none_or(|(_, bsz)| sz < bsz) {
                best = Some((idx, sz));
                if sz == count {
                    break;
                }
            }
        }
        if let Some((pos, avail)) = best {
            let base = self.free[pos].0;
            if avail == count {
                self.free.remove(pos);
            } else {
                self.free[pos] = (base + count, avail - count);
            }
            return base;
        }
        if let Some(end) = self.next.checked_add(count)
            && end <= self.capacity
        {
            let base = self.next;
            self.next = end;
            return base;
        }
        0
    }

    /// Frees `[base, base + count)` after deferred retirement, coalescing adjacent ranges.
    pub fn free(&mut self, base: u32, count: u32) -> bool {
        if base == 0 || count == 0 {
            return false;
        }
        let Some(end) = base.checked_add(count) else {
            return false;
        };
        if end > self.next {
            return false;
        }
        let pos = self.free.partition_point(|&(b, _)| b < base);
        if pos > 0 && self.free[pos - 1].0 + self.free[pos - 1].1 > base {
            return false;
        }
        if pos < self.free.len() && end > self.free[pos].0 {
            return false;
        }
        self.free.insert(pos, (base, count));
        if pos + 1 < self.free.len() && self.free[pos].0 + self.free[pos].1 == self.free[pos + 1].0 {
            let next_sz = self.free.remove(pos + 1).1;
            self.free[pos].1 += next_sz;
        }
        if pos > 0 && self.free[pos - 1].0 + self.free[pos - 1].1 == self.free[pos].0 {
            let cur_sz = self.free.remove(pos).1;
            self.free[pos - 1].1 += cur_sz;
        }
        while let Some(&(last_b, last_c)) = self.free.last() {
            if last_b + last_c == self.next {
                self.free.pop();
                self.next = last_b;
            } else {
                break;
            }
        }
        true
    }
}

#[cfg(windows)]
struct SubHeapChunk {
    _heap: ID3D12Heap,
    buffer: ID3D12Resource,
    base_gpuva: u64,
    alloc: SubHeapFreeList,
}

/// Lazy GPU-only `DEFAULT` sub-heap for PC DXR 1.1 acceleration structures (`0 B` Host RAM).
/// Allocated strictly on demand in 64 MiB chunks up to `budget_bytes` (default `640 MiB`),
/// using coalescing best-fit free lists to prevent TLAS fragmentation OOM.
#[cfg(windows)]
pub struct DxrSubHeap {
    chunks: Vec<SubHeapChunk>,
    chunk_bytes: u64,
    budget_bytes: u64,
    committed_bytes: u64,
    live_bytes: u64,
}

#[cfg(windows)]
impl DxrSubHeap {
    pub fn new(chunk_bytes: u64, budget_bytes: u64) -> Self {
        let chunk_bytes = chunk_bytes.max(64 << 10).next_multiple_of(64 << 10);
        let budget_bytes = budget_bytes.max(chunk_bytes);
        Self {
            chunks: Vec::new(),
            chunk_bytes,
            budget_bytes,
            committed_bytes: 0,
            live_bytes: 0,
        }
    }

    pub fn committed_bytes(&self) -> u64 {
        self.committed_bytes
    }

    pub fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Total free headroom across uncommitted budget + free space inside committed chunks.
    pub fn available_bytes(&self) -> u64 {
        self.budget_bytes.saturating_sub(self.live_bytes)
    }

    /// Largest single contiguous free block across all committed chunks (plus uncommitted chunk room).
    pub fn largest_free_run(&self) -> u64 {
        let uncomm = self.budget_bytes.saturating_sub(self.committed_bytes);
        let in_chunks = self
            .chunks
            .iter()
            .map(|c| c.alloc.largest_free_run())
            .max()
            .unwrap_or(0);
        in_chunks.max(uncomm.min(self.chunk_bytes))
    }

    /// Allocates a 256-byte-aligned acceleration-structure slice in `D3D12_HEAP_TYPE_DEFAULT` (`0 B` Host RAM)
    /// using global best-fit across all chunks before bumping or growing.
    pub fn allocate(&mut self, device: &ID3D12Device, size_bytes: u64) -> Option<AsSlice> {
        let size = size_bytes.max(AS_ALIGN).next_multiple_of(AS_ALIGN);

        // 1. Global best-fit across all chunks' coalesced free lists.
        let mut best_free: Option<(usize, usize, u64)> = None;
        for (chunk_idx, chunk) in self.chunks.iter().enumerate() {
            if let Some((pos, hole_sz)) = chunk.alloc.find_best_fit(size)
                && best_free.is_none_or(|(_, _, bsz)| hole_sz < bsz)
            {
                best_free = Some((chunk_idx, pos, hole_sz));
                if hole_sz == size {
                    break;
                }
            }
        }
        if let Some((chunk_idx, pos, _)) = best_free {
            let chunk = &mut self.chunks[chunk_idx];
            let off = chunk.alloc.take_free_at(pos, size);
            self.live_bytes += size;
            return Some(AsSlice {
                chunk_idx,
                offset: off,
                size,
                pc_gpuva: chunk.base_gpuva + off,
            });
        }

        // 2. Bump-allocate from an existing chunk with remaining tail capacity.
        for (chunk_idx, chunk) in self.chunks.iter_mut().enumerate() {
            if let Some(off) = chunk.alloc.alloc_bump(size) {
                self.live_bytes += size;
                return Some(AsSlice {
                    chunk_idx,
                    offset: off,
                    size,
                    pc_gpuva: chunk.base_gpuva + off,
                });
            }
        }

        // 3. Grow by one GPU-only `DEFAULT` chunk if within `budget_bytes`.
        let new_chunk_bytes = self.chunk_bytes.max(size.next_multiple_of(64 << 10));
        if self.committed_bytes.saturating_add(new_chunk_bytes) > self.budget_bytes {
            tracing::warn!(
                committed_mb = self.committed_bytes >> 20,
                live_mb = self.live_bytes >> 20,
                largest_free_kb = self.largest_free_run() >> 10,
                budget_mb = self.budget_bytes >> 20,
                requested = size,
                "DXR GPU-only sub-heap budget reached"
            );
            return None;
        }
        let chunk_idx = self.chunks.len();
        let mut chunk = Self::create_chunk(device, new_chunk_bytes, chunk_idx)?;
        let off = chunk.alloc.alloc_bump(size)?;
        let base_gpuva = chunk.base_gpuva;
        self.committed_bytes += new_chunk_bytes;
        self.chunks.push(chunk);
        self.live_bytes += size;
        Some(AsSlice {
            chunk_idx,
            offset: off,
            size,
            pc_gpuva: base_gpuva + off,
        })
    }

    /// Returns a slice to its chunk's coalescing free list (caller must ensure deferred retirement passed).
    pub fn free(&mut self, slice: AsSlice) {
        if let Some(chunk) = self.chunks.get_mut(slice.chunk_idx) {
            if chunk.alloc.free(slice.offset, slice.size) {
                self.live_bytes = self.live_bytes.saturating_sub(slice.size);
            } else {
                tracing::error!(
                    chunk_idx = slice.chunk_idx,
                    offset = slice.offset,
                    size = slice.size,
                    "DXR sub-heap rejected invalid or duplicate free"
                );
            }
        }
    }

    /// Returns the underlying D3D12 buffer resource for a slice's chunk (for barriers/diagnostics).
    pub fn buffer(&self, chunk_idx: usize) -> Option<&ID3D12Resource> {
        self.chunks.get(chunk_idx).map(|c| &c.buffer)
    }

    /// Finds which sub-heap chunk contains `va` (for DRED page-fault diagnostics).
    pub fn find_va(&self, va: u64) -> Option<(usize, u64, u64)> {
        for (idx, c) in self.chunks.iter().enumerate() {
            let cap = c.alloc.capacity();
            if va >= c.base_gpuva && va < c.base_gpuva.saturating_add(cap) {
                return Some((idx, va - c.base_gpuva, cap));
            }
        }
        None
    }

    fn create_chunk(device: &ID3D12Device, bytes: u64, chunk_idx: usize) -> Option<SubHeapChunk> {
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: bytes,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: valid heap description on live device.
        unsafe { device.CreateHeap(&heap_desc, &mut heap) }.ok()?;
        let heap = heap?;
        crate::host::name(&heap, || format!("rtas_subheap_heap_{chunk_idx}"));

        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: placed acceleration-structure buffer covering the GPU-only `DEFAULT` heap.
        unsafe {
            device.CreatePlacedResource(
                &heap,
                0,
                &buf_desc,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                None,
                &mut buffer,
            )
        }
        .ok()?;
        let buffer = buffer?;
        crate::host::name(&buffer, || format!("rtas_subheap_chunk_{chunk_idx}"));
        // SAFETY: live buffer resource.
        let base_gpuva = unsafe { buffer.GetGPUVirtualAddress() };
        tracing::info!(
            chunk_mb = bytes >> 20,
            base_gpuva = format_args!("{base_gpuva:#x}"),
            "DXR 1.1 GPU-only DEFAULT sub-heap chunk allocated (0 B Host RAM)"
        );
        Some(SubHeapChunk {
            _heap: heap,
            buffer,
            base_gpuva,
            alloc: SubHeapFreeList::new(bytes),
        })
    }
}

/// Queries `D3D12_FEATURE_D3D12_OPTIONS5::RaytracingTier` on `device`.
#[cfg(windows)]
pub fn query_raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain feature query struct of its exact size.
    let ok = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut opts).cast(),
                size_of_val(&opts) as u32,
            )
            .is_ok()
    };
    if ok {
        opts.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Returns `true` iff `device` supports `D3D12_RAYTRACING_TIER_1_1` (or higher) and implements `ID3D12Device5`.
#[cfg(windows)]
pub fn dxr_1_1_supported(device: &ID3D12Device) -> bool {
    query_raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0 && device.cast::<ID3D12Device5>().is_ok()
}

/// Cached serialized GPU hash table keyed by `(blas_gen, min_capacity)` when no pending
/// list-local BLASes exist for the requesting command list.
struct CachedGpuHashTable {
    blas_gen: u64,
    min_capacity: usize,
    table: Vec<TlasHashEntry>,
}

/// Registry mapping 40-bit Xbox BLAS/TLAS VAs to native PC DXR 1.1 acceleration structures,
/// backed by a lazy GPU-only `DEFAULT` sub-heap (`0 B` Host RAM).
pub struct RtasRegistry {
    entries: HashMap<u64, RtasEntry>,
    slices: HashMap<u64, AsSlice>,
    next_gen: u64,
    /// Monotonic BLAS-table generation incremented whenever any visible BLAS entry is inserted,
    /// becomes GPU-visible (`ready_on_gpu` / `Q[3]` submitted), is compacted, or is removed/evicted.
    blas_gen: u64,
    /// Active count of list-local (`!ready_on_gpu && q3_fence_val == 0 && origin_list_raw != 0`)
    /// BLAS entries per `origin_list_raw`, allowing O(1) cache eligibility checks in `build_gpu_hash_table_cached`.
    pending_local_lists: HashMap<usize, u32>,
    /// Reusable CPU cache of the open-addressed GPU hash table for `(blas_gen, min_capacity)`
    /// (shared across all 5 TLAS builds per frame with zero HashMap scans or allocations!).
    cached_hash_table: Option<CachedGpuHashTable>,
    geom_slots: GeomSlotAllocator,
    budget_bytes: u64,
    #[cfg(windows)]
    subheap: Option<DxrSubHeap>,
    #[cfg(windows)]
    dxr_checked: Option<bool>,
}

// SAFETY: D3D12 heaps/resources are free-threaded; all registry mutations happen under Mutex.
unsafe impl Send for RtasRegistry {}

impl Default for RtasRegistry {
    fn default() -> Self {
        Self::new(MAX_DXR_SUBHEAP_BYTES)
    }
}

impl RtasRegistry {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            entries: HashMap::new(),
            slices: HashMap::new(),
            next_gen: 1,
            blas_gen: 1,
            pending_local_lists: HashMap::new(),
            cached_hash_table: None,
            geom_slots: GeomSlotAllocator::new(RT_GEOM_MAX_RECORDS),
            budget_bytes: budget_bytes.clamp(64 << 20, MAX_DXR_SUBHEAP_BYTES),
            #[cfg(windows)]
            subheap: None,
            #[cfg(windows)]
            dxr_checked: None,
        }
    }

    #[inline]
    fn pending_local_key(e: &RtasEntry) -> Option<usize> {
        (!e.is_tlas && e.pc_gpuva != 0 && !e.ready_on_gpu && e.q3_fence_val == 0 && e.origin_list_raw != 0)
            .then_some(e.origin_list_raw)
    }

    #[inline]
    fn note_local_add(&mut self, list_raw: usize) {
        *self.pending_local_lists.entry(list_raw).or_insert(0) += 1;
    }

    #[inline]
    fn note_local_remove(&mut self, list_raw: usize) {
        if let Some(cnt) = self.pending_local_lists.get_mut(&list_raw) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.pending_local_lists.remove(&list_raw);
            }
        }
    }

    /// Returns `true` iff `current_list_raw` owns at least one pending list-local BLAS not yet
    /// visible globally (`!ready_on_gpu && q3_fence_val == 0`). Strictly O(1).
    #[inline]
    pub fn has_pending_local_blas(&self, current_list_raw: usize) -> bool {
        current_list_raw != 0
            && self
                .pending_local_lists
                .get(&current_list_raw)
                .copied()
                .unwrap_or(0)
                > 0
    }

    /// Current monotonic BLAS-table generation (changes whenever any BLAS entry changes visibility or GPUVA).
    #[inline]
    pub fn blas_gen(&self) -> u64 {
        self.blas_gen
    }

    #[inline]
    fn bump_blas_gen(&mut self) {
        self.blas_gen = self.blas_gen.wrapping_add(1).max(1);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Allocates a bounded geometry-table base slot (`geom_base`) in `1..RT_GEOM_MAX_RECORDS`
    /// for a BLAS with `num_geoms` geometries (`0` if saturated; NEVER out-of-bounds).
    pub fn alloc_geom_base(&mut self, num_geoms: u32) -> u32 {
        self.geom_slots.allocate(num_geoms)
    }

    /// Returns a retired `(geom_base, geom_count)` range back to the `t252` slot allocator
    /// and schedules refcount release of any pinned `SHADOW_SRV_SLOTS` owned by `base`.
    pub fn free_geom_range(&mut self, base: u32, count: u32) {
        let _ = self.geom_slots.free(base, count);
        #[cfg(windows)]
        if base != 0 {
            release_geom_pins_deferred(base);
        }
    }

    /// Inserts or replaces the mapping for `title_va`, advancing its generation counter.
    pub fn insert(
        &mut self,
        title_va: u64,
        pc_gpuva: u64,
        geom_base: u32,
        compacted: bool,
        size_bytes: u64,
        is_tlas: bool,
    ) -> RtasEntry {
        self.insert_with_meta(title_va, pc_gpuva, geom_base, 0, compacted, size_bytes, is_tlas, 0)
    }

    /// Inserts or replaces the mapping for `title_va` with `geom_count` and `last_used_frame`.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_with_meta(
        &mut self,
        title_va: u64,
        pc_gpuva: u64,
        geom_base: u32,
        geom_count: u32,
        compacted: bool,
        size_bytes: u64,
        is_tlas: bool,
        current_frame: u64,
    ) -> RtasEntry {
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let safe_geom_base = if geom_base != 0
            && u64::from(geom_base) + u64::from(geom_count) <= u64::from(RT_GEOM_MAX_RECORDS)
        {
            geom_base
        } else {
            0
        };
        let safe_geom_count = if safe_geom_base != 0 { geom_count } else { 0 };
        let entry = RtasEntry {
            pc_gpuva,
            geom_base: safe_geom_base,
            geom_count: safe_geom_count,
            compacted,
            generation,
            size_bytes,
            is_tlas,
            last_used_frame: current_frame,
            ready_on_gpu: true,
            origin_list_raw: 0,
            q3_fence_val: 0,
        };
        if let Some(old) = self.entries.insert(title_va, entry)
            && let Some(list_raw) = Self::pending_local_key(&old)
        {
            self.note_local_remove(list_raw);
        }
        if !is_tlas {
            self.bump_blas_gen();
        }
        entry
    }

    /// Marks `title_va` as pending GPU build on `origin_list_raw` so out-of-order parallel-translated
    /// TLAS lists NEVER reference an unbuilt BLAS slice before `origin_list_raw` finishes on the GPU.
    pub fn set_pending_gpu(&mut self, title_va: u64, origin_list_raw: usize) {
        let mut old_local = None;
        let mut new_local = None;
        if let Some(e) = self.entries.get_mut(&title_va) {
            old_local = Self::pending_local_key(e);
            e.ready_on_gpu = false;
            e.origin_list_raw = origin_list_raw;
            e.q3_fence_val = 0;
            new_local = Self::pending_local_key(e);
        }
        if old_local != new_local {
            if let Some(old_l) = old_local {
                self.note_local_remove(old_l);
            }
            if let Some(new_l) = new_local {
                self.note_local_add(new_l);
            }
        }
    }

    /// Marks `title_va` as submitted on async compute `Q[3]` at `q3_fence_val`, making it safely
    /// visible to Q[0] TLAS builds that GPU-wait on `q3_fence >= q3_fence_val`.
    pub fn mark_q3_submitted(&mut self, title_va: u64, pc_gpuva: u64, q3_fence_val: u64) {
        if q3_fence_val == 0 {
            return;
        }
        let mut changed = false;
        let mut old_local = None;
        if let Some(e) = self.entries.get_mut(&title_va)
            && e.pc_gpuva == pc_gpuva
            && !e.ready_on_gpu
        {
            old_local = Self::pending_local_key(e);
            if e.q3_fence_val != q3_fence_val {
                e.q3_fence_val = q3_fence_val;
                changed = true;
            }
        }
        if let Some(old_l) = old_local {
            self.note_local_remove(old_l);
        }
        if changed {
            self.bump_blas_gen();
        }
    }

    /// Marks `title_va` as GPU-ready once the submission that built `pc_gpuva` has landed.
    pub fn mark_ready_on_gpu(&mut self, title_va: u64, pc_gpuva: u64) {
        let mut became_visible = false;
        let mut old_local = None;
        if let Some(e) = self.entries.get_mut(&title_va)
            && e.pc_gpuva == pc_gpuva
        {
            old_local = Self::pending_local_key(e);
            if !e.is_tlas && !e.ready_on_gpu && e.q3_fence_val == 0 {
                became_visible = true;
            }
            e.ready_on_gpu = true;
            e.origin_list_raw = 0;
            e.q3_fence_val = 0;
        }
        if let Some(old_l) = old_local {
            self.note_local_remove(old_l);
        }
        if became_visible {
            self.bump_blas_gen();
        }
    }

    /// Marks a live TLAS entry (`is_tlas && pc_gpuva != 0`) as GPU-ready once its first Q[0]
    /// build fence has landed (handles pipelined frames where a newer TLAS slice may already be
    /// queued ahead on FIFO Q[0] when the first build's fence completes; never bumps `blas_gen`).
    pub fn mark_tlas_ready_on_gpu(&mut self, title_va: u64) {
        if let Some(e) = self.entries.get_mut(&title_va)
            && e.is_tlas
            && e.pc_gpuva != 0
        {
            e.ready_on_gpu = true;
            e.origin_list_raw = 0;
        }
    }

    /// Removes an unsubmitted/cancelled pending BLAS entry (only if it still matches `pc_gpuva`
    /// and was never submitted to any GPU queue), returning its owned slice for safe recycling.
    pub fn cancel_pending_blas(&mut self, title_va: u64, pc_gpuva: u64) -> Option<AsSlice> {
        let is_pending_match = self.entries.get(&title_va).is_some_and(|e| {
            !e.is_tlas && e.pc_gpuva == pc_gpuva && !e.ready_on_gpu && e.q3_fence_val == 0
        });
        if !is_pending_match {
            return None;
        }
        if let Some(e) = self.entries.remove(&title_va) {
            if let Some(old_l) = Self::pending_local_key(&e) {
                self.note_local_remove(old_l);
            }
            if e.geom_base != 0 && e.geom_count != 0 {
                self.free_geom_range(e.geom_base, e.geom_count);
            }
            self.bump_blas_gen();
        }
        self.slices.remove(&title_va)
    }

    /// Updates `last_used_frame` for a live entry (used when skipping a redundant TLAS rebuild).
    pub fn touch_last_used_frame(&mut self, title_va: u64, frame: u64) {
        if let Some(e) = self.entries.get_mut(&title_va) {
            e.last_used_frame = frame;
        }
    }

    /// Looks up the PC DXR entry for `title_va`.
    pub fn get(&self, title_va: u64) -> Option<RtasEntry> {
        self.entries.get(&title_va).copied()
    }

    /// Removes `title_va` from the registry (and frees any sub-heap slice owned by it).
    pub fn remove(&mut self, title_va: u64) -> Option<RtasEntry> {
        let entry = self.entries.remove(&title_va)?;
        if let Some(old_l) = Self::pending_local_key(&entry) {
            self.note_local_remove(old_l);
        }
        if !entry.is_tlas {
            self.bump_blas_gen();
        }
        if entry.geom_base != 0 && entry.geom_count != 0 {
            self.free_geom_range(entry.geom_base, entry.geom_count);
        }
        #[cfg(windows)]
        if let Some(slice) = self.slices.remove(&title_va)
            && let Some(heap) = self.subheap.as_mut()
        {
            heap.free(slice);
        }
        #[cfg(not(windows))]
        let _ = self.slices.remove(&title_va);
        Some(entry)
    }

    /// Removes `title_va` from the registry WITHOUT freeing its slice or `t252` geom range,
    /// returning them so the caller can retire them strictly behind GPU fence + `+4` frame grace.
    pub fn remove_deferred(&mut self, title_va: u64) -> Option<(RtasEntry, Option<AsSlice>)> {
        let entry = self.entries.remove(&title_va)?;
        if let Some(old_l) = Self::pending_local_key(&entry) {
            self.note_local_remove(old_l);
        }
        if !entry.is_tlas {
            self.bump_blas_gen();
        }
        let slice = self.slices.remove(&title_va);
        Some((entry, slice))
    }

    /// Evicts oldest unused BLAS entries (`current_frame >= last_used_frame + min_age_frames`)
    /// up to `target_bytes`, returning their displaced slices and `t252` geom ranges for
    /// deferred retirement (NEVER immediately freed into the sub-heap!).
    pub fn evict_oldest_unused_blas(
        &mut self,
        current_frame: u64,
        min_age_frames: u64,
        target_bytes: u64,
    ) -> Vec<(AsSlice, Option<(u32, u32)>)> {
        if target_bytes == 0 {
            return Vec::new();
        }
        let mut candidates: Vec<(u64, u64, u64)> = self
            .entries
            .iter()
            .filter_map(|(&va, e)| {
                if !e.is_tlas
                    && e.pc_gpuva != 0
                    && current_frame >= e.last_used_frame.saturating_add(min_age_frames)
                    && self.slices.contains_key(&va)
                {
                    Some((e.last_used_frame, e.generation, va))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_unstable();
        let mut evicted = Vec::new();
        let mut reclaimed = 0u64;
        for (_, _, va) in candidates {
            if reclaimed >= target_bytes {
                break;
            }
            if let Some((entry, Some(slice))) = self.remove_deferred(va) {
                reclaimed = reclaimed.saturating_add(slice.size);
                let gr = (entry.geom_base != 0 && entry.geom_count != 0)
                    .then_some((entry.geom_base, entry.geom_count));
                evicted.push((slice, gr));
            }
        }
        evicted
    }

    /// Updates an existing BLAS entry after `CopyRaytracingAccelerationStructure(COMPACT)`,
    /// returning the updated entry AND any displaced uncompacted [`AsSlice`] so the caller
    /// can retire it strictly after the GPU fence lands (zero GPU use-after-free).
    pub fn mark_compacted_deferred(
        &mut self,
        title_va: u64,
        new_pc_gpuva: u64,
        new_size_bytes: u64,
        new_slice: Option<AsSlice>,
    ) -> Option<(RtasEntry, Option<AsSlice>)> {
        let old_local;
        let updated = {
            let existing = self.entries.get_mut(&title_va)?;
            old_local = Self::pending_local_key(existing);
            let generation = self.next_gen;
            self.next_gen = self.next_gen.wrapping_add(1).max(1);
            existing.pc_gpuva = new_pc_gpuva;
            existing.compacted = true;
            existing.size_bytes = new_size_bytes;
            existing.generation = generation;
            existing.ready_on_gpu = true;
            existing.origin_list_raw = 0;
            existing.q3_fence_val = 0;
            *existing
        };
        if let Some(old_l) = old_local {
            self.note_local_remove(old_l);
        }
        self.bump_blas_gen();
        let old = new_slice.and_then(|slice| self.slices.insert(title_va, slice));
        Some((updated, old))
    }

    /// Updates an existing BLAS entry after `CopyRaytracingAccelerationStructure(COMPACT)`
    /// and immediately recycles any displaced slice (caller guarantees GPU completion).
    pub fn mark_compacted(
        &mut self,
        title_va: u64,
        new_pc_gpuva: u64,
        new_size_bytes: u64,
        new_slice: Option<AsSlice>,
    ) -> Option<RtasEntry> {
        let (updated, old) =
            self.mark_compacted_deferred(title_va, new_pc_gpuva, new_size_bytes, new_slice)?;
        if let Some(old_slice) = old {
            self.free_slice(old_slice);
        }
        Some(updated)
    }

    /// Replaces the tracked slice for `title_va`, returning any displaced slice for fence-gated retirement.
    pub fn replace_slice(&mut self, title_va: u64, new_slice: AsSlice) -> Option<AsSlice> {
        self.slices.insert(title_va, new_slice)
    }

    /// Returns a retired [`AsSlice`] to the GPU-only sub-heap after its GPU fence has landed.
    pub fn free_slice(&mut self, slice: AsSlice) {
        #[cfg(windows)]
        if let Some(heap) = self.subheap.as_mut() {
            heap.free(slice);
        }
        #[cfg(not(windows))]
        let _ = slice;
    }

    /// Returns `(blas_count, tlas_count)` currently registered.
    pub fn counts(&self) -> (usize, usize) {
        let mut blas = 0usize;
        let mut tlas = 0usize;
        for e in self.entries.values() {
            if e.is_tlas {
                tlas += 1;
            } else {
                blas += 1;
            }
        }
        (blas, tlas)
    }

    /// Evicts any entries whose `[va, va + size)` overlaps `[start_va, start_va + len)`.
    pub fn evict_overlapping(&mut self, start_va: u64, len: u64) -> usize {
        if len == 0 {
            return 0;
        }
        let end_va = start_va.saturating_add(len);
        let victims: Vec<u64> = self
            .entries
            .iter()
            .filter_map(|(&va, e)| {
                let e_end = va.saturating_add(e.size_bytes.max(AS_ALIGN));
                (va < end_va && e_end > start_va).then_some(va)
            })
            .collect();
        let count = victims.len();
        for va in victims {
            self.remove(va);
        }
        count
    }

    /// Lazily allocates a 256-byte-aligned GPU-only `DEFAULT` acceleration structure slice.
    /// Strictly refuses to allocate unless `device` supports `D3D12_RAYTRACING_TIER_1_1`
    /// (and `mode.uses_dxr()` when called via the global runtime path).
    #[cfg(windows)]
    pub fn allocate_as_for_mode(
        &mut self,
        mode: RtMode,
        device: &ID3D12Device,
        size_bytes: u64,
    ) -> Option<AsSlice> {
        if !mode.uses_dxr() {
            return None;
        }
        let supported = *self.dxr_checked.get_or_insert_with(|| {
            let tier = query_raytracing_tier(device);
            let ok = tier.0 >= D3D12_RAYTRACING_TIER_1_1.0 && device.cast::<ID3D12Device5>().is_ok();
            tracing::info!(tier = tier.0, ok, "DXR 1.1 feature check (OPTIONS5)");
            ok
        });
        if !supported {
            return None;
        }
        let budget = self.budget_bytes;
        let heap = self
            .subheap
            .get_or_insert_with(|| DxrSubHeap::new(DEFAULT_SUBHEAP_CHUNK_BYTES, budget));
        heap.allocate(device, size_bytes)
    }

    /// Tracks `slice` against `title_va` so subsequent compaction/removal recycles it.
    pub fn attach_slice(&mut self, title_va: u64, slice: AsSlice) {
        self.slices.insert(title_va, slice);
    }

    /// Returns whether the GPU-only sub-heap has been initialized.
    #[cfg(windows)]
    pub fn has_subheap(&self) -> bool {
        self.subheap.is_some()
    }

    /// Returns committed VRAM bytes of the GPU-only sub-heap (0 when lazy/uninitialized).
    #[cfg(windows)]
    pub fn subheap_committed_bytes(&self) -> u64 {
        self.subheap.as_ref().map_or(0, DxrSubHeap::committed_bytes)
    }

    /// Returns live allocated VRAM bytes in the GPU-only sub-heap (0 when lazy/uninitialized).
    #[cfg(windows)]
    pub fn subheap_live_bytes(&self) -> u64 {
        self.subheap.as_ref().map_or(0, DxrSubHeap::live_bytes)
    }

    /// Returns available VRAM headroom in the GPU-only sub-heap (`budget - live`).
    #[cfg(windows)]
    pub fn subheap_available_bytes(&self) -> u64 {
        self.subheap
            .as_ref()
            .map_or(self.budget_bytes, DxrSubHeap::available_bytes)
    }

    /// Returns the underlying D3D12 buffer for a sub-heap chunk index.
    #[cfg(windows)]
    pub fn chunk_buffer(&self, chunk_idx: usize) -> Option<&ID3D12Resource> {
        self.subheap.as_ref().and_then(|h| h.buffer(chunk_idx))
    }

    /// Finds which DXR sub-heap chunk contains `va` (for DRED page-fault diagnostics).
    #[cfg(windows)]
    pub fn find_subheap_va(&self, va: u64) -> Option<(usize, u64, u64)> {
        self.subheap.as_ref().and_then(|h| h.find_va(va))
    }

    fn populate_gpu_hash_table(
        entries: &HashMap<u64, RtasEntry>,
        min_capacity: usize,
        current_list_raw: usize,
        table: &mut Vec<TlasHashEntry>,
    ) {
        let is_visible = |e: &RtasEntry| -> bool {
            !e.is_tlas
                && e.pc_gpuva != 0
                && (e.ready_on_gpu
                    || e.q3_fence_val != 0
                    || (current_list_raw != 0 && e.origin_list_raw == current_list_raw))
        };
        let blas_count = entries.values().filter(|e| is_visible(e)).count();
        let cap = (blas_count.saturating_mul(2).max(min_capacity).max(16)).next_power_of_two();
        let mask = (cap - 1) as u32;
        table.clear();
        table.resize(cap, TlasHashEntry::default());
        for (&title_va, entry) in entries {
            if title_va == 0 || !is_visible(entry) {
                continue;
            }
            let mut slot = (hash_title_va(title_va) & mask) as usize;
            for _ in 0..cap {
                if table[slot].title_va_lo == 0 && table[slot].title_va_hi == 0 {
                    table[slot] = TlasHashEntry {
                        title_va_lo: title_va as u32,
                        title_va_hi: (title_va >> 32) as u32,
                        pc_gpuva_lo: entry.pc_gpuva as u32,
                        pc_gpuva_hi: (entry.pc_gpuva >> 32) as u32,
                        geom_base: entry.geom_base,
                        flags: u32::from(entry.compacted),
                        _pad0: 0,
                        _pad1: 0,
                    };
                    break;
                }
                slot = (slot + 1) & (mask as usize);
            }
        }
    }

    /// Builds a power-of-two open-addressed GPU hash table of all GPU-ready BLAS entries (plus
    /// Q[3]-submitted BLASes and BLASes recorded earlier on `current_list_raw`) for [`TLAS_PATCH_HLSL`].
    pub fn build_gpu_hash_table_for_list(
        &self,
        min_capacity: usize,
        current_list_raw: usize,
    ) -> Vec<TlasHashEntry> {
        let mut table = Vec::new();
        Self::populate_gpu_hash_table(&self.entries, min_capacity, current_list_raw, &mut table);
        table
    }

    /// Cached per-`blas_gen` GPU hash table builder:
    /// - When `current_list_raw` has NO pending list-local BLASes (99%+ of TLAS builds, including
    ///   all async `Q[3]` frames), reuses the cached serialized `Vec<TlasHashEntry>` in O(1) with
    ///   zero HashMap iteration and zero heap allocation across all TLAS builds at the same `blas_gen`!
    /// - On `blas_gen` advance, rebuilds directly into the cached `Vec` (reusing its heap allocation).
    /// - When `current_list_raw` has pending list-local BLASes, builds an owned table without
    ///   polluting the shared `blas_gen` cache.
    pub fn build_gpu_hash_table_cached(
        &mut self,
        min_capacity: usize,
        current_list_raw: usize,
    ) -> Cow<'_, [TlasHashEntry]> {
        if self.has_pending_local_blas(current_list_raw) {
            return Cow::Owned(self.build_gpu_hash_table_for_list(min_capacity, current_list_raw));
        }
        let need_rebuild = self.cached_hash_table.as_ref().is_none_or(|c| {
            c.blas_gen != self.blas_gen || c.min_capacity != min_capacity
        });
        if need_rebuild {
            let cache = self.cached_hash_table.get_or_insert_with(|| CachedGpuHashTable {
                blas_gen: 0,
                min_capacity,
                table: Vec::new(),
            });
            Self::populate_gpu_hash_table(&self.entries, min_capacity, 0, &mut cache.table);
            cache.blas_gen = self.blas_gen;
            cache.min_capacity = min_capacity;
        }
        Cow::Borrowed(&self.cached_hash_table.as_ref().unwrap().table)
    }

    /// Builds a power-of-two open-addressed GPU hash table of all GPU-ready BLAS entries for [`TLAS_PATCH_HLSL`].
    pub fn build_gpu_hash_table(&self, min_capacity: usize) -> Vec<TlasHashEntry> {
        self.build_gpu_hash_table_for_list(min_capacity, 0)
    }

    /// Returns the highest in-flight `Q[3]` fence value among visible BLAS entries so `Q[0]` can
    /// issue a GPU-side `q0.Wait(&q3_fence, needed_val)` before running a TLAS build.
    pub fn max_in_flight_q3_fence(&self) -> u64 {
        self.entries
            .values()
            .filter(|e| !e.is_tlas && e.pc_gpuva != 0 && !e.ready_on_gpu && e.q3_fence_val != 0)
            .map(|e| e.q3_fence_val)
            .max()
            .unwrap_or(0)
    }
}

/// Permanent 64-slot RTAS bank allocator (slot `0` = null RTAS `Location=0`,
/// slots `1..64` = 3x16 double-buffered live PC TLAS slots + 15 overflow slots).
///
/// Old slots displaced by TLAS rebuilds are NEVER reused until their GPU submission
/// fence completes via [`RtasBank::reclaim`].
pub struct RtasBank {
    /// Active mapping `title_tlas_va -> (pc_tlas_gpuva, bank_slot)`.
    active: HashMap<u64, (u64, u32)>,
    /// Free bank slots in `1..RTAS_BANK_SLOTS`.
    free: VecDeque<u32>,
    /// Displaced slots awaiting flight fence assignment.
    uncommitted_retire: Vec<u32>,
    /// Displaced slots awaiting GPU fence completion: `(fence_value, slot)`.
    in_flight_retire: VecDeque<(u64, u32)>,
}

impl Default for RtasBank {
    fn default() -> Self {
        Self::new()
    }
}

impl RtasBank {
    pub fn new() -> Self {
        Self {
            active: HashMap::new(),
            free: (1..RTAS_BANK_SLOTS).collect(),
            uncommitted_retire: Vec::new(),
            in_flight_retire: VecDeque::new(),
        }
    }

    /// Assigns a fresh double-buffered bank slot (`1..64`) for `title_tlas_va -> pc_tlas_gpuva`,
    /// returning `(new_slot, displaced_old_slot)` so a per-`HostList` flight owns retirement of
    /// `displaced_old_slot` strictly behind its own submission fence!
    pub fn assign_deferred(&mut self, title_tlas_va: u64, pc_tlas_gpuva: u64) -> (u32, Option<u32>) {
        if title_tlas_va == 0 || pc_tlas_gpuva == 0 {
            let removed = self.active.remove(&title_tlas_va);
            if removed.is_some() {
                bump_tlas_view_epoch();
            }
            let old = removed.and_then(|(_, s)| (s != 0).then_some(s));
            return (0, old);
        }
        let prev = self.active.get(&title_tlas_va).copied();
        let prev_slot = prev.map(|(_, s)| s).unwrap_or(0);
        let new_slot = if let Some(s) = self.free.pop_front() {
            s
        } else if prev_slot != 0 {
            self.active.insert(title_tlas_va, (pc_tlas_gpuva, prev_slot));
            if prev.is_none_or(|(va, _)| va != pc_tlas_gpuva) {
                bump_tlas_view_epoch();
            }
            return (prev_slot, None);
        } else if let Some((_, oldest)) = self.in_flight_retire.pop_front() {
            oldest
        } else {
            return (0, None);
        };
        let displaced = (prev_slot != 0 && prev_slot != new_slot).then_some(prev_slot);
        self.active.insert(title_tlas_va, (pc_tlas_gpuva, new_slot));
        if prev.is_none_or(|(va, _)| va != pc_tlas_gpuva) {
            bump_tlas_view_epoch();
        }
        (new_slot, displaced)
    }

    /// Assigns a fresh double-buffered bank slot (`1..64`) for `title_tlas_va -> pc_tlas_gpuva`
    /// (or slot `0` when `pc_tlas_gpuva == 0`), retiring any previously held slot until its
    /// GPU fence lands.
    pub fn assign(&mut self, title_tlas_va: u64, pc_tlas_gpuva: u64) -> u32 {
        let (slot, displaced) = self.assign_deferred(title_tlas_va, pc_tlas_gpuva);
        if let Some(old) = displaced {
            self.uncommitted_retire.push(old);
        }
        slot
    }

    /// Retires displaced bank slots directly behind a specific `HostList` submission's `fence_value`.
    pub fn retire_slots_committed(&mut self, slots: &[u32], fence_value: u64) {
        for &slot in slots {
            if slot != 0 {
                self.in_flight_retire.push_back((fence_value, slot));
            }
        }
    }

    /// Returns cancelled/unsubmitted bank slots immediately to `free`.
    pub fn cancel_slots(&mut self, slots: &[u32]) {
        for &slot in slots {
            if slot != 0 {
                self.free.push_back(slot);
            }
        }
    }

    /// Tags all slots retired since the last submission with `fence_value`.
    pub fn commit_flight(&mut self, fence_value: u64) {
        for slot in self.uncommitted_retire.drain(..) {
            self.in_flight_retire.push_back((fence_value, slot));
        }
    }

    /// Reclaims all retired slots whose submission fence has completed (`fence <= completed_fence`).
    pub fn reclaim(&mut self, completed_fence: u64) -> usize {
        let mut reclaimed = 0usize;
        while let Some(&(fence, slot)) = self.in_flight_retire.front() {
            if fence <= completed_fence {
                self.in_flight_retire.pop_front();
                self.free.push_back(slot);
                reclaimed += 1;
            } else {
                break;
            }
        }
        reclaimed
    }

    /// Looks up the active bank slot (`0..64`, `0` = null RTAS) for `title_tlas_va`.
    pub fn lookup_slot(&self, title_tlas_va: u64) -> u32 {
        self.active.get(&title_tlas_va).map_or(0, |&(_, slot)| slot)
    }

    /// Looks up the active native PC TLAS GPUVA (`0` = unmapped) for `title_tlas_va`.
    pub fn lookup_gpuva(&self, title_tlas_va: u64) -> u64 {
        self.active.get(&title_tlas_va).map_or(0, |&(va, _)| va)
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    pub fn retired_in_flight_count(&self) -> usize {
        self.in_flight_retire.len() + self.uncommitted_retire.len()
    }
}

/// Global lazy [`RtasRegistry`]. Allocates zero VRAM and zero RAM when `VICTORY_RT_MODE=off|sw`.
pub fn registry() -> &'static Mutex<RtasRegistry> {
    static REG: OnceLock<Mutex<RtasRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(RtasRegistry::default()))
}

/// Global lazy 64-slot [`RtasBank`] (protected by `RwLock` for fast concurrent `draw.rs` reads).
fn rtas_bank() -> &'static RwLock<RtasBank> {
    static BANK: OnceLock<RwLock<RtasBank>> = OnceLock::new();
    BANK.get_or_init(|| RwLock::new(RtasBank::new()))
}

/// Cached GPUVA of `SLOT_RT_GEOM_TABLE` (`t252`); `0` when `RtMode::Off` or unallocated.
static GEOM_TABLE_GPUVA: AtomicU64 = AtomicU64::new(0);

/// Cached GPUVA of the permanent empty 0-instance PC TLAS (`0` when `RtMode::Off` or uninitialized).
static NULL_TLAS_GPUVA: AtomicU64 = AtomicU64::new(0);

/// Returns the GPUVA of the permanent 0-instance empty PC TLAS, or `0` in `RtMode::Off` /
/// before `DxrRuntime` initializes. Used by `descriptor/host.rs` in place of `Location = 0`
/// so dynamic `heap_index` shaders (`CS_TraceShadowRays_*`) never trigger RX 6800 TDR.
#[inline]
pub fn null_tlas_gpuva() -> u64 {
    if !rt_mode().uses_dxr() {
        return 0;
    }
    NULL_TLAS_GPUVA.load(Ordering::Acquire)
}

/// Monotonic generation bumped whenever any `title_tlas_va -> pc_tlas_gpuva`
/// mapping (or the permanent null TLAS GPUVA) changes, so `ListViews` and
/// `FreshTable` never serve a stale RTAS SRV pointing at a retired/overwritten
/// sub-heap slice.
static TLAS_VIEW_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Current TLAS SRV descriptor invalidation epoch.
#[inline]
pub(crate) fn tlas_view_epoch() -> u64 {
    TLAS_VIEW_EPOCH.load(Ordering::Acquire)
}

/// Bumps [`TLAS_VIEW_EPOCH`] after any TLAS GPUVA change.
#[inline]
pub(crate) fn bump_tlas_view_epoch() {
    TLAS_VIEW_EPOCH.fetch_add(1, Ordering::Release);
}

/// Returns the native PC DXR TLAS GPUVA for `title_va`, or `0` if unmapped / `RtMode::Off`.
#[inline]
pub fn lookup_pc_tlas_gpuva(title_va: u64) -> u64 {
    if title_va == 0 || !rt_mode().uses_dxr() {
        return 0;
    }
    rtas_bank()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .lookup_gpuva(title_va)
}

/// Returns the relative 64-slot RTAS bank index (`0..64`, where `0` = null RTAS `Location=0`)
/// for `title_va` (`draw.rs::host_word` adds `heap.rtas_bank_base()`).
/// Always returns `0` in O(1) when `RtMode::Off`.
#[inline]
pub fn lookup_tlas_slot(title_va: u64) -> u32 {
    if title_va == 0 || !rt_mode().uses_dxr() {
        return 0;
    }
    rtas_bank()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .lookup_slot(title_va)
}

/// Returns the native PC GPUVA of `SLOT_RT_GEOM_TABLE` (`t252`), or `0` if unallocated / `RtMode::Off`.
#[inline]
pub fn geom_table_gpuva() -> u64 {
    if !rt_mode().uses_dxr() {
        return 0;
    }
    GEOM_TABLE_GPUVA.load(Ordering::Acquire)
}

/// Lightweight telemetry counters for `dxr_bvh` hooks & execution (used in `shadow|hw` modes).
/// Indices:
/// 0=prebuild, 1=build_hook, 2=rehydrate_hook, 3=copy_hook,
/// 4=blas_built, 5=blas_unpacked, 6=blas_empty, 7=blas_deferred,
/// 8=blas_compacted, 9=tlas_built, 10=copies_exec, 11=geom_records_written,
/// 12=tlas_skipped, 13=async_q3_submits, 14=tlas_staggered, 15=vq_calls.
static HOOK_COUNTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// TLAS skip-reject reason counters for telemetry (`rtas::line`):
/// 0=no_sig, 1=gpu_written, 2=unreadable_vq, 3=retire_epoch, 4=blas_gen, 5=count_diff, 6=hash_diff.
static TLAS_SKIP_REJECTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Periodic telemetry line called from `host.rs`. Strictly silent (0 overhead) when `RtMode::Off`.
pub fn line(frames: f64) {
    let mode = rt_mode();
    if !mode.is_active() {
        return;
    }
    let f = frames.max(1.0);
    let prebuild = HOOK_COUNTS[0].swap(0, Ordering::Relaxed) as f64 / f;
    let blas = HOOK_COUNTS[4].swap(0, Ordering::Relaxed) as f64 / f;
    let unpacked = HOOK_COUNTS[5].swap(0, Ordering::Relaxed) as f64 / f;
    let empty = HOOK_COUNTS[6].swap(0, Ordering::Relaxed) as f64 / f;
    let deferred = HOOK_COUNTS[7].swap(0, Ordering::Relaxed) as f64 / f;
    let compacted = HOOK_COUNTS[8].swap(0, Ordering::Relaxed) as f64 / f;
    let tlas = HOOK_COUNTS[9].swap(0, Ordering::Relaxed) as f64 / f;
    let copies = HOOK_COUNTS[10].swap(0, Ordering::Relaxed) as f64 / f;
    let geoms = HOOK_COUNTS[11].swap(0, Ordering::Relaxed) as f64 / f;
    let tlas_skipped = HOOK_COUNTS[12].swap(0, Ordering::Relaxed) as f64 / f;
    let async_q3_submits = HOOK_COUNTS[13].swap(0, Ordering::Relaxed) as f64 / f;
    let tlas_staggered = HOOK_COUNTS[14].swap(0, Ordering::Relaxed) as f64 / f;
    let vq_calls = HOOK_COUNTS[15].swap(0, Ordering::Relaxed) as f64 / f;
    let rej_nosig = TLAS_SKIP_REJECTS[0].swap(0, Ordering::Relaxed);
    let rej_gpu = TLAS_SKIP_REJECTS[1].swap(0, Ordering::Relaxed);
    let rej_vq = TLAS_SKIP_REJECTS[2].swap(0, Ordering::Relaxed);
    let rej_ret = TLAS_SKIP_REJECTS[3].swap(0, Ordering::Relaxed);
    let rej_gen = TLAS_SKIP_REJECTS[4].swap(0, Ordering::Relaxed);
    let rej_cnt = TLAS_SKIP_REJECTS[5].swap(0, Ordering::Relaxed);
    let rej_hash = TLAS_SKIP_REJECTS[6].swap(0, Ordering::Relaxed);

    let (blas_live, tlas_live, subheap_commit_mb, subheap_live_mb) = {
        let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        let (b, t) = reg.counts();
        #[cfg(windows)]
        let (c_mb, l_mb) = (
            reg.subheap_committed_bytes() as f64 / (1024.0 * 1024.0),
            reg.subheap_live_bytes() as f64 / (1024.0 * 1024.0),
        );
        #[cfg(not(windows))]
        let (c_mb, l_mb) = (0.0, 0.0);
        (b, t, c_mb, l_mb)
    };
    let (bank_active, bank_free) = {
        let bank = rtas_bank().read().unwrap_or_else(|e| e.into_inner());
        (bank.active_count(), bank.free_count())
    };
    #[cfg(windows)]
    let retired_pending = DXR_RUNTIME
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(DxrRuntime::in_flight_free_slices_len))
        .unwrap_or(0);
    #[cfg(not(windows))]
    let retired_pending = 0usize;
    #[cfg(windows)]
    let srv_pins = shadow_srv_pin_count();
    #[cfg(not(windows))]
    let srv_pins = 0usize;
    let rej_suffix = if rej_nosig + rej_gpu + rej_vq + rej_ret + rej_gen + rej_cnt + rej_hash > 0 {
        format!(
            " rej(nosig={rej_nosig},gpu={rej_gpu},vq={rej_vq},ret={rej_ret},gen={rej_gen},cnt={rej_cnt},hash={rej_hash})"
        )
    } else {
        String::new()
    };
    tracing::info!(
        "DXR 1.1 ({:?}, preset={:?}, tier={}, cap={}/f, compact_cap={}/f, async_q3={}, tlas_stride={}, backlog_cap={}): per frame prebuild={:.1}, BLAS={:.1} (unpack={:.1}, empty={:.1}, defer={:.1}, compact={:.1}), TLAS={:.1} (tlas_skipped={:.1}/f, tlas_staggered={:.1}/f{}), vq_calls={:.2}/f, async_q3_submits={:.1}/f, copy={:.1}, geoms={:.1}; live BLAS={} TLAS={}, bank={}/63 (free={}), retired={}, srv_pins={}, subheap={:.1}/{:.1} MiB (0 B Host RAM)",
        mode,
        rt_preset(),
        rt_tier(),
        max_blas_per_frame(),
        max_compacts_per_frame(),
        rt_async_q_enabled(),
        rt_tlas_stride(),
        rt_tlas_stagger_backlog(),
        prebuild,
        blas,
        unpacked,
        empty,
        deferred,
        compacted,
        tlas,
        tlas_skipped,
        tlas_staggered,
        rej_suffix,
        vq_calls,
        async_q3_submits,
        copies,
        geoms,
        blas_live,
        tlas_live,
        bank_active,
        bank_free,
        retired_pending,
        srv_pins,
        subheap_live_mb,
        subheap_commit_mb,
    );
}

/// Canonicalizes `raw_inputs` (`D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`, 24B,
/// ignoring any Xbox `pStreamDesc`) and invokes `ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo`.
///
/// Returns `true` if `out_info` was populated by the host DXR 1.1 device.
///
/// # Safety
/// `raw_inputs` must point to a readable 24-byte `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`
/// (with valid `pGeometryDescs` / `ppGeometryDescs` when `Type == 1` and `NumDescs > 0`),
/// and `out_info` must be a valid writable pointer to [`PrebuildInfo`].
#[cfg(windows)]
pub unsafe fn get_prebuild_info(raw_inputs: *const u8, out_info: *mut PrebuildInfo) -> bool {
    if raw_inputs.is_null() || out_info.is_null() || !rt_mode().uses_dxr() {
        return false;
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    let Ok(device5) = host.device.cast::<ID3D12Device5>() else {
        return false;
    };
    if !dxr_1_1_supported(&host.device) {
        return false;
    }

    // SAFETY: caller guarantees `raw_inputs` is a readable 24-byte inputs struct.
    let (kind, flags, num_descs, layout, ptr_val) = unsafe {
        (
            raw_inputs.cast::<u32>().read_unaligned(),
            raw_inputs.add(4).cast::<u32>().read_unaligned(),
            raw_inputs.add(8).cast::<u32>().read_unaligned(),
            raw_inputs.add(12).cast::<u32>().read_unaligned(),
            raw_inputs.add(16).cast::<u64>().read_unaligned(),
        )
    };

    // Mask out Xbox-private flags (keep standard PC DXR bits 0..=5).
    let pc_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS((flags & 0x3F) as i32);
    let mut geom_buf: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> = Vec::new();

    let pc_inputs = if kind == 0 {
        // TLAS
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_flags,
            NumDescs: num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: ptr_val,
            },
        }
    } else if kind == 1 {
        // BLAS: clone & canonicalize every geometry descriptor.
        let count = (num_descs as usize).min(4096);
        if count > 0 && ptr_val != 0 && layout <= 1 {
            geom_buf.reserve(count);
            for i in 0..count {
                // SAFETY: caller guarantees valid array / pointer-array of `num_descs` elements.
                let g_ptr = unsafe {
                    if layout == 0 {
                        (ptr_val as *const RawGeometryDesc).add(i)
                    } else {
                        *((ptr_val as *const *const RawGeometryDesc).add(i))
                    }
                };
                if g_ptr.is_null() {
                    continue;
                }
                // SAFETY: valid geometry desc pointer.
                let raw = unsafe { g_ptr.read_unaligned() };
                let canon = canonicalize_geometry_desc(&raw);
                geom_buf.push(to_d3d12_geometry_desc(&canon.desc));
            }
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_flags,
            NumDescs: geom_buf.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: if geom_buf.is_empty() {
                    std::ptr::null()
                } else {
                    geom_buf.as_ptr()
                },
            },
        }
    } else {
        return false;
    };

    let mut d3d_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: `pc_inputs` and `geom_buf` live through the call; `d3d_info` is writable.
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&pc_inputs, &mut d3d_info) };
    // SAFETY: caller guarantees `out_info` is writable.
    unsafe {
        out_info.write_unaligned(PrebuildInfo {
            result_data_max_size_in_bytes: d3d_info.ResultDataMaxSizeInBytes,
            scratch_data_size_in_bytes: d3d_info.ScratchDataSizeInBytes,
            update_scratch_data_size_in_bytes: d3d_info.UpdateScratchDataSizeInBytes,
        });
    }
    let n = HOOK_COUNTS[0].fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(500) {
        tracing::info!(
            calls = n,
            kind,
            num_descs,
            result_bytes = d3d_info.ResultDataMaxSizeInBytes,
            scratch_bytes = d3d_info.ScratchDataSizeInBytes,
            "dxr_bvh: GetPrebuildInfo canonicalized via ID3D12Device5"
        );
    }
    true
}

/// Helper: reads a single Xbox build descriptor (`48B` or `80B` Batched2X prefix) and clones
/// any BLAS `RawGeometryDesc` array synchronously at record time so `Front::words` holds plain data.
///
/// # Safety
/// `d` must point to at least 48 readable bytes of a valid `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`.
unsafe fn parse_build_desc(d: *const u8) -> (EncodedRtasBuildHeader, Vec<RawGeometryDesc>) {
    // SAFETY: caller guarantees `d` has >= 48 readable bytes matching DXR build desc layout.
    let (dest_va, kind, flags, num_descs, layout, ptr_val, src_va, scratch_va) = unsafe {
        (
            d.cast::<u64>().read_unaligned(),
            d.add(8).cast::<u32>().read_unaligned(),
            d.add(12).cast::<u32>().read_unaligned(),
            d.add(16).cast::<u32>().read_unaligned(),
            d.add(20).cast::<u32>().read_unaligned(),
            d.add(24).cast::<u64>().read_unaligned(),
            d.add(32).cast::<u64>().read_unaligned(),
            d.add(40).cast::<u64>().read_unaligned(),
        )
    };
    let mut geoms = Vec::new();
    if kind == 1 && num_descs > 0 && ptr_val != 0 && layout <= 1 {
        let count = (num_descs as usize).min(4096);
        geoms.reserve(count);
        for g in 0..count {
            // SAFETY: title passed `num_descs` geometry descriptors in ARRAY or ARRAY_OF_POINTERS layout.
            let g_ptr = unsafe {
                if layout == 0 {
                    (ptr_val as *const RawGeometryDesc).add(g)
                } else {
                    *((ptr_val as *const *const RawGeometryDesc).add(g))
                }
            };
            if g_ptr.is_null() {
                continue;
            }
            // SAFETY: non-null geometry descriptor.
            geoms.push(unsafe { g_ptr.read_unaligned() });
        }
    }
    let hdr = EncodedRtasBuildHeader {
        dest_va,
        src_va,
        scratch_va,
        instance_descs_va: if kind == 0 { ptr_val } else { 0 },
        kind,
        flags,
        num_descs,
        geom_count: geoms.len() as u32,
    };
    (hdr, geoms)
}

/// HLE hook for `BuildRaytracingAccelerationStructureBatched2X`: clones descriptors synchronously
/// and enqueues `BUILD_RTAS` into `Front::words` (`list/thin.rs`) so THIN replays them in exact
/// submission order (or executes directly on `HostList` when `VICTORY_THIN=0`).
///
/// # Safety
/// When `count > 0`, `descs` must point to `count` 80-byte `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` items.
pub unsafe fn record_build_batched(list: usize, count: u32, descs: *const u8) {
    if !rt_mode().uses_dxr() {
        return;
    }
    let n = HOOK_COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
    if !descs.is_null() && count > 0 && count < (1 << 16) {
        for i in 0..count as usize {
            // SAFETY: 80-byte Batched2X stride verified in XboxBvhBuilder.dll RVA 0x216a0.
            let (hdr, geoms) = unsafe { parse_build_desc(descs.add(i * 80)) };
            if hdr.dest_va == 0 {
                continue;
            }
            if hdr.num_descs == 0 && hdr.kind == 1 {
                // Legal empty BLAS (`NumDescs == 0`) -> record explicit null PC GPUVA (`0`) immediately.
                let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.insert(hdr.dest_va, 0, 0, true, 0, false);
                HOOK_COUNTS[6].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            #[cfg(windows)]
            if list != 0 {
                crate::list::thin::enqueue_build_rtas(
                    list as crate::object::This,
                    &hdr,
                    &geoms,
                    false,
                );
            }
            #[cfg(not(windows))]
            let _ = (list, hdr, geoms);
        }
    }
    if n == 1 || n.is_multiple_of(500) {
        tracing::debug!(calls = n, count, "dxr_bvh: BuildBatched2X enqueued");
    }
}

/// HLE hook for `RehydrateRaytracingAccelerationStructureBatched2X`: clones descriptors synchronously
/// and enqueues `REHYDRATE_RTAS` into `Front::words` (`list/thin.rs`).
///
/// # Safety
/// When `count > 0`, `descs` must point to `count` 48-byte `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` items.
pub unsafe fn record_rehydrate_batched(
    list: usize,
    count: u32,
    descs: *const u8,
    _cpu_headers: *const u64,
) {
    if !rt_mode().uses_dxr() {
        return;
    }
    let n = HOOK_COUNTS[2].fetch_add(1, Ordering::Relaxed) + 1;
    if !descs.is_null() && count > 0 && count < (1 << 16) {
        for i in 0..count as usize {
            // SAFETY: 48-byte standard build desc stride verified in XboxBvhBuilder.dll RVA 0x14700.
            let (hdr, geoms) = unsafe { parse_build_desc(descs.add(i * 48)) };
            if hdr.dest_va == 0 {
                continue;
            }
            if hdr.num_descs == 0 {
                let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.insert(hdr.dest_va, 0, 0, true, 0, false);
                HOOK_COUNTS[6].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            #[cfg(windows)]
            if list != 0 {
                crate::list::thin::enqueue_build_rtas(
                    list as crate::object::This,
                    &hdr,
                    &geoms,
                    true,
                );
            }
            #[cfg(not(windows))]
            let _ = (list, hdr, geoms);
        }
    }
    if n == 1 || n.is_multiple_of(500) {
        tracing::debug!(calls = n, count, "dxr_bvh: RehydrateBatched2X enqueued");
    }
}

/// HLE hook for `CopyRaytracingAccelerationStructure` (`Mode == 0` CLONE, `Mode == 1` COMPACT):
/// enqueues `COPY_RTAS` into `Front::words` (`list/thin.rs`).
pub fn record_copy_as(list: usize, dest: u64, src: u64, mode: u32) {
    if !rt_mode().uses_dxr() {
        return;
    }
    let n = HOOK_COUNTS[3].fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(windows)]
    if list != 0 && dest != 0 {
        crate::list::thin::enqueue_copy_rtas(list as crate::object::This, dest, src, mode);
    }
    #[cfg(not(windows))]
    let _ = (list, dest, src, mode);
    if n == 1 || n.is_multiple_of(500) {
        tracing::debug!(
            calls = n,
            dest = format_args!("{dest:#x}"),
            src = format_args!("{src:#x}"),
            mode,
            "dxr_bvh: CopyAS enqueued"
        );
    }
}

// ============================================================================
// Live RX 6800 DXR 1.1 GPU Execution Runtime (lazy; 0 allocations in RtMode::Off)
// ============================================================================

#[cfg(windows)]
const COMPACT_RING_SLOTS: usize = 2048;
#[cfg(windows)]
const GEOM_UPLOAD_RING_BYTES: u64 = 1 << 20;
#[cfg(windows)]
const TLAS_HASH_UPLOAD_RING_BYTES: u64 = 8 << 20;
#[cfg(windows)]
const MAX_DEFERRED_BLAS: usize = 512;

#[cfg(windows)]
pub(crate) struct PendingCompact {
    title_va: u64,
    uncompacted_slice: AsSlice,
    rb_slot: usize,
    fence_value: u64,
}

/// Two-stage BLAS compaction copy in flight on a specific command list:
/// `compact_slice` is NEVER published to [`RtasRegistry`] until `CopyRaytracingAccelerationStructure`
/// has strictly completed on the GPU (`fence_value <= completed_fence`), and `uncompacted_slice`
/// stays pinned until that fence lands AND then enters `+4` frame / `>= 2` TLAS rebuild retirement!
#[cfg(windows)]
pub(crate) struct PendingCompactCopy {
    title_va: u64,
    uncompacted_slice: AsSlice,
    compact_slice: AsSlice,
    fence_value: u64,
}

/// One pooled `D3D12_COMMAND_LIST_TYPE_COMPUTE` command allocator + list owned by `Q[3]`
/// (`AsyncRtasQueue`) while recording on a `ListRtasFlight` or in flight on `Q[3]`.
#[cfg(windows)]
pub(crate) struct Q3CommandSlot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    closed: bool,
}

// SAFETY: D3D12 command allocators & lists are free-threaded; mutated exclusively by owner/Mutex.
#[cfg(windows)]
unsafe impl Send for Q3CommandSlot {}

/// Dedicated Async Compute Queue `Q[3]` (`D3D12_COMMAND_LIST_TYPE_COMPUTE`) for DXR 1.1 HWRT
/// BLAS unpack (`RTAS_UNPACK_HLSL`), BLAS builds (`BuildRaytracingAccelerationStructure`),
/// postbuild `COMPACTED_SIZE` emission, and BLAS compactions (`CopyRaytracingAccelerationStructure`).
///
/// Strictly instantiated ONLY when `VICTORY_RT_MODE=hw` AND `VICTORY_RT_ASYNC_Q != 0`
/// (zero allocations in RT-OFF or rollback mode!).
#[cfg(windows)]
pub(crate) struct AsyncRtasQueue {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    submitted: u64,
    last_q0_waited: u64,
    next_list_id: u32,
    free_lists: VecDeque<Q3CommandSlot>,
    in_flight_lists: VecDeque<(u64, Q3CommandSlot)>,
    /// Per-flight pinned `Shadow` VB/IB/transform & transient buffers kept alive strictly until `q3_fence` lands.
    in_flight_kept: VecDeque<(u64, Vec<ID3D12Resource>)>,
    /// Dedicated 48 MiB GPU-only `DEFAULT` unpack ring owned exclusively by `Q[3]` (gated on `q3_fence`).
    unpack_ring: ID3D12Resource,
    unpack_ring_gpuva: u64,
    unpack_ring_alloc: FenceGatedRing,
    /// Dedicated 48 MiB GPU-only `DEFAULT` scratch ring owned exclusively by `Q[3]` (gated on `q3_fence`).
    scratch_ring: ID3D12Resource,
    scratch_ring_gpuva: u64,
    scratch_ring_alloc: FenceGatedRing,
    /// `Q[3]` in-flight postbuild `COMPACTED_SIZE` readbacks awaiting `q3_fence` completion.
    in_flight_compacts: VecDeque<PendingCompact>,
    /// `Q[3]` in-flight two-stage compaction copies (published to `RtasRegistry` ONLY once `q3_fence` lands!).
    in_flight_compact_copies: VecDeque<PendingCompactCopy>,
    /// `Q[3]` in-flight BLAS builds awaiting `q3_fence` completion.
    in_flight_blas_ready: VecDeque<(u64, u64, u64)>,
}

// SAFETY: D3D12 queues, fences, allocators, lists, and resources are free-threaded; mutated under `DXR_RUNTIME` Mutex.
#[cfg(windows)]
unsafe impl Send for AsyncRtasQueue {}

#[cfg(windows)]
impl AsyncRtasQueue {
    fn new(device: &ID3D12Device) -> Option<Self> {
        // SAFETY: plain D3D12 compute queue & fence creation on live DXR 1.1 device.
        let (queue, fence): (ID3D12CommandQueue, ID3D12Fence) = unsafe {
            let q: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                })
                .ok()?;
            let f: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            (q, f)
        };
        crate::host::name(&queue, || "victory rtas async q3".to_owned());
        crate::host::name(&fence, || "victory rtas async q3 fence".to_owned());

        let unpack_ring = DxrRuntime::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            Q3_UNPACK_RING_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        let scratch_ring = DxrRuntime::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            Q3_SCRATCH_RING_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        crate::host::name(&unpack_ring, || "rtas_q3_unpack_ring".to_owned());
        crate::host::name(&scratch_ring, || "rtas_q3_scratch_ring".to_owned());
        // SAFETY: live committed D3D12 buffers.
        let (unpack_ring_gpuva, scratch_ring_gpuva) = unsafe {
            (
                unpack_ring.GetGPUVirtualAddress(),
                scratch_ring.GetGPUVirtualAddress(),
            )
        };
        tracing::info!(
            q3_unpack_mb = Q3_UNPACK_RING_BYTES >> 20,
            q3_scratch_mb = Q3_SCRATCH_RING_BYTES >> 20,
            "DXR 1.1 async compute queue Q[3] initialized (D3D12_COMMAND_LIST_TYPE_COMPUTE)"
        );
        Some(Self {
            device: device.clone(),
            queue,
            fence,
            submitted: 0,
            last_q0_waited: 0,
            next_list_id: 1,
            free_lists: VecDeque::new(),
            in_flight_lists: VecDeque::new(),
            in_flight_kept: VecDeque::new(),
            unpack_ring,
            unpack_ring_gpuva,
            unpack_ring_alloc: FenceGatedRing::new(Q3_UNPACK_RING_BYTES),
            scratch_ring,
            scratch_ring_gpuva,
            scratch_ring_alloc: FenceGatedRing::new(Q3_SCRATCH_RING_BYTES),
            in_flight_compacts: VecDeque::new(),
            in_flight_compact_copies: VecDeque::new(),
            in_flight_blas_ready: VecDeque::new(),
        })
    }

    fn reclaim_completed_lists(&mut self, q3_completed: u64) {
        while let Some(&(fence_val, _)) = self.in_flight_lists.front() {
            if fence_val <= q3_completed {
                let (_, mut slot) = self.in_flight_lists.pop_front().unwrap();
                // SAFETY: GPU completed `fence_val`, so allocator & list are idle and safe to reset.
                let ok = unsafe {
                    slot.allocator.Reset().is_ok()
                        && slot.list.Reset(&slot.allocator, None).is_ok()
                };
                if ok {
                    slot.closed = false;
                    self.free_lists.push_back(slot);
                }
            } else {
                break;
            }
        }
    }

    fn acquire_slot(&mut self) -> Option<Q3CommandSlot> {
        // SAFETY: free-threaded D3D12 fence read.
        let completed = unsafe { self.fence.GetCompletedValue() };
        self.reclaim_completed_lists(completed);
        if let Some(slot) = self.free_lists.pop_front() {
            return Some(slot);
        }
        let id = self.next_list_id;
        self.next_list_id = self.next_list_id.wrapping_add(1).max(1);
        // SAFETY: live device creating a compute command allocator & open command list.
        let (allocator, list): (ID3D12CommandAllocator, ID3D12GraphicsCommandList) = unsafe {
            let a = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
                .ok()?;
            let l: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a, None)
                .ok()?;
            (a, l)
        };
        crate::host::name(&allocator, || format!("victory rtas async q3 alloc {id}"));
        crate::host::name(&list, || format!("victory rtas async q3 list {id}"));
        Some(Q3CommandSlot {
            allocator,
            list,
            closed: false,
        })
    }

    fn recycle_cancelled_slot(&mut self, mut slot: Q3CommandSlot) {
        // SAFETY: slot was never submitted to any GPU queue, so closing + resetting immediately is safe.
        unsafe {
            if !slot.closed {
                let _ = slot.list.Close();
                slot.closed = true;
            }
            if slot.allocator.Reset().is_ok() && slot.list.Reset(&slot.allocator, None).is_ok() {
                slot.closed = false;
                self.free_lists.push_back(slot);
            }
        }
    }
}

/// Per-`HostList` RTAS flight ownership so parallel/speculative `thin` command lists NEVER have
/// their ring slices, transient buffers, postbuild readbacks, compaction copies, or retired AS
/// slices prematurely stamped or reclaimed by an unrelated earlier submission!
#[cfg(windows)]
#[derive(Default)]
pub(crate) struct ListRtasFlight {
    unpack_ids: Vec<u64>,
    scratch_ids: Vec<u64>,
    geom_upload_ids: Vec<u64>,
    tlas_hash_ids: Vec<u64>,
    pending_compacts: Vec<PendingCompact>,
    pending_compact_copies: Vec<PendingCompactCopy>,
    pending_blas_ready: Vec<(u64, u64)>,
    retired_slices: Vec<(AsSlice, bool, usize, Option<(u32, u32)>)>,
    tlas_builds: u64,
    tlas_bank_retires: Vec<u32>,
    tlas_view_refreshes: Vec<(u64, u64)>,
    /// Temporary fallback `ID3D12Resource`s pinned directly on the owning `HostList`.
    temp_bufs: Vec<ID3D12Resource>,
    /// Async compute `Q[3]` command list(s) recorded on behalf of this `HostList`.
    q3_cmds: Vec<Q3CommandSlot>,
    /// `true` iff `q3_cmds` recorded at least one BLAS build (not just background compactions).
    q3_has_blas_build: bool,
    q3_unpack_ids: Vec<u64>,
    q3_scratch_ids: Vec<u64>,
    q3_pending_compacts: Vec<PendingCompact>,
    q3_pending_compact_copies: Vec<PendingCompactCopy>,
    q3_pending_blas_ready: Vec<(u64, u64)>,
    /// Transient fallback + title `Shadow` VB/IB/transform resources pinned until `q3_fence` lands.
    q3_kept_resources: Vec<ID3D12Resource>,
    /// `true` if this `HostList` recorded a TLAS build or `COPY_RTAS` on `Q[0]` requiring `Q[3]` sync.
    needs_q3_wait: bool,
    /// Minimum `Q[3]` fence value required before this `HostList` executes on `Q[0]`.
    wait_q3_fence: u64,
}

#[cfg(windows)]
impl ListRtasFlight {
    pub(crate) fn is_empty(&self) -> bool {
        self.unpack_ids.is_empty()
            && self.scratch_ids.is_empty()
            && self.geom_upload_ids.is_empty()
            && self.tlas_hash_ids.is_empty()
            && self.pending_compacts.is_empty()
            && self.pending_compact_copies.is_empty()
            && self.pending_blas_ready.is_empty()
            && self.retired_slices.is_empty()
            && self.tlas_builds == 0
            && self.tlas_bank_retires.is_empty()
            && self.tlas_view_refreshes.is_empty()
            && self.temp_bufs.is_empty()
            && self.q3_cmds.is_empty()
            && self.q3_unpack_ids.is_empty()
            && self.q3_scratch_ids.is_empty()
            && self.q3_pending_compacts.is_empty()
            && self.q3_pending_compact_copies.is_empty()
            && self.q3_pending_blas_ready.is_empty()
            && self.q3_kept_resources.is_empty()
            && !self.needs_q3_wait
            && self.wait_q3_fence == 0
    }

    #[inline]
    pub(crate) fn has_q3_work(&self) -> bool {
        !self.q3_cmds.is_empty()
    }

    /// `true` iff this same `HostList` BOTH recorded BLAS build(s) on `Q[3]` AND built a TLAS
    /// or `COPY_RTAS` on `Q[0]`, requiring `Q[3]` to execute after `prelude` and `Q[0]` to wait
    /// before executing this `HostList`'s body.
    #[inline]
    pub(crate) fn has_same_list_tlas_dep(&self) -> bool {
        self.q3_has_blas_build && (self.tlas_builds > 0 || self.needs_q3_wait)
    }

    #[inline]
    pub(crate) fn needs_q3_wait(&self) -> bool {
        self.needs_q3_wait || self.wait_q3_fence > 0
    }

    #[inline]
    pub(crate) fn wait_q3_fence(&self) -> u64 {
        self.wait_q3_fence
    }
}

#[cfg(windows)]
struct ReadyCompact {
    title_va: u64,
    uncompacted_slice: AsSlice,
    compacted_size: u64,
}

#[cfg(windows)]
struct DeferredBlas {
    hdr: EncodedRtasBuildHeader,
    geoms: Vec<RawGeometryDesc>,
    rehydrate: bool,
}

/// Result of resolving one title geometry buffer (`Shadow` or test buffer) for BLAS build.
#[cfg(windows)]
#[derive(Clone, Copy, Default)]
pub struct ResolvedGeomInput {
    pub raw: RawGeometryDesc,
    pub vb_buf_gpuva: u64,
    pub vb_byte_off: u32,
    pub vb_buf_bytes: u32,
    pub vb_host_slot: u32,
    pub ib_buf_gpuva: u64,
    pub ib_byte_off: u32,
    pub ib_buf_bytes: u32,
    pub ib_host_slot: u32,
    pub transform_gpuva: u64,
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default)]
struct CachedTlasHashSlice {
    frame: u64,
    blas_gen: u64,
    alloc_id: u64,
    gpuva: u64,
    table_len: usize,
}

/// Lazy GPU-only DXR 1.1 runtime owning the 64 MiB transient unpack ring, 64 MiB scratch ring,
/// compaction postbuild UAV/readback ring, `SLOT_RT_GEOM_TABLE` (`t252`), TLAS hash upload ring,
/// and compiled `RTAS_UNPACK_HLSL` / `TLAS_PATCH_HLSL` compute pipelines.
///
/// Strictly instantiated ONLY when `RtMode::Shadow | RtMode::Hw` (or directly in GPU unit tests).
#[cfg(windows)]
pub struct DxrRuntime {
    device: ID3D12Device,
    device5: ID3D12Device5,
    unpack_vb_rs: ID3D12RootSignature,
    unpack_vb_pso: ID3D12PipelineState,
    unpack_ib_rs: ID3D12RootSignature,
    unpack_ib_pso: ID3D12PipelineState,
    tlas_patch_rs: ID3D12RootSignature,
    tlas_patch_pso: ID3D12PipelineState,
    /// 64 MiB GPU-only `DEFAULT` transient unpack & patched-instance ring (fence-gated!).
    unpack_ring: ID3D12Resource,
    unpack_ring_gpuva: u64,
    unpack_ring_alloc: FenceGatedRing,
    /// 64 MiB GPU-only `DEFAULT` DXR build scratch ring (fence-gated!).
    scratch_ring: ID3D12Resource,
    scratch_ring_gpuva: u64,
    scratch_ring_alloc: FenceGatedRing,
    /// Permanent 0-instance empty PC TLAS buffer (`0 B` Host RAM) preventing RX 6800 TDR on empty RTAS SRVs.
    _null_tlas_buf: Option<ID3D12Resource>,
    null_tlas_gpuva: u64,
    /// `COMPACT_RING_SLOTS` x 8B postbuild UAV + persistently mapped READBACK ring.
    postbuild_uav: ID3D12Resource,
    postbuild_uav_gpuva: u64,
    postbuild_rb: ID3D12Resource,
    postbuild_rb_ptr: *const u64,
    free_postbuild_slots: VecDeque<usize>,
    /// Resident Geometry Table (`SLOT_RT_GEOM_TABLE`, `t252`):
    /// `0x0000..0x10000` = `blas_geom_base[inst]` (`u32[16384]`),
    /// `0x10000..` = `RtGeomRecord[RT_GEOM_MAX_RECORDS]` (`2 MiB`).
    geom_table: ID3D12Resource,
    geom_table_gpuva: u64,
    /// Staging `UPLOAD` ring for uploading `RtGeomRecord` batches into `geom_table` (fence-gated!).
    geom_upload: ID3D12Resource,
    geom_upload_ptr: *mut u8,
    geom_upload_alloc: FenceGatedRing,
    /// Staging `UPLOAD` ring for uploading open-addressed `TlasHashEntry[]` for `TLAS_PATCH_HLSL` (fence-gated!).
    _tlas_hash_upload: ID3D12Resource,
    tlas_hash_upload_gpuva: u64,
    tlas_hash_upload_ptr: *mut u8,
    tlas_hash_alloc: FenceGatedRing,
    /// Pending compaction readbacks awaiting flight fence assignment (standalone/test path).
    uncommitted_compacts: Vec<PendingCompact>,
    /// In-flight compaction readbacks awaiting GPU fence completion.
    in_flight_compacts: VecDeque<PendingCompact>,
    /// Completed compaction readbacks ready for `CopyRaytracingAccelerationStructure(COMPACT)`.
    ready_compacts: VecDeque<ReadyCompact>,
    /// Two-stage compaction copies awaiting flight fence assignment (standalone/test path).
    uncommitted_compact_copies: Vec<PendingCompactCopy>,
    /// In-flight compaction copies awaiting GPU completion BEFORE publishing `compact_slice` to `RtasRegistry`.
    in_flight_compact_copies: VecDeque<PendingCompactCopy>,
    /// `title_va`s with an active uncommitted/in-flight compaction copy (prevents duplicate compaction).
    in_flight_compact_vas: HashSet<u64>,
    /// Reference-counted `uncompacted_slice.pc_gpuva` pins preventing `retirer` from freeing any
    /// BLAS slice while it is still the source of an uncommitted/in-flight `CopyAS(COMPACT)`.
    pinned_source_vas: HashMap<u64, u32>,
    /// BLAS builds awaiting GPU completion before visibility to other lists' TLAS builds.
    uncommitted_blas_ready: Vec<(u64, u64)>,
    in_flight_blas_ready: VecDeque<(u64, u64, u64)>,
    /// Zone 0+1 RTAS SRV refreshes deferred until the TLAS build fence lands on the GPU.
    in_flight_tlas_refreshes: VecDeque<(u64, u64, u64)>,
    /// Standalone/test-path TLAS readiness markers awaiting `commit_flight_at`.
    uncommitted_tlas_ready: Vec<(u64, u64)>,
    /// Deferred BLAS/TLAS slice & `t252` geom-slot retirer (`+4` frames + `>= 2` TLAS rebuilds for BLAS).
    retirer: DeferredSliceRetirer,
    /// Temporary oversized/overflow buffers kept alive until flight fence completes.
    uncommitted_temp_bufs: Vec<ID3D12Resource>,
    in_flight_temp_bufs: VecDeque<(u64, ID3D12Resource)>,
    /// Burst & compaction governor state (`VICTORY_RT_MAX_BLAS_PER_FRAME`, `VICTORY_RT_MAX_COMPACT_PER_FRAME`).
    governor_frame: u64,
    governor_blas_this_frame: u32,
    governor_compacts_this_frame: u32,
    deferred_blas: VecDeque<DeferredBlas>,
    /// Dedicated async compute queue `Q[3]` (`Some` ONLY when `VICTORY_RT_MODE=hw` & `VICTORY_RT_ASYNC_Q != 0`).
    async_q: Option<AsyncRtasQueue>,
    /// Last live TLAS build signature per `title_tlas_va` for skipping redundant unchanged TLAS rebuilds.
    tlas_signatures: HashMap<u64, TlasBuildSignature>,
    /// Primary vs secondary TLAS staggered throttling tracker (`VICTORY_RT_TLAS_STRIDE`).
    tlas_stagger: TlasStaggerTracker,
    /// Active secondary-TLAS stride (`1` = disabled/every frame; `2` = default in `Rt30`).
    tlas_stride: u64,
    /// Cached `tlas_hash_upload` GPU ring slice shared across all TLAS builds in the same `(frame, blas_gen)`.
    cached_tlas_hash: CachedTlasHashSlice,
    /// Reusable BLAS geometry scratch buffers avoiding repeated heap allocations on the 16x BLAS/f hot path.
    scratch_prebuild_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    scratch_d3d_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    scratch_geom_records: Vec<RtGeomRecord>,
    /// Highest `Q[0]` fence value committed so far (used when `Q[3]` compaction publication retires an old BLAS slice).
    last_q0_committed_fence: u64,
}

// SAFETY: All D3D12 resources are free-threaded; mapped pointers and rings are mutated exclusively
// under the `DXR_RUNTIME` Mutex.
#[cfg(windows)]
unsafe impl Send for DxrRuntime {}

#[cfg(windows)]
impl DxrRuntime {
    fn make_buffer(
        device: &ID3D12Device,
        heap_type: D3D12_HEAP_TYPE,
        bytes: u64,
        flags: D3D12_RESOURCE_FLAGS,
        initial_state: D3D12_RESOURCE_STATES,
    ) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed buffer creation.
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

    fn make_compute_pso(
        device: &ID3D12Device,
        bytecode: &[u8],
    ) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
        // SAFETY: valid FXC cs_5_1 shader blob containing embedded root signature.
        unsafe {
            let rs: ID3D12RootSignature = device.CreateRootSignature(0, bytecode)?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytecode.as_ptr().cast(),
                    BytecodeLength: bytecode.len(),
                },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = device.CreateComputePipelineState(&desc)?;
            let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
            Ok((rs, pso))
        }
    }

    /// Builds ONE permanent empty 0-instance PC TLAS synchronously on a one-shot direct queue
    /// so any unmapped/0-instance RTAS SRV can point to a valid empty AS (avoiding RX 6800 TDR
    /// on ungated `TraceRayInline` against `Location = 0`).
    fn build_empty_tlas(device: &ID3D12Device, device5: &ID3D12Device5) -> Option<(ID3D12Resource, u64)> {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: live device5 and valid 0-instance TLAS prebuild query.
        unsafe {
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        }
        let result_bytes = info.ResultDataMaxSizeInBytes.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        let scratch_bytes = info.ScratchDataSizeInBytes.max(AS_ALIGN).next_multiple_of(AS_ALIGN);

        let tlas_buf = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            result_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .ok()?;
        let scratch_buf = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            scratch_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        // SAFETY: live committed D3D12 buffers.
        let (tlas_gpuva, scratch_gpuva) = unsafe {
            (
                tlas_buf.GetGPUVirtualAddress(),
                scratch_buf.GetGPUVirtualAddress(),
            )
        };
        // SAFETY: one-shot direct queue/list/fence to materialize the permanent empty TLAS.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .ok()?;
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .ok()?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .ok()?;
            let list4: ID3D12GraphicsCommandList4 = list.cast().ok()?;
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: tlas_gpuva,
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch_gpuva,
            };
            list4.BuildRaytracingAccelerationStructure(&desc, None);
            Self::as_global_barrier(
                &list,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_SYNC_ALL_SHADING,
            );
            list.Close().ok()?;
            let cl: ID3D12CommandList = list.cast().ok()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            queue.Signal(&fence, 1).ok()?;
            if fence.GetCompletedValue() < 1 {
                let ev = CreateEventW(None, false, false, None).ok()?;
                let set_ok = fence.SetEventOnCompletion(1, ev).is_ok();
                if set_ok {
                    WaitForSingleObject(ev, INFINITE);
                }
                let _ = CloseHandle(ev);
                if !set_ok {
                    return None;
                }
            }
        }
        Some((tlas_buf, tlas_gpuva))
    }

    /// Initializes the DXR 1.1 execution runtime on a DXR Tier 1.1 capable `device` (inline `Q[0]` mode).
    pub fn new(device: &ID3D12Device) -> Option<Self> {
        Self::new_with_async(device, false)
    }

    /// Initializes the DXR 1.1 execution runtime on a DXR Tier 1.1 capable `device`,
    /// optionally creating the dedicated async compute queue `Q[3]` (`D3D12_COMMAND_LIST_TYPE_COMPUTE`).
    pub fn new_with_async(device: &ID3D12Device, enable_async_q: bool) -> Option<Self> {
        if !dxr_1_1_supported(device) {
            tracing::warn!("DXR 1.1 runtime init skipped: adapter lacks RaytracingTier 1.1");
            return None;
        }
        let device5: ID3D12Device5 = device.cast().ok()?;
        let vb_bc = compile_cs_5_1_strict(RTAS_UNPACK_HLSL, windows::core::s!("unpack_vertices")).ok()?;
        let ib_bc = compile_cs_5_1_strict(RTAS_UNPACK_HLSL, windows::core::s!("unpack_indices")).ok()?;
        let tlas_bc = compile_cs_5_1_strict(TLAS_PATCH_HLSL, windows::core::s!("patch_instances")).ok()?;

        let (unpack_vb_rs, unpack_vb_pso) = Self::make_compute_pso(device, &vb_bc).ok()?;
        let (unpack_ib_rs, unpack_ib_pso) = Self::make_compute_pso(device, &ib_bc).ok()?;
        let (tlas_patch_rs, tlas_patch_pso) = Self::make_compute_pso(device, &tlas_bc).ok()?;

        let async_q = if enable_async_q {
            AsyncRtasQueue::new(device)
        } else {
            None
        };
        let q0_unpack_bytes = if async_q.is_some() {
            Q0_ASYNC_UNPACK_RING_BYTES
        } else {
            UNPACK_RING_BYTES
        };
        let q0_scratch_bytes = if async_q.is_some() {
            Q0_ASYNC_SCRATCH_RING_BYTES
        } else {
            SCRATCH_RING_BYTES
        };

        let unpack_ring = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            q0_unpack_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        let scratch_ring = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            q0_scratch_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;

        let postbuild_bytes = (COMPACT_RING_SLOTS * 8) as u64;
        let postbuild_uav = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            postbuild_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        let postbuild_rb = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_READBACK,
            postbuild_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()?;
        let mut rb_ptr = std::ptr::null_mut();
        // SAFETY: persistent readback map over live buffer.
        unsafe { postbuild_rb.Map(0, None, Some(&mut rb_ptr)) }.ok()?;

        let geom_table_bytes = u64::from(RT_GEOM_RECORDS_OFFSET)
            + u64::from(RT_GEOM_MAX_RECORDS) * u64::from(RT_GEOM_RECORD_BYTES);
        let geom_table = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            geom_table_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        let geom_upload = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            GEOM_UPLOAD_RING_BYTES,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .ok()?;
        let mut geom_upload_ptr = std::ptr::null_mut();
        // SAFETY: persistent upload map over live buffer.
        unsafe { geom_upload.Map(0, None, Some(&mut geom_upload_ptr)) }.ok()?;

        let tlas_hash_upload = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            TLAS_HASH_UPLOAD_RING_BYTES,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .ok()?;
        let mut tlas_hash_ptr = std::ptr::null_mut();
        // SAFETY: persistent upload map over live buffer.
        unsafe { tlas_hash_upload.Map(0, None, Some(&mut tlas_hash_ptr)) }.ok()?;

        // SAFETY: live D3D12 buffer resources.
        let (unpack_ring_gpuva, scratch_ring_gpuva, postbuild_uav_gpuva, geom_table_gpuva, tlas_hash_upload_gpuva) = unsafe {
            (
                unpack_ring.GetGPUVirtualAddress(),
                scratch_ring.GetGPUVirtualAddress(),
                postbuild_uav.GetGPUVirtualAddress(),
                geom_table.GetGPUVirtualAddress(),
                tlas_hash_upload.GetGPUVirtualAddress(),
            )
        };

        let (null_tlas_buf, null_tlas_gpuva) = match Self::build_empty_tlas(device, &device5) {
            Some((buf, va)) => (Some(buf), va),
            None => (None, 0),
        };

        // Name every DXR 1.1 runtime resource when DRED is active so page-fault reports identify them.
        crate::host::name(&unpack_ring, || "rtas_unpack_ring".to_owned());
        crate::host::name(&scratch_ring, || "rtas_scratch_ring".to_owned());
        crate::host::name(&postbuild_uav, || "rtas_postbuild_uav".to_owned());
        crate::host::name(&postbuild_rb, || "rtas_postbuild_rb".to_owned());
        crate::host::name(&geom_table, || "rtas_geom_table_t252".to_owned());
        crate::host::name(&geom_upload, || "rtas_geom_upload".to_owned());
        crate::host::name(&tlas_hash_upload, || "rtas_tlas_hash_upload".to_owned());
        if let Some(ref null_buf) = null_tlas_buf {
            crate::host::name(null_buf, || "rtas_null_tlas".to_owned());
        }

        tracing::info!(
            unpack_mb = q0_unpack_bytes >> 20,
            scratch_mb = q0_scratch_bytes >> 20,
            async_q3 = async_q.is_some(),
            geom_table_kb = geom_table_bytes >> 10,
            geom_table_gpuva = format_args!("{geom_table_gpuva:#x}"),
            null_tlas_gpuva = format_args!("{null_tlas_gpuva:#x}"),
            "DXR 1.1 HWRT GPU runtime initialized"
        );

        Some(Self {
            device: device.clone(),
            device5,
            unpack_vb_rs,
            unpack_vb_pso,
            unpack_ib_rs,
            unpack_ib_pso,
            tlas_patch_rs,
            tlas_patch_pso,
            unpack_ring,
            unpack_ring_gpuva,
            unpack_ring_alloc: FenceGatedRing::new(q0_unpack_bytes),
            scratch_ring,
            scratch_ring_gpuva,
            scratch_ring_alloc: FenceGatedRing::new(q0_scratch_bytes),
            _null_tlas_buf: null_tlas_buf,
            null_tlas_gpuva,
            postbuild_uav,
            postbuild_uav_gpuva,
            postbuild_rb,
            postbuild_rb_ptr: rb_ptr.cast::<u64>(),
            free_postbuild_slots: (0..COMPACT_RING_SLOTS).collect(),
            geom_table,
            geom_table_gpuva,
            geom_upload,
            geom_upload_ptr: geom_upload_ptr.cast::<u8>(),
            geom_upload_alloc: FenceGatedRing::new(GEOM_UPLOAD_RING_BYTES),
            _tlas_hash_upload: tlas_hash_upload,
            tlas_hash_upload_gpuva,
            tlas_hash_upload_ptr: tlas_hash_ptr.cast::<u8>(),
            tlas_hash_alloc: FenceGatedRing::new(TLAS_HASH_UPLOAD_RING_BYTES),
            uncommitted_compacts: Vec::new(),
            in_flight_compacts: VecDeque::new(),
            ready_compacts: VecDeque::new(),
            uncommitted_compact_copies: Vec::new(),
            in_flight_compact_copies: VecDeque::new(),
            in_flight_compact_vas: HashSet::new(),
            pinned_source_vas: HashMap::new(),
            uncommitted_blas_ready: Vec::new(),
            in_flight_blas_ready: VecDeque::new(),
            in_flight_tlas_refreshes: VecDeque::new(),
            uncommitted_tlas_ready: Vec::new(),
            retirer: DeferredSliceRetirer::new(),
            uncommitted_temp_bufs: Vec::new(),
            in_flight_temp_bufs: VecDeque::new(),
            governor_frame: 0,
            governor_blas_this_frame: 0,
            governor_compacts_this_frame: 0,
            deferred_blas: VecDeque::new(),
            async_q,
            tlas_signatures: HashMap::new(),
            tlas_stagger: TlasStaggerTracker::new(),
            tlas_stride: 1,
            cached_tlas_hash: CachedTlasHashSlice::default(),
            scratch_prebuild_geoms: Vec::new(),
            scratch_d3d_geoms: Vec::new(),
            scratch_geom_records: Vec::new(),
            last_q0_committed_fence: 0,
        })
    }

    /// Configures secondary-TLAS stagger stride and synchronizes `DeferredSliceRetirer`'s safety guards.
    pub fn set_tlas_stride(&mut self, stride: u64) {
        let clamped = stride.clamp(1, MAX_TLAS_STRIDE);
        self.tlas_stride = clamped;
        self.retirer.set_tlas_stride(clamped);
    }

    pub fn tlas_stride(&self) -> u64 {
        self.tlas_stride
    }

    pub fn has_async_q(&self) -> bool {
        self.async_q.is_some()
    }

    pub fn q0_ring_bytes(&self) -> (u64, u64) {
        (
            self.unpack_ring_alloc.capacity(),
            self.scratch_ring_alloc.capacity(),
        )
    }

    pub fn geom_table_gpuva(&self) -> u64 {
        self.geom_table_gpuva
    }

    pub fn null_tlas_gpuva(&self) -> u64 {
        self.null_tlas_gpuva
    }

    pub fn geom_table_resource(&self) -> &ID3D12Resource {
        &self.geom_table
    }

    /// Ensures `flight.q3_cmds` has an open `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list and
    /// returns a cloned COM handle to it (2ns AddRef, avoiding `&mut self` borrow conflicts).
    fn ensure_q3_list(&mut self, flight: &mut ListRtasFlight) -> Option<ID3D12GraphicsCommandList> {
        if let Some(existing) = flight.q3_cmds.last()
            && !existing.closed
        {
            return Some(existing.list.clone());
        }
        let q3 = self.async_q.as_mut()?;
        let slot = q3.acquire_slot()?;
        let list = slot.list.clone();
        flight.q3_cmds.push(slot);
        Some(list)
    }

    /// Allocates a non-overlapping unpack/instance-patch slice from the fence-gated `unpack_ring`
    /// (or `q3.unpack_ring` when `use_q3 == true`), falling back to a transient fence-retired `DEFAULT` buffer.
    /// Returns `(base_gpuva, byte_offset, optional_transient_buf)`.
    fn alloc_unpack_buf_ex(
        &mut self,
        size: u64,
        flight: Option<&mut ListRtasFlight>,
        use_q3: bool,
    ) -> Option<(u64, u32, Option<ID3D12Resource>)> {
        let aligned = size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        if use_q3
            && let Some(q3) = self.async_q.as_mut()
        {
            if let Some((off, _wrapped, id)) = q3.unpack_ring_alloc.alloc_tracked(aligned, AS_ALIGN)
            {
                if off <= u64::from(u32::MAX) {
                    if let Some(f) = flight {
                        f.q3_unpack_ids.push(id);
                    }
                    return Some((q3.unpack_ring_gpuva, off as u32, None));
                }
                q3.unpack_ring_alloc.cancel_ids(&[id]);
            }
        } else if let Some((off, _wrapped, id)) =
            self.unpack_ring_alloc.alloc_tracked(aligned, AS_ALIGN)
        {
            if off <= u64::from(u32::MAX) {
                if let Some(f) = flight {
                    f.unpack_ids.push(id);
                }
                return Some((self.unpack_ring_gpuva, off as u32, None));
            }
            self.unpack_ring_alloc.cancel_ids(&[id]);
        }
        // Fallback: transient DEFAULT buffer (never overwrites in-flight unpack_ring data!).
        let tmp = Self::make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            aligned,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        crate::host::name(&tmp, || {
            if use_q3 {
                "rtas_q3_temp_unpack".to_owned()
            } else {
                "rtas_temp_unpack".to_owned()
            }
        });
        // SAFETY: live buffer.
        let gpuva = unsafe { tmp.GetGPUVirtualAddress() };
        Some((gpuva, 0, Some(tmp)))
    }

    fn alloc_unpack_buf(
        &mut self,
        size: u64,
        flight: Option<&mut ListRtasFlight>,
    ) -> Option<(u64, u32, Option<ID3D12Resource>)> {
        self.alloc_unpack_buf_ex(size, flight, false)
    }

    /// Allocates a non-overlapping scratch slice from the fence-gated `scratch_ring`
    /// (or `q3.scratch_ring` when `use_q3 == true`), falling back to a transient `DEFAULT` buffer.
    /// Returns `(scratch_gpuva, uses_scratch_ring)`.
    fn alloc_scratch_ex(
        &mut self,
        size: u64,
        flight: Option<&mut ListRtasFlight>,
        use_q3: bool,
    ) -> Option<(u64, bool)> {
        let aligned = size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        if use_q3
            && let Some(q3) = self.async_q.as_mut()
        {
            if let Some((off, _wrapped, id)) =
                q3.scratch_ring_alloc.alloc_tracked(aligned, AS_ALIGN)
            {
                if let Some(f) = flight {
                    f.q3_scratch_ids.push(id);
                }
                return Some((q3.scratch_ring_gpuva + off, true));
            }
        } else if let Some((off, _wrapped, id)) =
            self.scratch_ring_alloc.alloc_tracked(aligned, AS_ALIGN)
        {
            if let Some(f) = flight {
                f.scratch_ids.push(id);
            }
            return Some((self.scratch_ring_gpuva + off, true));
        }
        // Oversized or ring-saturated scratch: transient DEFAULT buffer pinned on owning list/fence.
        let tmp = Self::make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            aligned,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        crate::host::name(&tmp, || {
            if use_q3 {
                "rtas_q3_temp_scratch".to_owned()
            } else {
                "rtas_temp_scratch".to_owned()
            }
        });
        // SAFETY: live buffer.
        let gpuva = unsafe { tmp.GetGPUVirtualAddress() };
        if let Some(f) = flight {
            if use_q3 {
                f.q3_kept_resources.push(tmp);
            } else {
                f.temp_bufs.push(tmp);
            }
        } else {
            self.uncommitted_temp_bufs.push(tmp);
        }
        Some((gpuva, false))
    }

    fn alloc_scratch(
        &mut self,
        size: u64,
        flight: Option<&mut ListRtasFlight>,
    ) -> Option<(u64, bool)> {
        self.alloc_scratch_ex(size, flight, false)
    }

    /// Uploads `bytes` into the fence-gated `geom_upload` ring (or a transient `UPLOAD` fallback).
    /// Returns `(upload_resource_ref_or_transient, offset)`.
    fn stage_geom_upload(
        &mut self,
        bytes: &[u8],
        flight: Option<&mut ListRtasFlight>,
    ) -> Option<(Option<ID3D12Resource>, u64)> {
        let len = bytes.len() as u64;
        if len == 0 {
            return None;
        }
        if let Some((off, _, id)) = self.geom_upload_alloc.alloc_tracked(len, 32) {
            if let Some(f) = flight {
                f.geom_upload_ids.push(id);
            }
            // SAFETY: persistently mapped upload ring, strictly within allocated slice.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.geom_upload_ptr.add(off as usize),
                    bytes.len(),
                );
            }
            return Some((None, off));
        }
        let tmp = Self::make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_UPLOAD,
            len.next_multiple_of(256),
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .ok()?;
        crate::host::name(&tmp, || "rtas_temp_geom_upload".to_owned());
        // SAFETY: freshly created UPLOAD buffer.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            tmp.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            tmp.Unmap(0, None);
        }
        Some((Some(tmp), 0))
    }

    /// Uploads `hash_table` into the fence-gated `tlas_hash_upload` ring (or transient `UPLOAD` fallback),
    /// returning `(gpuva, ring_alloc_id)` where `ring_alloc_id == 0` indicates a transient fallback buffer.
    fn stage_hash_upload_tracked(
        &mut self,
        hash_table: &[TlasHashEntry],
        flight: Option<&mut ListRtasFlight>,
    ) -> Option<(u64, u64)> {
        let byte_len = std::mem::size_of_val(hash_table);
        let len_u64 = byte_len as u64;
        if let Some((off, _, id)) = self.tlas_hash_alloc.alloc_tracked(len_u64, AS_ALIGN) {
            if let Some(f) = flight {
                f.tlas_hash_ids.push(id);
            }
            // SAFETY: persistently mapped upload ring, strictly within allocated slice.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    hash_table.as_ptr().cast::<u8>(),
                    self.tlas_hash_upload_ptr.add(off as usize),
                    byte_len,
                );
            }
            return Some((self.tlas_hash_upload_gpuva + off, id));
        }
        let tmp = Self::make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_UPLOAD,
            len_u64.next_multiple_of(AS_ALIGN),
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .ok()?;
        crate::host::name(&tmp, || "rtas_temp_hash_upload".to_owned());
        // SAFETY: freshly created UPLOAD buffer.
        let gpuva = unsafe {
            let mut ptr = std::ptr::null_mut();
            tmp.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(
                hash_table.as_ptr().cast::<u8>(),
                ptr.cast::<u8>(),
                byte_len,
            );
            tmp.Unmap(0, None);
            tmp.GetGPUVirtualAddress()
        };
        if let Some(f) = flight {
            f.temp_bufs.push(tmp);
        } else {
            self.uncommitted_temp_bufs.push(tmp);
        }
        Some((gpuva, 0))
    }

    /// Returns whether `vfmt` is a legal native PC DXR 1.1 triangle vertex format.
    #[inline]
    const fn is_pc_dxr_vertex_format(vfmt: u32) -> bool {
        matches!(
            vfmt,
            dxgi_fmt::R32G32B32_FLOAT // 6: R32G32B32_FLOAT
                | 10 // R16G16B16A16_FLOAT
                | 13 // R16G16B16A16_SNORM
                | 16 // R32G32_FLOAT
                | 34 // R16G16_FLOAT
                | 37 // R16G16_SNORM
        )
    }

    /// Emits a strictly RX 6800-legal Enhanced Buffer Barrier (validating compute-queue rules when `is_compute`).
    unsafe fn buffer_barrier_typed(
        list: &ID3D12GraphicsCommandList,
        res: &ID3D12Resource,
        sync_before: D3D12_BARRIER_SYNC,
        sync_after: D3D12_BARRIER_SYNC,
        access_before: D3D12_BARRIER_ACCESS,
        access_after: D3D12_BARRIER_ACCESS,
        is_compute: bool,
    ) {
        if is_compute {
            debug_assert!(
                validate_rx6800_compute_barrier(
                    sync_before.0 as u32,
                    sync_after.0 as u32,
                    access_before.0 as u32,
                    access_after.0 as u32,
                )
                .is_ok(),
                "RX 6800 Q[3] compute Enhanced Barrier violation: sync=({:#x}->{:#x}) access=({:#x}->{:#x})",
                sync_before.0,
                sync_after.0,
                access_before.0,
                access_after.0,
            );
        } else {
            debug_assert!(
                validate_rx6800_barrier(
                    sync_before.0 as u32,
                    sync_after.0 as u32,
                    access_before.0 as u32,
                    access_after.0 as u32,
                )
                .is_ok(),
                "RX 6800 Enhanced Barrier violation: sync=({:#x}->{:#x}) access=({:#x}->{:#x})",
                sync_before.0,
                sync_after.0,
                access_before.0,
                access_after.0,
            );
        }
        if let Ok(l7) = list.cast::<ID3D12GraphicsCommandList7>() {
            let mut bb = D3D12_BUFFER_BARRIER {
                SyncBefore: sync_before,
                SyncAfter: sync_after,
                AccessBefore: access_before,
                AccessAfter: access_after,
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Offset: 0,
                Size: u64::MAX,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: &bb,
                },
            };
            // SAFETY: open command list7 and valid buffer barrier.
            unsafe { l7.Barrier(&[group]) };
            let _ = unsafe { std::mem::ManuallyDrop::take(&mut bb.pResource) };
        } else {
            let uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            };
            // SAFETY: open command list.
            unsafe { list.ResourceBarrier(&[uav]) };
        }
    }

    /// Emits a strictly RX 6800-legal Enhanced Buffer Barrier on a DIRECT command list.
    unsafe fn buffer_barrier(
        list: &ID3D12GraphicsCommandList,
        res: &ID3D12Resource,
        sync_before: D3D12_BARRIER_SYNC,
        sync_after: D3D12_BARRIER_SYNC,
        access_before: D3D12_BARRIER_ACCESS,
        access_after: D3D12_BARRIER_ACCESS,
    ) {
        // SAFETY: delegated to typed helper.
        unsafe {
            Self::buffer_barrier_typed(
                list,
                res,
                sync_before,
                sync_after,
                access_before,
                access_after,
                false,
            );
        }
    }

    /// Emits an RX 6800-legal Enhanced Global Barrier for acceleration structure write -> read
    /// (validating compute-queue legality when `is_compute == true`).
    unsafe fn as_global_barrier_typed_access(
        list: &ID3D12GraphicsCommandList,
        sync_before: D3D12_BARRIER_SYNC,
        sync_after: D3D12_BARRIER_SYNC,
        access_before: D3D12_BARRIER_ACCESS,
        access_after: D3D12_BARRIER_ACCESS,
        is_compute: bool,
    ) {
        if is_compute {
            debug_assert!(
                validate_rx6800_compute_barrier(
                    sync_before.0 as u32,
                    sync_after.0 as u32,
                    access_before.0 as u32,
                    access_after.0 as u32,
                )
                .is_ok(),
                "RX 6800 Q[3] compute AS Global Barrier violation: sync=({:#x}->{:#x}) access=({:#x}->{:#x})",
                sync_before.0,
                sync_after.0,
                access_before.0,
                access_after.0,
            );
        } else {
            debug_assert!(
                validate_rx6800_barrier(
                    sync_before.0 as u32,
                    sync_after.0 as u32,
                    access_before.0 as u32,
                    access_after.0 as u32,
                )
                .is_ok(),
                "RX 6800 AS Global Barrier violation: sync=({:#x}->{:#x}) access=({:#x}->{:#x})",
                sync_before.0,
                sync_after.0,
                access_before.0,
                access_after.0,
            );
        }
        if let Ok(l7) = list.cast::<ID3D12GraphicsCommandList7>() {
            let gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: sync_before,
                SyncAfter: sync_after,
                AccessBefore: access_before,
                AccessAfter: access_after,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: &gb,
                },
            };
            // SAFETY: open command list7 and valid global barrier.
            unsafe { l7.Barrier(&[group]) };
        } else {
            let uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            };
            // SAFETY: open command list.
            unsafe { list.ResourceBarrier(&[uav]) };
        }
    }

    unsafe fn as_global_barrier_typed(
        list: &ID3D12GraphicsCommandList,
        sync_before: D3D12_BARRIER_SYNC,
        sync_after: D3D12_BARRIER_SYNC,
        is_compute: bool,
    ) {
        // SAFETY: delegated to explicit-access helper.
        unsafe {
            Self::as_global_barrier_typed_access(
                list,
                sync_before,
                sync_after,
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
                is_compute,
            );
        }
    }

    /// Emits an RX 6800-legal Enhanced Global Barrier on a DIRECT command list.
    unsafe fn as_global_barrier(
        list: &ID3D12GraphicsCommandList,
        sync_before: D3D12_BARRIER_SYNC,
        sync_after: D3D12_BARRIER_SYNC,
    ) {
        // SAFETY: delegated to typed helper.
        unsafe {
            Self::as_global_barrier_typed(list, sync_before, sync_after, false);
        }
    }

    /// Records a BLAS build onto `list` (atomic pre-allocation -> `RTAS_UNPACK_HLSL` -> Enhanced Barrier
    /// -> `BuildRaytracingAccelerationStructure` -> `EmitRaytracingAccelerationStructurePostbuildInfo(COMPACTED_SIZE)`
    /// -> `CopyBufferRegion` into READBACK ring -> resident `RtGeomRecord` upload into `t252`).
    ///
    /// Returns `(Some(entry), did_compute_dispatch)`.
    pub fn build_blas_resolved(
        &mut self,
        reg: &mut RtasRegistry,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        title_blas_va: u64,
        resolved: &[ResolvedGeomInput],
        emit_compaction: bool,
    ) -> (Option<RtasEntry>, bool) {
        self.build_blas_resolved_with_flight(
            reg,
            mode,
            list,
            title_blas_va,
            resolved,
            emit_compaction,
            None,
        )
    }

    pub(crate) fn build_blas_resolved_with_flight(
        &mut self,
        reg: &mut RtasRegistry,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        title_blas_va: u64,
        resolved: &[ResolvedGeomInput],
        emit_compaction: bool,
        flight: Option<&mut ListRtasFlight>,
    ) -> (Option<RtasEntry>, bool) {
        self.build_blas_resolved_with_flight_ex(
            reg,
            mode,
            list,
            title_blas_va,
            resolved,
            emit_compaction,
            flight,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_blas_resolved_with_flight_ex(
        &mut self,
        reg: &mut RtasRegistry,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        title_blas_va: u64,
        resolved: &[ResolvedGeomInput],
        emit_compaction: bool,
        mut flight: Option<&mut ListRtasFlight>,
        allow_q3: bool,
    ) -> (Option<RtasEntry>, bool) {
        if title_blas_va == 0 {
            return (None, false);
        }
        if resolved.is_empty() {
            let entry = reg.insert(title_blas_va, 0, 0, true, 0, false);
            HOOK_COUNTS[6].fetch_add(1, Ordering::Relaxed);
            return (Some(entry), false);
        }
        let use_q3 = allow_q3 && self.async_q.is_some() && flight.is_some();
        // If an intra-list GPU-written BLAS falls back inline to Q[0] while Q[3] owns `postbuild_uav`,
        // skip postbuild emission on Q[0] so `postbuild_uav` remains 100% single-queue on Q[3].
        let emit_compaction = if !use_q3 && self.async_q.is_some() {
            false
        } else {
            emit_compaction
        };
        let blas_list: ID3D12GraphicsCommandList = if use_q3 {
            let Some(f) = flight.as_deref_mut() else {
                return (None, false);
            };
            let Some(l) = self.ensure_q3_list(f) else {
                return (None, false);
            };
            l
        } else {
            list.clone()
        };
        let Ok(list4) = blas_list.cast::<ID3D12GraphicsCommandList4>() else {
            return (None, false);
        };
        let cur_frame = crate::frame::current();

        // Phase 1: Validate every geometry and build canonical prebuild descriptors BEFORE
        // touching the command list so a failed allocation leaves zero partial commands/barriers.
        struct ValidatedGeom<'a> {
            input: &'a ResolvedGeomInput,
            canon: CanonicalGeometry,
            pc_desc: RawGeometryDesc,
            record: RtGeomRecord,
            need_vb_unpack: bool,
            need_ib_unpack: bool,
        }

        let mut validated: Vec<ValidatedGeom<'_>> = Vec::with_capacity(resolved.len());
        let mut prebuild_geoms = std::mem::take(&mut self.scratch_prebuild_geoms);
        prebuild_geoms.clear();
        prebuild_geoms.reserve(resolved.len());

        for g in resolved {
            let canon = canonicalize_geometry_desc(&g.raw);
            let mut pc_desc = canon.desc;

            if pc_desc.geom_type == 0 {
                let vcount = g.raw.vertex_count();
                if vcount == 0 || g.vb_buf_gpuva == 0 {
                    continue;
                }
                if !Self::is_pc_dxr_vertex_format(pc_desc.vertex_format()) {
                    continue;
                }
                let need_vb_unpack = canon.needs_vertex_unpack;
                if need_vb_unpack
                    && canon.orig_vertex_format == dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED
                    && g.vb_byte_off < 32
                {
                    continue;
                }
                if !need_vb_unpack {
                    if pc_desc.vertex_stride == 0 {
                        continue;
                    }
                    if g.vb_buf_bytes > 0 {
                        let need_bytes = u64::from(vcount).saturating_mul(pc_desc.vertex_stride);
                        if u64::from(g.vb_byte_off).saturating_add(need_bytes)
                            > u64::from(g.vb_buf_bytes)
                        {
                            continue;
                        }
                    }
                }

                let has_raw_indices = g.raw.index_count() > 0 && canon.orig_index_format != 0;
                if has_raw_indices && g.ib_buf_gpuva == 0 {
                    // Indexed geometry whose IB shadow is unmapped: skip rather than passing IB=0.
                    continue;
                }

                let can_pack_u16 = vcount <= 65_535;
                let need_ib_unpack = if canon.needs_index_unpack {
                    has_raw_indices
                } else if canon.winding_swap {
                    if has_raw_indices {
                        canon.orig_index_format != dxgi_fmt::R32_UINT || can_pack_u16
                    } else {
                        vcount >= 3 && can_pack_u16
                    }
                } else {
                    false
                };
                if need_ib_unpack {
                    let tri_count = if has_raw_indices {
                        g.raw.index_count() / 3
                    } else {
                        vcount / 3
                    };
                    if tri_count == 0 {
                        continue;
                    }
                    pc_desc.f1_lo = dxgi_fmt::R16_UINT;
                    pc_desc.f2_lo = tri_count * 3;
                } else if has_raw_indices {
                    let elem = if canon.orig_index_format == dxgi_fmt::R32_UINT {
                        4u64
                    } else {
                        2u64
                    };
                    if g.ib_buf_bytes > 0 {
                        let need_bytes = u64::from(g.raw.index_count()).saturating_mul(elem);
                        if u64::from(g.ib_byte_off).saturating_add(need_bytes)
                            > u64::from(g.ib_buf_bytes)
                        {
                            continue;
                        }
                    }
                    pc_desc.index_buffer = g.ib_buf_gpuva.saturating_add(u64::from(g.ib_byte_off));
                } else {
                    pc_desc.index_buffer = 0;
                    pc_desc.f1_lo = 0;
                    pc_desc.f2_lo = 0;
                }

                pc_desc.f0 = g.transform_gpuva;
                if !need_vb_unpack {
                    pc_desc.vertex_buffer = g.vb_buf_gpuva.saturating_add(u64::from(g.vb_byte_off));
                }

                let stride_flags = ((canon.clean_vertex_stride as u32) & 0x7FFF)
                    | if canon.winding_swap { 0x8000 } else { 0 };
                let formats = (canon.orig_vertex_format & 0xFFFF)
                    | ((canon.orig_index_format & 0xFFFF) << 16);
                let record = RtGeomRecord {
                    vb_slot: g.vb_host_slot,
                    vb_off: g.vb_byte_off,
                    ib_slot: g.ib_host_slot,
                    ib_off: g.ib_byte_off,
                    stride_flags,
                    formats,
                    vertex_count: vcount,
                    index_count: g.raw.index_count(),
                };

                prebuild_geoms.push(to_d3d12_geometry_desc(&pc_desc));
                validated.push(ValidatedGeom {
                    input: g,
                    canon,
                    pc_desc,
                    record,
                    need_vb_unpack,
                    need_ib_unpack,
                });
            } else {
                // Procedural AABB geometry: require translated PC GPUVA, count > 0, stride >= 24.
                let aabb_gpuva = g.vb_buf_gpuva.saturating_add(u64::from(g.vb_byte_off));
                if aabb_gpuva == 0
                    || pc_desc.aabb_count() == 0
                    || pc_desc.aabb_stride() < 24
                    || !aabb_gpuva.is_multiple_of(8)
                {
                    continue;
                }
                pc_desc.f1_lo = aabb_gpuva as u32;
                pc_desc.f1_hi = (aabb_gpuva >> 32) as u32;
                prebuild_geoms.push(to_d3d12_geometry_desc(&pc_desc));
                validated.push(ValidatedGeom {
                    input: g,
                    canon,
                    pc_desc,
                    record: RtGeomRecord::default(),
                    need_vb_unpack: false,
                    need_ib_unpack: false,
                });
            }
        }

        if validated.is_empty() {
            self.scratch_prebuild_geoms = prebuild_geoms;
            let (_, live_tlas) = reg.counts();
            if let Some((old_entry, old_slice)) = reg.remove_deferred(title_blas_va) {
                let prev_geom = (old_entry.geom_base != 0 && old_entry.geom_count != 0)
                    .then_some((old_entry.geom_base, old_entry.geom_count));
                if let Some(old_slice) = old_slice {
                    if let Some(f) = flight.as_deref_mut() {
                        f.retired_slices.push((old_slice, true, live_tlas, prev_geom));
                    } else {
                        self.retirer.retire_slice(old_slice, true, live_tlas, prev_geom);
                    }
                } else if let Some((gb, gc)) = prev_geom {
                    reg.free_geom_range(gb, gc);
                }
            }
            let entry = reg.insert(title_blas_va, 0, 0, true, 0, false);
            return (Some(entry), false);
        }

        // Phase 2: Query PrebuildInfo and allocate AS slice + scratch BEFORE recording any GPU work.
        let build_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
            | if emit_compaction {
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION
            } else {
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE
            };
        let prebuild_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: build_flags,
            NumDescs: prebuild_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: prebuild_geoms.as_ptr(),
            },
        };
        let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: live device5 and valid BLAS inputs.
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&prebuild_inputs, &mut prebuild);
        }
        self.scratch_prebuild_geoms = prebuild_geoms;
        if prebuild.ResultDataMaxSizeInBytes == 0 {
            let (_, live_tlas) = reg.counts();
            if let Some((old_entry, old_slice)) = reg.remove_deferred(title_blas_va) {
                let prev_geom = (old_entry.geom_base != 0 && old_entry.geom_count != 0)
                    .then_some((old_entry.geom_base, old_entry.geom_count));
                if let Some(old_slice) = old_slice {
                    if let Some(f) = flight.as_deref_mut() {
                        f.retired_slices.push((old_slice, true, live_tlas, prev_geom));
                    } else {
                        self.retirer.retire_slice(old_slice, true, live_tlas, prev_geom);
                    }
                } else if let Some((gb, gc)) = prev_geom {
                    reg.free_geom_range(gb, gc);
                }
            }
            let entry = reg.insert(title_blas_va, 0, 0, true, 0, false);
            return (Some(entry), false);
        }

        let (_, live_tlas) = reg.counts();
        let Some(slice) =
            reg.allocate_as_for_mode(mode, &self.device, prebuild.ResultDataMaxSizeInBytes)
        else {
            // Sub-heap near 640 MiB ceiling: schedule oldest unused BLASes for safe deferred retirement.
            let victims = reg.evict_oldest_unused_blas(
                cur_frame,
                BLAS_RETIRE_MIN_FRAMES,
                prebuild.ResultDataMaxSizeInBytes.max(SUBHEAP_TLAS_RESERVE_BYTES),
            );
            for (v_slice, v_geom) in victims {
                if let Some(f) = flight.as_deref_mut() {
                    f.retired_slices.push((v_slice, true, live_tlas, v_geom));
                } else {
                    self.retirer.retire_slice(v_slice, true, live_tlas, v_geom);
                }
            }
            return (None, false);
        };
        let Some((scratch_gpuva, scratch_from_ring)) =
            self.alloc_scratch_ex(prebuild.ScratchDataSizeInBytes, flight.as_deref_mut(), use_q3)
        else {
            reg.free_slice(slice);
            return (None, false);
        };

        // Phase 3: Dispatch RTAS_UNPACK_HLSL for any Rockstar custom VB/IB geometries.
        let mut d3d_geoms = std::mem::take(&mut self.scratch_d3d_geoms);
        d3d_geoms.clear();
        d3d_geoms.reserve(validated.len());
        let mut geom_records = std::mem::take(&mut self.scratch_geom_records);
        geom_records.clear();
        geom_records.reserve(validated.len());
        let mut used_unpack_ring = false;
        let mut any_unpacked = false;
        let mut transient_unpack_bufs: Vec<ID3D12Resource> = Vec::new();

        for mut v in validated {
            if v.pc_desc.geom_type == 0 {
                if v.need_vb_unpack {
                    let vcount = v.input.raw.vertex_count();
                    let out_bytes = u64::from(vcount) * 12;
                    let Some((dst_base_gpuva, dst_off, tmp_buf)) =
                        self.alloc_unpack_buf_ex(out_bytes, flight.as_deref_mut(), use_q3)
                    else {
                        continue;
                    };
                    let params: [u32; 8] = [
                        vcount,
                        v.canon.orig_vertex_format,
                        v.canon.clean_vertex_stride as u32,
                        v.input.vb_byte_off,
                        dst_off,
                        v.input.vb_buf_bytes,
                        vcount,
                        0,
                    ];
                    // SAFETY: valid compute PSO, root signature, and live GPUVAs.
                    unsafe {
                        blas_list.SetComputeRootSignature(&self.unpack_vb_rs);
                        blas_list.SetPipelineState(&self.unpack_vb_pso);
                        blas_list.SetComputeRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
                        blas_list.SetComputeRootShaderResourceView(1, v.input.vb_buf_gpuva);
                        blas_list.SetComputeRootUnorderedAccessView(2, dst_base_gpuva);
                        blas_list.Dispatch(vcount.div_ceil(64).max(1), 1, 1);
                    }
                    v.pc_desc.vertex_buffer = dst_base_gpuva + u64::from(dst_off);
                    v.pc_desc.vertex_stride = 12;
                    if let Some(tb) = tmp_buf {
                        transient_unpack_bufs.push(tb);
                    } else {
                        used_unpack_ring = true;
                    }
                    any_unpacked = true;
                }

                if v.need_ib_unpack {
                    let has_raw_indices =
                        v.input.raw.index_count() > 0 && v.canon.orig_index_format != 0;
                    // Never bind `unpack_ring` as both SRV(t0) and UAV(u0): mode 2 never reads t0,
                    // so pass read-only `vb_buf_gpuva` instead of `unpack_ring_gpuva`!
                    let (tri_count, unpack_mode, src_gpuva, src_off, src_bytes) =
                        if has_raw_indices
                            && v.canon.orig_index_format == dxgi_fmt::R16_TYPELESS_MESHLET
                        {
                            (
                                v.input.raw.index_count() / 3,
                                0u32,
                                v.input.ib_buf_gpuva,
                                v.input.ib_byte_off,
                                v.input.ib_buf_bytes,
                            )
                        } else if has_raw_indices
                            && v.canon.orig_index_format == dxgi_fmt::R32_UINT
                        {
                            (
                                v.input.raw.index_count() / 3,
                                3u32,
                                v.input.ib_buf_gpuva,
                                v.input.ib_byte_off,
                                v.input.ib_buf_bytes,
                            )
                        } else if has_raw_indices {
                            (
                                v.input.raw.index_count() / 3,
                                1u32,
                                v.input.ib_buf_gpuva,
                                v.input.ib_byte_off,
                                v.input.ib_buf_bytes,
                            )
                        } else {
                            (
                                v.input.raw.vertex_count() / 3,
                                2u32,
                                v.input.vb_buf_gpuva,
                                0u32,
                                0u32,
                            )
                        };
                    let out_bytes = (u64::from(tri_count) * 6).next_multiple_of(4);
                    let Some((dst_base_gpuva, dst_off, tmp_buf)) =
                        self.alloc_unpack_buf_ex(out_bytes, flight.as_deref_mut(), use_q3)
                    else {
                        continue;
                    };
                    let params: [u32; 8] = [
                        tri_count,
                        unpack_mode,
                        u32::from(v.canon.winding_swap),
                        src_off,
                        dst_off,
                        src_bytes,
                        v.input.raw.vertex_count(),
                        0,
                    ];
                    // SAFETY: valid compute PSO, root signature, and live non-aliasing GPUVAs.
                    unsafe {
                        blas_list.SetComputeRootSignature(&self.unpack_ib_rs);
                        blas_list.SetPipelineState(&self.unpack_ib_pso);
                        blas_list.SetComputeRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
                        blas_list.SetComputeRootShaderResourceView(1, src_gpuva);
                        blas_list.SetComputeRootUnorderedAccessView(2, dst_base_gpuva);
                        blas_list.Dispatch(tri_count.div_ceil(2).div_ceil(64).max(1), 1, 1);
                    }
                    v.pc_desc.index_buffer = dst_base_gpuva + u64::from(dst_off);
                    v.pc_desc.f1_lo = dxgi_fmt::R16_UINT;
                    v.pc_desc.f2_lo = tri_count * 3;
                    if let Some(tb) = tmp_buf {
                        transient_unpack_bufs.push(tb);
                    } else {
                        used_unpack_ring = true;
                    }
                    any_unpacked = true;
                }
            }

            // Lockstep push: `geom_records.len() == d3d_geoms.len()` always!
            geom_records.push(v.record);
            d3d_geoms.push(to_d3d12_geometry_desc(&v.pc_desc));
        }

        if d3d_geoms.is_empty() {
            self.scratch_d3d_geoms = d3d_geoms;
            self.scratch_geom_records = geom_records;
            reg.free_slice(slice);
            for tb in transient_unpack_bufs {
                if let Some(f) = flight.as_deref_mut() {
                    if use_q3 {
                        f.q3_kept_resources.push(tb);
                    } else {
                        f.temp_bufs.push(tb);
                    }
                } else {
                    self.uncommitted_temp_bufs.push(tb);
                }
            }
            let entry = reg.insert(title_blas_va, 0, 0, true, 0, false);
            return (Some(entry), any_unpacked && !use_q3);
        }

        let active_unpack_ring = if use_q3 {
            &self.async_q.as_ref().unwrap().unpack_ring
        } else {
            &self.unpack_ring
        };
        let active_scratch_ring = if use_q3 {
            &self.async_q.as_ref().unwrap().scratch_ring
        } else {
            &self.scratch_ring
        };

        if used_unpack_ring {
            // RX 6800-legal Enhanced Buffer Barrier: COMPUTE_SHADING/UAV -> BUILD_RTAS/SRV.
            // SAFETY: open command list and live unpack_ring.
            unsafe {
                Self::buffer_barrier_typed(
                    &blas_list,
                    active_unpack_ring,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    use_q3,
                );
            }
        }
        for tb in &transient_unpack_bufs {
            // SAFETY: open command list and live transient unpack buffer.
            unsafe {
                Self::buffer_barrier_typed(
                    &blas_list,
                    tb,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    use_q3,
                );
            }
        }
        if any_unpacked {
            HOOK_COUNTS[5].fetch_add(1, Ordering::Relaxed);
        }

        let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: build_flags,
            NumDescs: d3d_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: d3d_geoms.as_ptr(),
            },
        };
        let blas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: slice.pc_gpuva,
            Inputs: blas_inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_gpuva,
        };
        let blas_sync_after = if use_q3 {
            D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                | D3D12_BARRIER_SYNC_COMPUTE_SHADING
        } else {
            D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                | D3D12_BARRIER_SYNC_ALL_SHADING
        };
        // SAFETY: open list4, valid AS/scratch/geometry GPUVAs.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(&blas_desc, None);
            Self::as_global_barrier_typed(
                &blas_list,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                blas_sync_after,
                use_q3,
            );
            if scratch_from_ring {
                Self::buffer_barrier_typed(
                    &blas_list,
                    active_scratch_ring,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    use_q3,
                );
            }
        }

        if used_unpack_ring {
            // Restore unpack_ring to UAV-writable before any subsequent unpack/patch in this list.
            unsafe {
                Self::buffer_barrier_typed(
                    &blas_list,
                    active_unpack_ring,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    use_q3,
                );
            }
        }
        for tb in transient_unpack_bufs {
            if let Some(f) = flight.as_deref_mut() {
                if use_q3 {
                    f.q3_kept_resources.push(tb);
                } else {
                    f.temp_bufs.push(tb);
                }
            } else {
                self.uncommitted_temp_bufs.push(tb);
            }
        }

        // Emit COMPACTED_SIZE postbuild info -> READBACK ring (strictly using an unowned free slot!).
        if emit_compaction
            && let Some(slot) = self.free_postbuild_slots.pop_front()
        {
            let byte_off = (slot * 8) as u64;
            let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: self.postbuild_uav_gpuva + byte_off,
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            };
            // SAFETY: open list4, valid postbuild UAV and built BLAS GPUVA.
            unsafe {
                list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[slice.pc_gpuva]);
                Self::buffer_barrier_typed(
                    &blas_list,
                    &self.postbuild_uav,
                    D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    use_q3,
                );
                blas_list.CopyBufferRegion(&self.postbuild_rb, byte_off, &self.postbuild_uav, byte_off, 8);
                Self::buffer_barrier_typed(
                    &blas_list,
                    &self.postbuild_uav,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    use_q3,
                );
            }
            let pending = PendingCompact {
                title_va: title_blas_va,
                uncompacted_slice: slice,
                rb_slot: slot,
                fence_value: 0,
            };
            if let Some(f) = flight.as_deref_mut() {
                if use_q3 {
                    f.q3_pending_compacts.push(pending);
                } else {
                    f.pending_compacts.push(pending);
                }
            } else {
                self.uncommitted_compacts.push(pending);
            }
        }

        // Upload resident RtGeomRecords into `SLOT_RT_GEOM_TABLE` (`t252`) strictly within bounds.
        let geom_count = geom_records.len() as u32;
        let geom_base = reg.alloc_geom_base(geom_count);
        let mut stored_geom_base = 0u32;
        let mut stored_geom_count = 0u32;
        let rec_bytes = (geom_records.len() * size_of::<RtGeomRecord>()) as u64;
        if geom_base != 0
            && u64::from(geom_base) + u64::from(geom_count) <= u64::from(RT_GEOM_MAX_RECORDS)
        {
            // SAFETY: `RtGeomRecord` is `#[repr(C)]` plain data of exact size 32 bytes.
            let raw_bytes = unsafe {
                std::slice::from_raw_parts(
                    geom_records.as_ptr().cast::<u8>(),
                    rec_bytes as usize,
                )
            };
            if let Some((tmp_upload, up_off)) =
                self.stage_geom_upload(raw_bytes, flight.as_deref_mut())
            {
                let dst_off = u64::from(RT_GEOM_RECORDS_OFFSET)
                    + u64::from(geom_base) * u64::from(RT_GEOM_RECORD_BYTES);
                let src_res = tmp_upload.as_ref().unwrap_or(&self.geom_upload);
                // SAFETY: RX 6800-legal Enhanced Buffer Barriers (NO SYNC_ALL / ACCESS_COMMON!).
                unsafe {
                    Self::buffer_barrier(
                        list,
                        &self.geom_table,
                        D3D12_BARRIER_SYNC_ALL_SHADING,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                    );
                    list.CopyBufferRegion(&self.geom_table, dst_off, src_res, up_off, rec_bytes);
                    Self::buffer_barrier(
                        list,
                        &self.geom_table,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_SYNC_ALL_SHADING,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    );
                }
                if let Some(tmp) = tmp_upload {
                    if let Some(f) = flight.as_deref_mut() {
                        f.temp_bufs.push(tmp);
                    } else {
                        self.uncommitted_temp_bufs.push(tmp);
                    }
                }
                stored_geom_base = geom_base;
                stored_geom_count = geom_count;
                HOOK_COUNTS[11].fetch_add(geom_records.len() as u64, Ordering::Relaxed);
            } else {
                reg.free_geom_range(geom_base, geom_count);
            }
        }

        let prev_geom = reg.get(title_blas_va).and_then(|e| {
            (e.geom_base != 0 && e.geom_count != 0).then_some((e.geom_base, e.geom_count))
        });
        let entry = reg.insert_with_meta(
            title_blas_va,
            slice.pc_gpuva,
            stored_geom_base,
            stored_geom_count,
            false,
            slice.size,
            false,
            cur_frame,
        );
        // Gate cross-list TLAS visibility until this BLAS build's exact submission fence lands!
        // (Same-list TLAS builds still see it via `origin_list_raw`, and once submitted on Q[3]
        // cross-list TLAS builds see it via `q3_fence_val` + GPU-side `q0.Wait(&q3_fence, val)`.)
        reg.set_pending_gpu(title_blas_va, list.as_raw() as usize);
        if let Some(f) = flight.as_deref_mut() {
            if use_q3 {
                f.q3_has_blas_build = true;
                f.q3_pending_blas_ready.push((title_blas_va, slice.pc_gpuva));
            } else {
                f.pending_blas_ready.push((title_blas_va, slice.pc_gpuva));
            }
        } else {
            self.uncommitted_blas_ready
                .push((title_blas_va, slice.pc_gpuva));
        }
        if let Some(old_slice) = reg.replace_slice(title_blas_va, slice) {
            if let Some(f) = flight.as_deref_mut() {
                f.retired_slices
                    .push((old_slice, true, live_tlas, prev_geom));
            } else {
                self.retirer
                    .retire_slice(old_slice, true, live_tlas, prev_geom);
            }
        } else if let Some((gb, gc)) = prev_geom {
            // No old slice existed, only recycle old geom range once safe via deferred dummy or immediate if empty.
            reg.free_geom_range(gb, gc);
        }
        HOOK_COUNTS[4].fetch_add(1, Ordering::Relaxed);
        self.scratch_d3d_geoms = d3d_geoms;
        self.scratch_geom_records = geom_records;
        // When unpack ran on Q[3], Q[0]'s compute RS/PSO was NOT clobbered!
        (Some(entry), any_unpacked && !use_q3)
    }

    /// Drains ready compaction readbacks (up to `max_per_call`), executing
    /// `CopyRaytracingAccelerationStructure(COMPACT)` into the GPU-only `DEFAULT` sub-heap.
    ///
    /// **Two-stage publication (zero out-of-order TLAS/CopyAS race):**
    /// `compact_slice` is NOT published to [`RtasRegistry`] until the GPU fence for this
    /// command list strictly completes in [`Self::reclaim_at`], and `uncompacted_slice` stays
    /// pinned in `pinned_source_vas` until that copy lands AND then enters `+4` frame / `>= 2`
    /// TLAS rebuild retirement!
    pub fn drain_compactions_on_list(
        &mut self,
        reg: &mut RtasRegistry,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        max_per_call: usize,
    ) -> usize {
        self.drain_compactions_with_flight(reg, mode, list, max_per_call, None)
    }

    pub(crate) fn drain_compactions_with_flight(
        &mut self,
        reg: &mut RtasRegistry,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        max_per_call: usize,
        mut flight: Option<&mut ListRtasFlight>,
    ) -> usize {
        if self.ready_compacts.is_empty() || max_per_call == 0 {
            return 0;
        }
        let use_q3 = self.async_q.is_some() && flight.is_some();
        let mut q3_list_opt: Option<ID3D12GraphicsCommandList> = None;
        let mut compacted = 0usize;
        let mut emitted_pre_barrier = false;
        while compacted < max_per_call {
            let Some(job) = self.ready_compacts.pop_front() else {
                break;
            };
            // Never launch two concurrent compactions for the same BLAS.
            if self.in_flight_compact_vas.contains(&job.title_va) {
                continue;
            }
            // Verify entry still points to this GPU-ready uncompacted BLAS (wasn't rebuilt or evicted).
            let Some(cur) = reg.get(job.title_va) else {
                continue;
            };
            if cur.compacted
                || !cur.ready_on_gpu
                || cur.pc_gpuva != job.uncompacted_slice.pc_gpuva
            {
                continue;
            }
            let target_size = job.compacted_size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
            if target_size < AS_ALIGN || target_size >= job.uncompacted_slice.size {
                continue;
            }
            // Reserve >= SUBHEAP_TLAS_RESERVE_BYTES (16 MiB) headroom so compaction never starves TLAS rebuilds!
            if reg.subheap_available_bytes() < target_size.saturating_add(SUBHEAP_TLAS_RESERVE_BYTES)
            {
                self.ready_compacts.push_front(job);
                break;
            }
            let Some(compact_slice) = reg.allocate_as_for_mode(mode, &self.device, target_size)
            else {
                self.ready_compacts.push_front(job);
                break;
            };
            let compact_list: ID3D12GraphicsCommandList = if use_q3 {
                if let Some(ref l) = q3_list_opt {
                    l.clone()
                } else {
                    let Some(f) = flight.as_deref_mut() else {
                        reg.free_slice(compact_slice);
                        self.ready_compacts.push_front(job);
                        break;
                    };
                    let Some(l) = self.ensure_q3_list(f) else {
                        reg.free_slice(compact_slice);
                        self.ready_compacts.push_front(job);
                        break;
                    };
                    q3_list_opt = Some(l.clone());
                    l
                }
            } else {
                list.clone()
            };
            let Ok(list4) = compact_list.cast::<ID3D12GraphicsCommandList4>() else {
                reg.free_slice(compact_slice);
                self.ready_compacts.push_front(job);
                break;
            };
            if !emitted_pre_barrier {
                // Ensure any prior AS writes AND reads (including RayQuery/TLAS reads) on
                // recycled sub-heap slices are synchronized for BOTH source reads and
                // destination writes before `CopyRaytracingAccelerationStructure(COMPACT)`.
                let pre_sync = if use_q3 {
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_COMPUTE_SHADING
                } else {
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_ALL_SHADING
                };
                // SAFETY: open command list.
                unsafe {
                    Self::as_global_barrier_typed_access(
                        &compact_list,
                        pre_sync,
                        D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                        use_q3,
                    );
                }
                emitted_pre_barrier = true;
            }
            // SAFETY: open list4, live source and compacted destination AS GPUVAs.
            unsafe {
                list4.CopyRaytracingAccelerationStructure(
                    compact_slice.pc_gpuva,
                    job.uncompacted_slice.pc_gpuva,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
                );
            }
            self.in_flight_compact_vas.insert(job.title_va);
            *self
                .pinned_source_vas
                .entry(job.uncompacted_slice.pc_gpuva)
                .or_insert(0) += 1;
            let copy_job = PendingCompactCopy {
                title_va: job.title_va,
                uncompacted_slice: job.uncompacted_slice,
                compact_slice,
                fence_value: 0,
            };
            if let Some(f) = flight.as_deref_mut() {
                if use_q3 {
                    f.q3_pending_compact_copies.push(copy_job);
                } else {
                    f.pending_compact_copies.push(copy_job);
                }
            } else {
                self.uncommitted_compact_copies.push(copy_job);
            }
            compacted += 1;
        }
        if compacted > 0 {
            let post_list = q3_list_opt.as_ref().unwrap_or(list);
            let post_sync = if use_q3 {
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COMPUTE_SHADING
            } else {
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_ALL_SHADING
            };
            // SAFETY: open command list.
            unsafe {
                Self::as_global_barrier_typed(
                    post_list,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    post_sync,
                    use_q3,
                );
            }
            HOOK_COUNTS[8].fetch_add(compacted as u64, Ordering::Relaxed);
        }
        compacted
    }

    /// Records a TLAS build onto `list` atomically (prebuild + all allocations FIRST ->
    /// `TLAS_PATCH_HLSL` -> RX 6800-legal Enhanced Buffer Barriers -> `BuildRaytracingAccelerationStructure(TLAS)`
    /// -> register in `RtasRegistry` + assign permanent 64-slot `RtasBank` slot!).
    ///
    /// Returns `Some((entry, bank_slot))` (caller updates `descriptor::host` outside locks).
    pub fn build_tlas_resolved(
        &mut self,
        reg: &mut RtasRegistry,
        bank: &mut RtasBank,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        title_tlas_va: u64,
        src_instances_gpuva: u64,
        instance_count: u32,
    ) -> Option<(RtasEntry, u32)> {
        self.build_tlas_resolved_with_flight(
            reg,
            bank,
            mode,
            list,
            title_tlas_va,
            src_instances_gpuva,
            instance_count,
            None,
            false,
            None,
        )
        .map(|(entry, slot, _)| (entry, slot))
    }

    /// Evaluates staggered secondary-TLAS throttling for `(title_tlas_va, instance_count, cur_frame)`.
    /// Returns `Some((live_entry, bank_slot))` when an already-live secondary TLAS should reuse its
    /// valid live GPUVA & bank slot on this staggered frame (zero shadow refresh, zero hash upload,
    /// zero GPU build!). ALWAYS returns `None` (force build) when:
    /// - `stride <= 1`, OR
    /// - this TLAS is not yet live (`ready_on_gpu == false`, `pc_gpuva == 0`, or bank mismatch), OR
    /// - this TLAS is the primary TLAS (largest `instance_count`), OR
    /// - `retirer` urgently needs TLAS rebuilds (`retired_backlog > threshold`) or sub-heap headroom is tight, OR
    /// - `(cur_frame + slot_idx) % stride == 0` or `cur_frame - last_built_frame >= stride`.
    pub(crate) fn try_stagger_skip_tlas(
        &mut self,
        reg: &mut RtasRegistry,
        bank: &RtasBank,
        title_tlas_va: u64,
        instance_count: u32,
        cur_frame: u64,
        stride: u64,
    ) -> Option<(RtasEntry, u32)> {
        if title_tlas_va == 0 || instance_count == 0 {
            return None;
        }
        let existing = reg.get(title_tlas_va).filter(|e| e.is_tlas);
        let existing_slot = bank.lookup_slot(title_tlas_va);
        let existing_bank_gpuva = bank.lookup_gpuva(title_tlas_va);
        let is_live = existing.is_some_and(|e| {
            e.pc_gpuva != 0
                && e.ready_on_gpu
                && existing_slot != 0
                && existing_bank_gpuva == e.pc_gpuva
        });
        let retirer_urgent = tlas_stagger_retirer_urgent(
            self.retirer.pending_blas_count(),
            reg.subheap_available_bytes(),
            rt_tlas_stagger_backlog(),
        );
        if self.tlas_stagger.evaluate(
            title_tlas_va,
            instance_count,
            cur_frame,
            stride,
            is_live,
            retirer_urgent,
        ) == TlasStaggerDecision::StaggerSkip
            && let Some(ex) = existing
        {
            reg.touch_last_used_frame(title_tlas_va, cur_frame);
            HOOK_COUNTS[12].fetch_add(1, Ordering::Relaxed);
            HOOK_COUNTS[14].fetch_add(1, Ordering::Relaxed);
            return Some((ex, existing_slot));
        }
        None
    }

    /// Returns `Some((entry, bank_slot, skipped))`. When `skipped == true`, the TLAS's input
    /// instance descriptors and `reg.blas_gen()` were unchanged since its last live build, so the
    /// redundant GPU rebuild was skipped and the existing live TLAS GPUVA & bank slot are reused!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_tlas_resolved_with_flight(
        &mut self,
        reg: &mut RtasRegistry,
        bank: &mut RtasBank,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        title_tlas_va: u64,
        src_instances_gpuva: u64,
        instance_count: u32,
        inst_hash: Option<u64>,
        skip_unchanged: bool,
        flight: Option<&mut ListRtasFlight>,
    ) -> Option<(RtasEntry, u32, bool)> {
        let cur_frame = crate::frame::current();
        self.build_tlas_resolved_with_flight_ex(
            reg,
            bank,
            mode,
            list,
            title_tlas_va,
            src_instances_gpuva,
            instance_count,
            inst_hash,
            skip_unchanged,
            1,
            cur_frame,
            flight,
        )
    }

    /// Full TLAS builder supporting both unchanged-content skipping and staggered secondary-TLAS
    /// throttling (`tlas_stride > 1`) with per-`(frame, blas_gen)` cached GPU hash table reuse.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_tlas_resolved_with_flight_ex(
        &mut self,
        reg: &mut RtasRegistry,
        bank: &mut RtasBank,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        title_tlas_va: u64,
        src_instances_gpuva: u64,
        instance_count: u32,
        inst_hash: Option<u64>,
        skip_unchanged: bool,
        tlas_stride: u64,
        cur_frame: u64,
        mut flight: Option<&mut ListRtasFlight>,
    ) -> Option<(RtasEntry, u32, bool)> {
        if title_tlas_va == 0 {
            return None;
        }
        if instance_count == 0 || src_instances_gpuva == 0 {
            self.tlas_signatures.remove(&title_tlas_va);
            self.tlas_stagger.remove(title_tlas_va);
            let entry = reg.insert(title_tlas_va, 0, 0, false, 0, true);
            let slot = if let Some(f) = flight.as_deref_mut() {
                let (s, old) = bank.assign_deferred(title_tlas_va, 0);
                if let Some(o) = old {
                    f.tlas_bank_retires.push(o);
                }
                s
            } else {
                bank.assign(title_tlas_va, 0)
            };
            return Some((entry, slot, false));
        }
        let blas_gen = reg.blas_gen();

        // Fast-path 1: skip redundant TLAS rebuild when instance content hash & BLAS-table generation
        // are identical to the existing live TLAS and no retired BLAS slice needs more TLAS epochs!
        if skip_unchanged {
            let existing = reg.get(title_tlas_va).filter(|e| e.is_tlas);
            let existing_gpuva = existing.map_or(0, |e| e.pc_gpuva);
            let existing_slot = bank.lookup_slot(title_tlas_va);
            let existing_bank_gpuva = bank.lookup_gpuva(title_tlas_va);
            match tlas_skip_decision(
                true,
                self.tlas_signatures.get(&title_tlas_va).copied(),
                instance_count,
                inst_hash,
                blas_gen,
                existing_gpuva,
                existing_slot,
                existing_bank_gpuva,
                self.retirer.needs_tlas_rebuild(),
            ) {
                TlasSkipDecision::Skip => {
                    if let Some(ex) = existing {
                        reg.touch_last_used_frame(title_tlas_va, cur_frame);
                        HOOK_COUNTS[12].fetch_add(1, Ordering::Relaxed);
                        return Some((ex, existing_slot, true));
                    }
                }
                TlasSkipDecision::NoPriorSignature => {
                    TLAS_SKIP_REJECTS[0].fetch_add(1, Ordering::Relaxed);
                }
                TlasSkipDecision::RetirerNeedsEpoch => {
                    TLAS_SKIP_REJECTS[3].fetch_add(1, Ordering::Relaxed);
                }
                TlasSkipDecision::BlasGenChanged => {
                    TLAS_SKIP_REJECTS[4].fetch_add(1, Ordering::Relaxed);
                }
                TlasSkipDecision::CountChanged => {
                    TLAS_SKIP_REJECTS[5].fetch_add(1, Ordering::Relaxed);
                }
                TlasSkipDecision::HashChanged => {
                    TLAS_SKIP_REJECTS[6].fetch_add(1, Ordering::Relaxed);
                }
                TlasSkipDecision::NoHash | TlasSkipDecision::Disabled => {
                    // `NoHash` granular reason (`gpu` vs `vq`) is counted at hash-capture site.
                }
            }
        }

        // Fast-path 2: staggered secondary-TLAS throttling when `tlas_stride > 1`.
        if tlas_stride > 1
            && let Some((ex, existing_slot)) = self.try_stagger_skip_tlas(
                reg,
                bank,
                title_tlas_va,
                instance_count,
                cur_frame,
                tlas_stride,
            )
        {
            return Some((ex, existing_slot, true));
        }

        let Ok(list4) = list.cast::<ID3D12GraphicsCommandList4>() else {
            return None;
        };

        // 1. Query TLAS prebuild info FIRST (`InstanceDescs` is ignored by GetPrebuildInfo).
        let prebuild_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: instance_count,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: live device5 and valid TLAS inputs.
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&prebuild_inputs, &mut prebuild);
        }
        if prebuild.ResultDataMaxSizeInBytes == 0 {
            self.tlas_signatures.remove(&title_tlas_va);
            let entry = reg.insert(title_tlas_va, 0, 0, false, 0, true);
            let slot = bank.assign(title_tlas_va, 0);
            return Some((entry, slot, false));
        }

        // 2. Pre-allocate TLAS slice, scratch, hash table upload, and patched instance slice
        //    BEFORE emitting any command or barrier so OOM never leaves dangling barrier states!
        let (_, live_tlas) = reg.counts();
        let Some(slice) =
            reg.allocate_as_for_mode(mode, &self.device, prebuild.ResultDataMaxSizeInBytes)
        else {
            let victims = reg.evict_oldest_unused_blas(
                cur_frame,
                BLAS_RETIRE_MIN_FRAMES,
                prebuild.ResultDataMaxSizeInBytes.max(SUBHEAP_TLAS_RESERVE_BYTES),
            );
            for (v_slice, v_geom) in victims {
                if let Some(f) = flight.as_deref_mut() {
                    f.retired_slices.push((v_slice, true, live_tlas, v_geom));
                } else {
                    self.retirer.retire_slice(v_slice, true, live_tlas, v_geom);
                }
            }
            return None;
        };
        let Some((scratch_gpuva, scratch_from_ring)) =
            self.alloc_scratch(prebuild.ScratchDataSizeInBytes, flight.as_deref_mut())
        else {
            reg.free_slice(slice);
            return None;
        };

        let list_raw = list.as_raw() as usize;
        let has_local_blas = reg.has_pending_local_blas(list_raw);
        let q3_needed = self.async_q.as_ref().map_or(0, |q3| q3.submitted);

        // Reuse ONE GPU hash table upload slice across all TLAS builds in the same `(frame, blas_gen)`
        // when no list-local BLASes exist (0 HashMap scans, 0 Vec allocs, 0 duplicate uploads!).
        let cached_hit = if !has_local_blas
            && self.cached_tlas_hash.alloc_id != 0
            && self.cached_tlas_hash.frame == cur_frame
            && self.cached_tlas_hash.blas_gen == blas_gen
            && flight.is_some()
            && self.tlas_hash_alloc.retain_id(self.cached_tlas_hash.alloc_id)
        {
            if let Some(f) = flight.as_deref_mut() {
                f.tlas_hash_ids.push(self.cached_tlas_hash.alloc_id);
            }
            Some((self.cached_tlas_hash.gpuva, self.cached_tlas_hash.table_len))
        } else {
            None
        };
        let (hash_gpuva, hash_table_len) = if let Some(hit) = cached_hit {
            hit
        } else {
            let hash_table = reg.build_gpu_hash_table_cached(64, list_raw);
            let tbl_len = hash_table.len();
            let Some((gpuva, alloc_id)) =
                self.stage_hash_upload_tracked(&hash_table, flight.as_deref_mut())
            else {
                reg.free_slice(slice);
                return None;
            };
            if !has_local_blas && alloc_id != 0 && flight.is_some() {
                self.cached_tlas_hash = CachedTlasHashSlice {
                    frame: cur_frame,
                    blas_gen,
                    alloc_id,
                    gpuva,
                    table_len: tbl_len,
                };
            }
            (gpuva, tbl_len)
        };

        let inst_bytes = u64::from(instance_count) * 64;
        let Some((dst_inst_base_gpuva, dst_inst_off, dst_inst_tmp)) =
            self.alloc_unpack_buf(inst_bytes, flight.as_deref_mut())
        else {
            reg.free_slice(slice);
            return None;
        };
        let dst_inst_gpuva = dst_inst_base_gpuva + u64::from(dst_inst_off);

        // 3. Dispatch `TLAS_PATCH_HLSL` -> writes patched PC instances (`u0`) and `blas_geom_base[inst]` (`u1`).
        let params: [u32; 4] = [
            instance_count,
            (hash_table_len - 1) as u32,
            hash_table_len.min(64) as u32,
            0,
        ];
        // SAFETY: open command list, valid PSO/RS, live non-overlapping GPUVAs.
        unsafe {
            Self::buffer_barrier(
                list,
                &self.geom_table,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            );
            list.SetComputeRootSignature(&self.tlas_patch_rs);
            list.SetPipelineState(&self.tlas_patch_pso);
            list.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, src_instances_gpuva);
            list.SetComputeRootShaderResourceView(2, hash_gpuva);
            list.SetComputeRootUnorderedAccessView(3, dst_inst_gpuva);
            list.SetComputeRootUnorderedAccessView(4, self.geom_table_gpuva);
            list.Dispatch(instance_count.div_ceil(64).max(1), 1, 1);

            // RX 6800-legal Enhanced Buffer Barriers:
            // dst_inst buffer: COMPUTE_SHADING/UAV -> BUILD_RTAS/SRV
            // geom_table:      COMPUTE_SHADING/UAV -> ALL_SHADING/SRV
            let dst_res = dst_inst_tmp.as_ref().unwrap_or(&self.unpack_ring);
            Self::buffer_barrier(
                list,
                dst_res,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            );
            Self::buffer_barrier(
                list,
                &self.geom_table,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            );
        }

        // 4. Build native PC TLAS.
        let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: instance_count,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: dst_inst_gpuva,
            },
        };
        let tlas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: slice.pc_gpuva,
            Inputs: tlas_inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_gpuva,
        };
        // SAFETY: open list4, valid AS/scratch/instance GPUVAs.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(&tlas_desc, None);
            Self::as_global_barrier(
                list,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_SYNC_ALL_SHADING,
            );
            if scratch_from_ring {
                Self::buffer_barrier(
                    list,
                    &self.scratch_ring,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                );
            }
            if dst_inst_tmp.is_none() {
                // Restore unpack_ring to UAV-writable for subsequent unpack/patch dispatches.
                Self::buffer_barrier(
                    list,
                    &self.unpack_ring,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                );
            }
        }
        if let Some(tmp) = dst_inst_tmp {
            if let Some(f) = flight.as_deref_mut() {
                f.temp_bufs.push(tmp);
            } else {
                self.uncommitted_temp_bufs.push(tmp);
            }
        }

        if let Some(f) = flight.as_deref_mut() {
            f.tlas_builds = f.tlas_builds.saturating_add(1);
            if self.async_q.is_some() {
                f.needs_q3_wait = true;
                f.wait_q3_fence = f.wait_q3_fence.max(q3_needed);
            }
        } else {
            self.retirer.note_tlas_built();
        }
        let prev_tlas_ready = reg
            .get(title_tlas_va)
            .is_some_and(|e| e.is_tlas && e.pc_gpuva != 0 && e.ready_on_gpu);
        let mut entry = reg.insert_with_meta(
            title_tlas_va,
            slice.pc_gpuva,
            0,
            0,
            false,
            slice.size,
            true,
            cur_frame,
        );
        // Gate staggering on first build: keep `ready_on_gpu == false` until this TLAS's first
        // Q[0] build fence actually lands in `reclaim_full` (subsequent rebuilds of an already-live
        // TLAS preserve `ready_on_gpu == true` so pipelined frames stagger cleanly on FIFO Q[0]).
        if !prev_tlas_ready {
            reg.set_pending_gpu(title_tlas_va, list_raw);
            entry.ready_on_gpu = false;
            entry.origin_list_raw = list_raw;
        }
        self.tlas_stagger
            .note_built(title_tlas_va, instance_count, cur_frame);
        if let Some(hash) = inst_hash {
            self.tlas_signatures.insert(
                title_tlas_va,
                TlasBuildSignature {
                    instance_count,
                    inst_hash: hash,
                    blas_gen,
                    pc_gpuva: slice.pc_gpuva,
                },
            );
        } else {
            self.tlas_signatures.remove(&title_tlas_va);
        }
        if let Some(old_slice) = reg.replace_slice(title_tlas_va, slice) {
            if let Some(f) = flight.as_deref_mut() {
                f.retired_slices.push((old_slice, false, live_tlas, None));
            } else {
                self.retirer.retire_slice(old_slice, false, live_tlas, None);
            }
        }
        let bank_slot = if let Some(f) = flight.as_deref_mut() {
            let (s, old) = bank.assign_deferred(title_tlas_va, slice.pc_gpuva);
            if let Some(o) = old {
                f.tlas_bank_retires.push(o);
            }
            f.tlas_view_refreshes.push((title_tlas_va, slice.pc_gpuva));
            s
        } else {
            self.uncommitted_tlas_ready
                .push((title_tlas_va, slice.pc_gpuva));
            bank.assign(title_tlas_va, slice.pc_gpuva)
        };
        HOOK_COUNTS[9].fetch_add(1, Ordering::Relaxed);
        Some((entry, bank_slot, false))
    }

    /// Executes `CopyRaytracingAccelerationStructure` (`CLONE` / `COMPACT`) on `list`.
    pub fn copy_as_on_list(
        &mut self,
        reg: &mut RtasRegistry,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        dest_va: u64,
        src_va: u64,
        copy_mode: u32,
    ) -> bool {
        self.copy_as_on_list_with_flight(reg, mode, list, dest_va, src_va, copy_mode, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_as_on_list_with_flight(
        &mut self,
        reg: &mut RtasRegistry,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        dest_va: u64,
        src_va: u64,
        copy_mode: u32,
        mut flight: Option<&mut ListRtasFlight>,
    ) -> bool {
        if dest_va == 0 {
            return false;
        }
        let Some(src_entry) = reg.get(src_va) else {
            return false;
        };
        if src_entry.pc_gpuva == 0 || src_entry.size_bytes == 0 {
            reg.insert(dest_va, 0, src_entry.geom_base, true, 0, src_entry.is_tlas);
            return true;
        }
        let Ok(list4) = list.cast::<ID3D12GraphicsCommandList4>() else {
            return false;
        };
        let Some(dst_slice) = reg.allocate_as_for_mode(mode, &self.device, src_entry.size_bytes)
        else {
            return false;
        };
        let d3d_mode = if copy_mode == 1 {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE
        };
        // SAFETY: open list4, live AS GPUVAs.
        unsafe {
            Self::as_global_barrier_typed_access(
                list,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
                    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                false,
            );
            list4.CopyRaytracingAccelerationStructure(dst_slice.pc_gpuva, src_entry.pc_gpuva, d3d_mode);
            Self::as_global_barrier(
                list,
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_ALL_SHADING,
            );
        }
        let (_, live_tlas) = reg.counts();
        let cur_frame = crate::frame::current();
        reg.insert_with_meta(
            dest_va,
            dst_slice.pc_gpuva,
            src_entry.geom_base,
            src_entry.geom_count,
            copy_mode == 1 || src_entry.compacted,
            dst_slice.size,
            src_entry.is_tlas,
            cur_frame,
        );
        if !src_entry.is_tlas {
            reg.set_pending_gpu(dest_va, list.as_raw() as usize);
            if let Some(f) = flight.as_deref_mut() {
                f.pending_blas_ready.push((dest_va, dst_slice.pc_gpuva));
            } else {
                self.uncommitted_blas_ready
                    .push((dest_va, dst_slice.pc_gpuva));
            }
        }
        if let Some(f) = flight.as_deref_mut()
            && let Some(ref q3) = self.async_q
        {
            f.needs_q3_wait = true;
            f.wait_q3_fence = f.wait_q3_fence.max(src_entry.q3_fence_val.max(q3.submitted));
        }
        if let Some(old_slice) = reg.replace_slice(dest_va, dst_slice) {
            if let Some(f) = flight.as_deref_mut() {
                f.retired_slices
                    .push((old_slice, !src_entry.is_tlas, live_tlas, None));
            } else {
                self.retirer
                    .retire_slice(old_slice, !src_entry.is_tlas, live_tlas, None);
            }
        }
        HOOK_COUNTS[10].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Associates all uncommitted standalone/test compaction readbacks, ring slices, and retiring
    /// AS slices with `(fence_value, current_frame)`.
    pub fn commit_flight_at(&mut self, fence_value: u64, current_frame: u64) {
        self.last_q0_committed_fence = self.last_q0_committed_fence.max(fence_value);
        for mut pc in self.uncommitted_compacts.drain(..) {
            pc.fence_value = fence_value;
            self.in_flight_compacts.push_back(pc);
        }
        for mut cc in self.uncommitted_compact_copies.drain(..) {
            cc.fence_value = fence_value;
            self.in_flight_compact_copies.push_back(cc);
        }
        for (va, gpuva) in self.uncommitted_blas_ready.drain(..) {
            self.in_flight_blas_ready
                .push_back((fence_value, va, gpuva));
        }
        for (va, gpuva) in self.uncommitted_tlas_ready.drain(..) {
            self.in_flight_tlas_refreshes
                .push_back((fence_value, va, gpuva));
        }
        self.unpack_ring_alloc.commit_flight(fence_value);
        self.scratch_ring_alloc.commit_flight(fence_value);
        self.geom_upload_alloc.commit_flight(fence_value);
        self.tlas_hash_alloc.commit_flight(fence_value);
        self.retirer.commit_flight(fence_value, current_frame);
        for buf in self.uncommitted_temp_bufs.drain(..) {
            self.in_flight_temp_bufs.push_back((fence_value, buf));
        }
    }

    /// Reclaims completed `Q[3]` compute lists, rings, BLAS-ready markers, two-stage compaction
    /// copies, postbuild readbacks, and per-flight pinned resources using `q3.fence.GetCompletedValue()`.
    pub(crate) fn reclaim_q3_inner(
        &mut self,
        reg: &mut RtasRegistry,
        q0_retire_fence: u64,
        current_frame: u64,
    ) -> usize {
        let Some(ref mut q3) = self.async_q else {
            return 0;
        };
        // SAFETY: free-threaded D3D12 fence read.
        let q3_completed = unsafe { q3.fence.GetCompletedValue() };
        if q3_completed == u64::MAX {
            return 0;
        }
        q3.reclaim_completed_lists(q3_completed);

        // 1. Mark newly-built Q[3] BLASes GPU-ready.
        while let Some(&(fence, title_va, pc_gpuva)) = q3.in_flight_blas_ready.front() {
            if fence <= q3_completed {
                q3.in_flight_blas_ready.pop_front();
                reg.mark_ready_on_gpu(title_va, pc_gpuva);
            } else {
                break;
            }
        }

        // 2. Two-stage Q[3] compaction publication: publish `compact_slice` ONLY now that
        //    Q[3] CopyRaytracingAccelerationStructure(COMPACT) has 100% completed on the GPU!
        let (_, live_tlas) = reg.counts();
        while let Some(front) = q3.in_flight_compact_copies.front() {
            if front.fence_value <= q3_completed {
                let cc = q3.in_flight_compact_copies.pop_front().unwrap();
                self.in_flight_compact_vas.remove(&cc.title_va);
                if let Some(cnt) = self.pinned_source_vas.get_mut(&cc.uncompacted_slice.pc_gpuva) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.pinned_source_vas.remove(&cc.uncompacted_slice.pc_gpuva);
                    }
                }
                let still_matches = reg.get(cc.title_va).is_some_and(|cur| {
                    !cur.compacted && cur.pc_gpuva == cc.uncompacted_slice.pc_gpuva
                });
                if still_matches {
                    if let Some((_, Some(old_slice))) = reg.mark_compacted_deferred(
                        cc.title_va,
                        cc.compact_slice.pc_gpuva,
                        cc.compact_slice.size,
                        Some(cc.compact_slice),
                    ) {
                        self.retirer.retire_committed(
                            old_slice,
                            true,
                            live_tlas,
                            None,
                            q0_retire_fence,
                            current_frame,
                        );
                    }
                } else {
                    reg.free_slice(cc.compact_slice);
                }
            } else {
                break;
            }
        }

        // 3. Harvest completed Q[3] postbuild COMPACTED_SIZE readbacks.
        let mut ready_added = 0usize;
        while let Some(front) = q3.in_flight_compacts.front() {
            if front.fence_value <= q3_completed {
                let pc = q3.in_flight_compacts.pop_front().unwrap();
                // SAFETY: Q[3] fence landed and `rb_slot < COMPACT_RING_SLOTS`.
                let compacted_size = unsafe { *self.postbuild_rb_ptr.add(pc.rb_slot) };
                self.free_postbuild_slots.push_back(pc.rb_slot);
                if compacted_size >= AS_ALIGN && compacted_size < pc.uncompacted_slice.size {
                    self.ready_compacts.push_back(ReadyCompact {
                        title_va: pc.title_va,
                        uncompacted_slice: pc.uncompacted_slice,
                        compacted_size,
                    });
                    ready_added += 1;
                }
            } else {
                break;
            }
        }

        // 4. Reclaim Q[3]'s dedicated fence-gated rings & drop per-flight pinned resources.
        q3.unpack_ring_alloc.reclaim(q3_completed);
        q3.scratch_ring_alloc.reclaim(q3_completed);
        while let Some(&(fence, _)) = q3.in_flight_kept.front() {
            if fence <= q3_completed {
                let _ = q3.in_flight_kept.pop_front();
            } else {
                break;
            }
        }
        ready_added
    }

    /// Submits all recorded `Q[3]` compute command lists across `flights` in one batched
    /// `q3.ExecuteCommandLists` + `q3.Signal(&q3.fence, q3_val)` (optionally issuing GPU-side
    /// `q3.Wait(q0_fence, q0_val)` first so `Q[0]` uploads/skinning are visible to `Q[3]`).
    ///
    /// Returns the signalled `q3_fence` value (`0` if `async_q` is off or no `q3_cmds` existed).
    pub(crate) fn submit_q3_flights_inner(
        &mut self,
        reg: &mut RtasRegistry,
        flights: &mut [&mut ListRtasFlight],
        wait_q0: Option<(&ID3D12Fence, u64)>,
        current_frame: u64,
    ) -> u64 {
        let q0_retire_fence = self.last_q0_committed_fence;
        let _ = self.reclaim_q3_inner(reg, q0_retire_fence, current_frame);
        let Some(ref mut q3) = self.async_q else {
            return 0;
        };

        let mut closed_slots: Vec<Q3CommandSlot> = Vec::new();
        let mut cmd_lists: Vec<Option<ID3D12CommandList>> = Vec::new();
        for f in flights.iter_mut() {
            for mut slot in f.q3_cmds.drain(..) {
                // SAFETY: close open compute command list prior to ExecuteCommandLists.
                if !slot.closed {
                    if unsafe { slot.list.Close() }.is_err() {
                        q3.recycle_cancelled_slot(slot);
                        continue;
                    }
                    slot.closed = true;
                }
                if let Ok(cl) = slot.list.cast::<ID3D12CommandList>() {
                    cmd_lists.push(Some(cl));
                    closed_slots.push(slot);
                } else {
                    q3.recycle_cancelled_slot(slot);
                }
            }
        }
        if cmd_lists.is_empty() {
            return 0;
        }

        // SAFETY: valid D3D12 compute queue, closed compute command lists, live fences.
        unsafe {
            if let Some((q0_fence, q0_val)) = wait_q0
                && q0_val > 0
                && q0_fence.GetCompletedValue() < q0_val
            {
                let _ = q3.queue.Wait(q0_fence, q0_val);
            }
            q3.queue.ExecuteCommandLists(&cmd_lists);
            q3.submitted = q3.submitted.saturating_add(1);
            let _ = q3.queue.Signal(&q3.fence, q3.submitted);
        }
        let q3_val = q3.submitted;
        HOOK_COUNTS[13].fetch_add(1, Ordering::Relaxed);

        for slot in closed_slots {
            q3.in_flight_lists.push_back((q3_val, slot));
        }
        let mut kept_batch: Vec<ID3D12Resource> = Vec::new();
        for f in flights.iter_mut() {
            q3.unpack_ring_alloc.commit_ids(&f.q3_unpack_ids, q3_val);
            f.q3_unpack_ids.clear();
            q3.scratch_ring_alloc.commit_ids(&f.q3_scratch_ids, q3_val);
            f.q3_scratch_ids.clear();
            for mut pc in f.q3_pending_compacts.drain(..) {
                pc.fence_value = q3_val;
                q3.in_flight_compacts.push_back(pc);
            }
            for mut cc in f.q3_pending_compact_copies.drain(..) {
                cc.fence_value = q3_val;
                q3.in_flight_compact_copies.push_back(cc);
            }
            for (va, gpuva) in f.q3_pending_blas_ready.drain(..) {
                reg.mark_q3_submitted(va, gpuva, q3_val);
                q3.in_flight_blas_ready.push_back((q3_val, va, gpuva));
            }
            kept_batch.extend(f.q3_kept_resources.drain(..));
            f.q3_has_blas_build = false;
        }
        if !kept_batch.is_empty() {
            q3.in_flight_kept.push_back((q3_val, kept_batch));
        }
        q3_val
    }

    /// Issues a non-blocking GPU-side `q0.Wait(&q3_fence, target_q3)` ONLY if `Q[3]` has not
    /// already completed `target_q3` and `Q[0]` has not already waited on it. NEVER CPU-stalls!
    pub(crate) fn wait_q3_on_queue_inner(&mut self, q0: &ID3D12CommandQueue, target_q3: u64) -> bool {
        let Some(ref mut q3) = self.async_q else {
            return false;
        };
        let target = if target_q3 == 0 { q3.submitted } else { target_q3 };
        if target == 0 || target <= q3.last_q0_waited {
            return false;
        }
        // SAFETY: free-threaded D3D12 fence read & GPU-side queue wait.
        unsafe {
            if q3.fence.GetCompletedValue() >= target {
                q3.last_q0_waited = q3.last_q0_waited.max(target);
                return false;
            }
            if q0.Wait(&q3.fence, target).is_ok() {
                q3.last_q0_waited = q3.last_q0_waited.max(target);
                return true;
            }
        }
        false
    }

    /// CPU-waits for all submitted `Q[3]` work to finish (used ONLY in `VICTORY_LATE_WAIT=0`
    /// synchronous mode and unit tests; NEVER called on the normal async `Q[0]` frame path!).
    pub(crate) fn wait_q3_cpu_idle_inner(&self) {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        let Some(ref q3) = self.async_q else {
            return;
        };
        let target = q3.submitted;
        if target == 0 {
            return;
        }
        // SAFETY: live fence and event wait.
        unsafe {
            if q3.fence.GetCompletedValue() < target
                && let Ok(ev) = CreateEventW(None, false, false, None)
            {
                if q3.fence.SetEventOnCompletion(target, ev).is_ok() {
                    WaitForSingleObject(ev, INFINITE);
                }
                let _ = CloseHandle(ev);
            }
        }
    }

    /// Commits ONLY the exact per-`HostList` flights belonging to the submission signalled at
    /// `(fence_value, current_frame)` — leaving any concurrent/speculative `HostList`s untouched!
    pub(crate) fn commit_list_flights_at(
        &mut self,
        flights: Vec<ListRtasFlight>,
        bank: &mut RtasBank,
        fence_value: u64,
        current_frame: u64,
    ) {
        self.last_q0_committed_fence = self.last_q0_committed_fence.max(fence_value);
        for mut f in flights {
            self.unpack_ring_alloc
                .commit_ids(&f.unpack_ids, fence_value);
            self.scratch_ring_alloc
                .commit_ids(&f.scratch_ids, fence_value);
            self.geom_upload_alloc
                .commit_ids(&f.geom_upload_ids, fence_value);
            self.tlas_hash_alloc
                .commit_ids(&f.tlas_hash_ids, fence_value);
            for mut pc in f.pending_compacts.drain(..) {
                pc.fence_value = fence_value;
                self.in_flight_compacts.push_back(pc);
            }
            for mut cc in f.pending_compact_copies.drain(..) {
                cc.fence_value = fence_value;
                self.in_flight_compact_copies.push_back(cc);
            }
            for (va, gpuva) in f.pending_blas_ready.drain(..) {
                self.in_flight_blas_ready
                    .push_back((fence_value, va, gpuva));
            }
            if f.tlas_builds > 0 {
                self.retirer
                    .note_tlas_built_committed(f.tlas_builds, fence_value);
            }
            for (slice, is_blas, live_tlas, geom_range) in f.retired_slices.drain(..) {
                self.retirer.retire_committed(
                    slice,
                    is_blas,
                    live_tlas,
                    geom_range,
                    fence_value,
                    current_frame,
                );
            }
            if !f.tlas_bank_retires.is_empty() {
                bank.retire_slots_committed(&f.tlas_bank_retires, fence_value);
            }
            for (title_va, pc_gpuva) in f.tlas_view_refreshes.drain(..) {
                self.in_flight_tlas_refreshes
                    .push_back((fence_value, title_va, pc_gpuva));
            }
            for buf in f.temp_bufs.drain(..) {
                self.in_flight_temp_bufs.push_back((fence_value, buf));
            }
        }
    }

    /// Releases resources owned by an unsubmitted/cancelled speculative `HostList` so ring slots,
    /// postbuild readback slots, Q[3] compute slots, and compaction slices never leak.
    pub(crate) fn cancel_list_flight(
        &mut self,
        mut f: ListRtasFlight,
        reg: &mut RtasRegistry,
        bank: &mut RtasBank,
    ) {
        self.unpack_ring_alloc.cancel_ids(&f.unpack_ids);
        self.scratch_ring_alloc.cancel_ids(&f.scratch_ids);
        self.geom_upload_alloc.cancel_ids(&f.geom_upload_ids);
        self.tlas_hash_alloc.cancel_ids(&f.tlas_hash_ids);
        for pc in f.pending_compacts.drain(..) {
            self.free_postbuild_slots.push_back(pc.rb_slot);
        }
        for cc in f.pending_compact_copies.drain(..) {
            self.in_flight_compact_vas.remove(&cc.title_va);
            if let Some(cnt) = self.pinned_source_vas.get_mut(&cc.uncompacted_slice.pc_gpuva) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.pinned_source_vas.remove(&cc.uncompacted_slice.pc_gpuva);
                }
            }
            // Copy never ran on the GPU, so `compact_slice` was never written or referenced.
            reg.free_slice(cc.compact_slice);
        }
        for (va, gpuva) in f.pending_blas_ready.drain(..) {
            if let Some(slice) = reg.cancel_pending_blas(va, gpuva) {
                reg.free_slice(slice);
            }
        }
        // Cancel Q[3]-owned uncommitted resources if this speculative list never submitted.
        if let Some(ref mut q3) = self.async_q {
            q3.unpack_ring_alloc.cancel_ids(&f.q3_unpack_ids);
            q3.scratch_ring_alloc.cancel_ids(&f.q3_scratch_ids);
            for slot in f.q3_cmds.drain(..) {
                q3.recycle_cancelled_slot(slot);
            }
        }
        for pc in f.q3_pending_compacts.drain(..) {
            self.free_postbuild_slots.push_back(pc.rb_slot);
        }
        for cc in f.q3_pending_compact_copies.drain(..) {
            self.in_flight_compact_vas.remove(&cc.title_va);
            if let Some(cnt) = self.pinned_source_vas.get_mut(&cc.uncompacted_slice.pc_gpuva) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.pinned_source_vas.remove(&cc.uncompacted_slice.pc_gpuva);
                }
            }
            reg.free_slice(cc.compact_slice);
        }
        for (va, gpuva) in f.q3_pending_blas_ready.drain(..) {
            if let Some(slice) = reg.cancel_pending_blas(va, gpuva) {
                reg.free_slice(slice);
            }
        }
        if !f.tlas_bank_retires.is_empty() {
            bank.cancel_slots(&f.tlas_bank_retires);
        }
        // Any retired slices still stay pinned safely behind current frame in case already referenced.
        let cur_frame = crate::frame::current();
        for (slice, is_blas, live_tlas, geom_range) in f.retired_slices.drain(..) {
            self.retirer
                .retire_committed(slice, is_blas, live_tlas, geom_range, 0, cur_frame);
        }
        // `f.temp_bufs` and `f.q3_kept_resources` drop cleanly because the cancelled list never ran.
    }

    /// Convenience wrapper using `crate::frame::current()`.
    pub fn commit_flight(&mut self, fence_value: u64) {
        self.commit_flight_at(fence_value, crate::frame::current());
    }

    /// Harvests completed compaction readbacks, publishes GPU-completed two-stage compaction copies,
    /// marks completed BLAS builds visible to cross-list TLASes, reclaims fence-gated ring space,
    /// and frees retired AS slices ONLY once their fence, `+4` frame grace, `>= max(2, live_tlas)`
    /// TLAS rebuilds, AND zero active compaction-source pins all hold.
    ///
    /// Returns `(ready_compacts_added, freed_slices, completed_tlas_view_refreshes)`.
    pub(crate) fn reclaim_full(
        &mut self,
        reg: &mut RtasRegistry,
        completed_fence: u64,
        current_frame: u64,
    ) -> (usize, usize, Vec<(u64, u64)>) {
        if completed_fence == u64::MAX {
            return (0, 0, Vec::new());
        }
        // 0. Harvest completed async compute Q[3] work (BLAS-ready, two-stage compactions, readbacks, rings).
        //    Gate Q[3]-published compacted BLAS retirements on `last_q0_committed_fence` (not `completed_fence`),
        //    so already-submitted Q[0] TLAS builds / RayQuery flights referencing `old_slice` MUST land first!
        let q0_retire_fence = self.last_q0_committed_fence.max(completed_fence);
        let mut ready_added = self.reclaim_q3_inner(reg, q0_retire_fence, current_frame);

        // 1. Mark newly-built Q[0] BLASes GPU-ready now that their submission fence has completed.
        while let Some(&(fence, title_va, pc_gpuva)) = self.in_flight_blas_ready.front() {
            if fence <= completed_fence {
                self.in_flight_blas_ready.pop_front();
                reg.mark_ready_on_gpu(title_va, pc_gpuva);
            } else {
                break;
            }
        }

        // 2. Two-stage compaction publication (inline Q[0] path): publish `compact_slice` into `RtasRegistry`
        //    ONLY now that `CopyRaytracingAccelerationStructure(COMPACT)` has 100% completed on the GPU!
        let (_, live_tlas) = reg.counts();
        while let Some(front) = self.in_flight_compact_copies.front() {
            if front.fence_value <= completed_fence {
                let cc = self.in_flight_compact_copies.pop_front().unwrap();
                self.in_flight_compact_vas.remove(&cc.title_va);
                if let Some(cnt) = self.pinned_source_vas.get_mut(&cc.uncompacted_slice.pc_gpuva) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.pinned_source_vas.remove(&cc.uncompacted_slice.pc_gpuva);
                    }
                }
                let still_matches = reg.get(cc.title_va).is_some_and(|cur| {
                    !cur.compacted && cur.pc_gpuva == cc.uncompacted_slice.pc_gpuva
                });
                if still_matches {
                    if let Some((_, Some(old_slice))) = reg.mark_compacted_deferred(
                        cc.title_va,
                        cc.compact_slice.pc_gpuva,
                        cc.compact_slice.size,
                        Some(cc.compact_slice),
                    ) {
                        // Defer freeing displaced uncompacted BLAS slice behind `q0_retire_fence`
                        // (so already-submitted Q[0] TLAS/RayQuery flights MUST land first!) plus
                        // `+4` frames AND `>= max(2, live_tlas)` TLAS rebuilds.
                        self.retirer.retire_committed(
                            old_slice,
                            true,
                            live_tlas,
                            None,
                            q0_retire_fence,
                            current_frame,
                        );
                    }
                } else {
                    // BLAS was rebuilt or evicted while copy was in flight; copy fence landed and
                    // nobody ever referenced `compact_slice`, so recycle it immediately.
                    reg.free_slice(cc.compact_slice);
                }
            } else {
                break;
            }
        }

        // 3. Harvest completed Q[0] postbuild COMPACTED_SIZE readbacks.
        while let Some(front) = self.in_flight_compacts.front() {
            if front.fence_value <= completed_fence {
                let pc = self.in_flight_compacts.pop_front().unwrap();
                // SAFETY: GPU fence landed and `rb_slot < COMPACT_RING_SLOTS`.
                let compacted_size = unsafe { *self.postbuild_rb_ptr.add(pc.rb_slot) };
                self.free_postbuild_slots.push_back(pc.rb_slot);
                if compacted_size >= AS_ALIGN && compacted_size < pc.uncompacted_slice.size {
                    self.ready_compacts.push_back(ReadyCompact {
                        title_va: pc.title_va,
                        uncompacted_slice: pc.uncompacted_slice,
                        compacted_size,
                    });
                    ready_added += 1;
                }
            } else {
                break;
            }
        }

        // 4. Reclaim fence-gated ring allocators (stops at any uncommitted/in-flight head entry).
        self.unpack_ring_alloc.reclaim(completed_fence);
        self.scratch_ring_alloc.reclaim(completed_fence);
        self.geom_upload_alloc.reclaim(completed_fence);
        self.tlas_hash_alloc.reclaim(completed_fence);

        // 5. Free retired AS slices ONLY when fence + frame grace + TLAS epoch + not pinned as compact source!
        let pinned = &self.pinned_source_vas;
        let ready_slices = self
            .retirer
            .reclaim_with_pins(completed_fence, current_frame, |va| {
                pinned.get(&va).copied().unwrap_or(0) > 0
            });
        let freed_slices = ready_slices.len();
        for (slice, geom_range) in ready_slices {
            reg.free_slice(slice);
            if let Some((gb, gc)) = geom_range {
                reg.free_geom_range(gb, gc);
            }
        }

        // 6. Drop standalone/fallback temp buffers whose GPU fence has completed.
        while let Some(&(fence, _)) = self.in_flight_temp_bufs.front() {
            if fence <= completed_fence {
                let _ = self.in_flight_temp_bufs.pop_front();
            } else {
                break;
            }
        }

        // 7. Collect completed Zone 0+1 TLAS view refreshes (caller publishes outside locks)
        //    and mark first-built TLASes `ready_on_gpu = true` now that their Q[0] fence landed.
        let mut tlas_refreshes = Vec::new();
        while let Some(&(fence, title_va, pc_gpuva)) = self.in_flight_tlas_refreshes.front() {
            if fence <= completed_fence {
                self.in_flight_tlas_refreshes.pop_front();
                reg.mark_tlas_ready_on_gpu(title_va);
                tlas_refreshes.push((title_va, pc_gpuva));
            } else {
                break;
            }
        }

        (ready_added, freed_slices, tlas_refreshes)
    }

    /// Harvests completed compaction readbacks, publishes completed compactions, reclaims rings,
    /// and frees retired AS slices that satisfy all retirement guards.
    pub fn reclaim_at(
        &mut self,
        reg: &mut RtasRegistry,
        completed_fence: u64,
        current_frame: u64,
    ) -> (usize, usize) {
        let (ready_added, freed_slices, _) = self.reclaim_full(reg, completed_fence, current_frame);
        (ready_added, freed_slices)
    }

    /// Convenience wrapper using `crate::frame::current()`.
    pub fn reclaim(&mut self, reg: &mut RtasRegistry, completed_fence: u64) -> (usize, usize) {
        self.reclaim_at(reg, completed_fence, crate::frame::current())
    }

    pub fn ready_compactions_len(&self) -> usize {
        self.ready_compacts.len()
    }

    pub fn in_flight_free_slices_len(&self) -> usize {
        self.retirer.pending_count()
    }
}

#[cfg(windows)]
impl Drop for DxrRuntime {
    fn drop(&mut self) {
        self.wait_q3_cpu_idle_inner();
    }
}

/// Global lazy [`DxrRuntime`] (`None` until first DXR execution when `RtMode::Shadow | RtMode::Hw`).
#[cfg(windows)]
static DXR_RUNTIME: Mutex<Option<DxrRuntime>> = Mutex::new(None);
#[cfg(windows)]
static DXR_RUNTIME_TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Refcounted `HostHeap` raw SRV slot + pinned backing resource per resident `(heap_id, shadow_id)`
/// for `RtGeomRecord` (`t252`).
struct PinnedSrvSlot<R> {
    slot: u32,
    /// Number of active/retired-in-flight `t252` `geom_base` owners plus in-progress BLAS resolves.
    refs: u32,
    resource: R,
}

// SAFETY: `ID3D12Resource` is free-threaded COM; tracker access is serialized by Mutex.
#[cfg(windows)]
unsafe impl Send for PinnedSrvSlot<ID3D12Resource> {}

/// Refcounted pin table linking `(heap_id, shadow_id)` SRV slots and backing `Shadow.buffer`
/// resources strictly to live and retired-in-flight `t252` `geom_base` allocations.
///
/// - **Zero GPU UAF**: a slot/resource stays pinned until ALL owning `geom_base` ranges pass
///   GPU fence + `+4` frame + TLAS rebuild retirement and call `RtasRegistry::free_geom_range`.
/// - **Zero Shared-RAM / dynamic-slot leak**: once `refs` reaches `0`, `(heap_id, slot, resource)`
///   moves to `pending_releases` so `HostHeap::null_raw_at` + `_mm_sfence` + `host::retire` run
///   outside all RTAS locks, and `slot` is recycled privately via FIFO `free_slots` (NEVER returned
///   to `HostHeap::dynamic` where `Zone2Slab` could leave an unnulled dangling texture/buffer
///   descriptor readable by an old `t252` `RtGeomRecord`).
pub(crate) struct ShadowSrvPinTracker<R> {
    slots: HashMap<(u64, u64), PinnedSrvSlot<R>>,
    geom_owners: HashMap<u32, Vec<(u64, u64)>>,
    pending_releases: Vec<(u64, u32, R)>,
    free_slots: HashMap<u64, VecDeque<u32>>,
}

impl<R> ShadowSrvPinTracker<R> {
    pub(crate) fn new() -> Self {
        Self {
            slots: HashMap::new(),
            geom_owners: HashMap::new(),
            pending_releases: Vec::new(),
            free_slots: HashMap::new(),
        }
    }

    /// Pops the oldest nulled RTAS-private dynamic slot for `heap_id` (FIFO reuse).
    pub(crate) fn pop_free_slot(&mut self, heap_id: u64) -> Option<u32> {
        self.free_slots.get_mut(&heap_id)?.pop_front()
    }

    /// Returns a nulled RTAS-private dynamic slot back to `heap_id`'s FIFO free list.
    pub(crate) fn push_free_slot(&mut self, heap_id: u64, slot: u32) {
        self.free_slots.entry(heap_id).or_default().push_back(slot);
    }

    /// Looks up `key` without modifying its refcount (used when the caller already holds a pin).
    pub(crate) fn peek_slot(&self, key: (u64, u64)) -> Option<u32> {
        self.slots.get(&key).map(|e| e.slot)
    }

    /// Increments `refs` for an existing `(heap_id, shadow_id)` entry and returns its slot.
    pub(crate) fn try_acquire_existing(&mut self, key: (u64, u64)) -> Option<u32> {
        let entry = self.slots.get_mut(&key)?;
        entry.refs = entry.refs.saturating_add(1);
        Some(entry.slot)
    }

    /// Inserts a newly-allocated `slot` + `resource` with `refs = 1`, or acquires the winner if
    /// another thread inserted `key` concurrently. Returns `(slot_to_use, duplicate_slot_to_release)`.
    pub(crate) fn insert_or_acquire(
        &mut self,
        key: (u64, u64),
        slot: u32,
        resource: R,
    ) -> (u32, Option<u32>) {
        if let Some(existing) = self.slots.get_mut(&key) {
            existing.refs = existing.refs.saturating_add(1);
            return (existing.slot, Some(slot));
        }
        self.slots.insert(
            key,
            PinnedSrvSlot {
                slot,
                refs: 1,
                resource,
            },
        );
        (slot, None)
    }

    /// Transfers ownership of `keys` (each holding `+1` ref) to `geom_base`.
    pub(crate) fn attach_geom_pins(&mut self, geom_base: u32, keys: Vec<(u64, u64)>) {
        if keys.is_empty() {
            return;
        }
        if geom_base == 0 {
            self.release_keys(&keys);
            return;
        }
        if let Some(old_keys) = self.geom_owners.insert(geom_base, keys) {
            self.release_keys(&old_keys);
        }
    }

    /// Releases all pins owned by `geom_base`, queueing any `refs == 0` entries for host cleanup.
    pub(crate) fn release_geom_pins(&mut self, geom_base: u32) {
        if geom_base == 0 {
            return;
        }
        if let Some(keys) = self.geom_owners.remove(&geom_base) {
            self.release_keys(&keys);
        }
    }

    /// Decrements `refs` for each key in `keys`, queueing any `refs == 0` entries for host cleanup.
    pub(crate) fn release_keys(&mut self, keys: &[(u64, u64)]) {
        for &key in keys {
            let became_zero = if let Some(entry) = self.slots.get_mut(&key) {
                entry.refs = entry.refs.saturating_sub(1);
                entry.refs == 0
            } else {
                false
            };
            if became_zero
                && let Some(removed) = self.slots.remove(&key)
            {
                self.pending_releases
                    .push((key.0, removed.slot, removed.resource));
            }
        }
    }

    pub(crate) fn drain_pending_releases(&mut self) -> Vec<(u64, u32, R)> {
        std::mem::take(&mut self.pending_releases)
    }

    pub(crate) fn live_slot_count(&self) -> usize {
        self.slots.len()
    }

    #[cfg(test)]
    pub(crate) fn live_owner_count(&self) -> usize {
        self.geom_owners.len()
    }
}

#[cfg(windows)]
static SHADOW_SRV_SLOTS: OnceLock<Mutex<ShadowSrvPinTracker<ID3D12Resource>>> = OnceLock::new();

/// RAII guard holding per-BLAS deduplicated `(heap_id, shadow_id)` pin acquisitions until either
/// transferred to `attach_geom_pins(geom_base, ...)` on successful upload or released on drop.
#[cfg(windows)]
struct OwnedShadowPins {
    keys: Vec<(u64, u64)>,
}

#[cfg(windows)]
impl OwnedShadowPins {
    fn new() -> Self {
        Self { keys: Vec::new() }
    }

    #[inline]
    fn contains(&self, key: (u64, u64)) -> bool {
        self.keys.contains(&key)
    }

    #[inline]
    fn push(&mut self, key: (u64, u64)) {
        self.keys.push(key);
    }

    #[inline]
    fn take_keys(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.keys)
    }
}

#[cfg(windows)]
impl Drop for OwnedShadowPins {
    fn drop(&mut self) {
        if !self.keys.is_empty() {
            let keys = std::mem::take(&mut self.keys);
            release_shadow_srv_keys_deferred(&keys);
            drain_pending_srv_releases();
        }
    }
}

#[cfg(windows)]
fn attach_geom_pins(geom_base: u32, keys: Vec<(u64, u64)>) {
    if keys.is_empty() {
        return;
    }
    let cache = SHADOW_SRV_SLOTS.get_or_init(|| Mutex::new(ShadowSrvPinTracker::new()));
    let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
    tracker.attach_geom_pins(geom_base, keys);
}

#[cfg(windows)]
fn release_geom_pins_deferred(geom_base: u32) {
    let Some(cache) = SHADOW_SRV_SLOTS.get() else {
        return;
    };
    let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
    tracker.release_geom_pins(geom_base);
}

#[cfg(windows)]
fn release_shadow_srv_keys_deferred(keys: &[(u64, u64)]) {
    if keys.is_empty() {
        return;
    }
    let Some(cache) = SHADOW_SRV_SLOTS.get() else {
        return;
    };
    let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
    tracker.release_keys(keys);
}

/// Releases zero-ref dynamic SRV slots back to `HostHeap` and retires their backing `ID3D12Resource`s.
/// MUST be called strictly outside `DXR_RUNTIME`, `REGISTRY`, and `RTAS_BANK` locks.
#[cfg(windows)]
fn drain_pending_srv_releases() {
    let Some(cache) = SHADOW_SRV_SLOTS.get() else {
        return;
    };
    let batch = {
        let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
        tracker.drain_pending_releases()
    };
    if batch.is_empty() {
        return;
    }
    let mut recycled: Vec<(u64, u32)> = Vec::new();
    let applied = crate::descriptor::with_view_heap(|h| {
        let cur_id = h.id();
        let mut any_nulled = false;
        for &(hid, slot, _) in &batch {
            if hid == cur_id {
                h.null_raw_at(slot);
                recycled.push((cur_id, slot));
                any_nulled = true;
            }
        }
        if any_nulled {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: SSE `sfence` is baseline on x86_64; flushes WC GPU-BAR null descriptor
            // writes before recycling slots privately or retiring backing buffers.
            unsafe {
                std::arch::x86_64::_mm_sfence();
            }
        }
    })
    .is_some();
    if !applied {
        let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
        tracker.pending_releases.extend(batch);
        return;
    }
    if !recycled.is_empty() {
        let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
        for (hid, slot) in recycled {
            tracker.push_free_slot(hid, slot);
        }
    }
    for (_, _, buf) in batch {
        crate::host::retire(buf);
    }
}

#[cfg(windows)]
fn shadow_srv_pin_count() -> usize {
    SHADOW_SRV_SLOTS
        .get()
        .and_then(|c| c.lock().ok().map(|t| t.live_slot_count()))
        .unwrap_or(0)
}

/// Fast-path atomic hint: frame index on which the per-frame BLAS burst governor reached `max_blas_per_frame()`
/// (`u64::MAX` = none). Allows overflow BLASes in burst frames to skip `resolve_geom_for_host` completely.
#[cfg(windows)]
static GOVERNOR_FULL_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Fast-path atomic mirror of `DxrRuntime::deferred_blas.len()` so steady-state TLAS builds avoid
/// acquiring `DXR_RUNTIME` twice when no deferred BLASes are queued.
#[cfg(windows)]
static DEFERRED_BLAS_COUNT: AtomicUsize = AtomicUsize::new(0);

#[cfg(windows)]
fn ensure_shadow_srv_slot_for_heap(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    heap_id: u64,
    last_slot: &mut (u64, u32),
    owned_pins: &mut OwnedShadowPins,
) -> u32 {
    if heap_id == 0 {
        return 0;
    }
    let shadow_id = shadow.id();
    if last_slot.0 == shadow_id && last_slot.1 != 0 {
        return last_slot.1;
    }
    let key = (heap_id, shadow_id);
    let cache = SHADOW_SRV_SLOTS.get_or_init(|| Mutex::new(ShadowSrvPinTracker::new()));
    if owned_pins.contains(key) {
        let slot = {
            let tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
            tracker.peek_slot(key).unwrap_or(0)
        };
        if slot != 0 {
            *last_slot = (shadow_id, slot);
            return slot;
        }
    }
    let recycled_slot = {
        let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = tracker.try_acquire_existing(key) {
            owned_pins.push(key);
            *last_slot = (shadow_id, slot);
            return slot;
        }
        tracker.pop_free_slot(heap_id)
    };
    let allocated = crate::descriptor::with_view_heap(|h| {
        if h.id() != heap_id {
            return None;
        }
        let slot = recycled_slot.or_else(|| h.dynamic(1))?;
        h.raw_at(slot, &shadow.buffer, 0, shadow.width());
        Some(slot)
    })
    .flatten();
    if let Some(allocated_slot) = allocated {
        let (slot, dup_slot) = {
            let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
            tracker.insert_or_acquire(key, allocated_slot, shadow.buffer.clone())
        };
        if let Some(dup) = dup_slot {
            let nulled = crate::descriptor::with_view_heap(|h| {
                if h.id() == heap_id {
                    h.null_raw_at(dup);
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        std::arch::x86_64::_mm_sfence();
                    }
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
            if nulled {
                let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
                tracker.push_free_slot(heap_id, dup);
            }
        }
        owned_pins.push(key);
        *last_slot = (shadow_id, slot);
        slot
    } else {
        if let Some(r) = recycled_slot {
            let mut tracker = cache.lock().unwrap_or_else(|e| e.into_inner());
            tracker.push_free_slot(heap_id, r);
        }
        0
    }
}

#[cfg(windows)]
fn with_runtime<R>(f: impl FnOnce(&mut DxrRuntime) -> R) -> Option<R> {
    if !rt_mode().uses_dxr() {
        return None;
    }
    let mut newly_built_null_tlas = 0u64;
    let out = {
        let mut guard = DXR_RUNTIME.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() && !DXR_RUNTIME_TRIED.swap(true, Ordering::AcqRel) {
            if let Some(host) = crate::host::host()
                && let Some(mut rt) = DxrRuntime::new_with_async(&host.device, rt_async_q_enabled())
            {
                rt.set_tlas_stride(rt_tlas_stride());
                GEOM_TABLE_GPUVA.store(rt.geom_table_gpuva(), Ordering::Release);
                let null_va = rt.null_tlas_gpuva();
                if null_va != 0 {
                    NULL_TLAS_GPUVA.store(null_va, Ordering::Release);
                    newly_built_null_tlas = null_va;
                }
                *guard = Some(rt);
            }
        }
        guard.as_mut().map(f)
    };
    // Publish permanent empty 0-instance PC TLAS to bank slot 0 and Zone 0+1 RTAS SRVs OUTSIDE locks!
    if newly_built_null_tlas != 0 {
        bump_tlas_view_epoch();
        crate::descriptor::host::update_rtas_bank_slot(0, newly_built_null_tlas);
        crate::descriptor::host::refresh_rtas_views(0, 0);
    }
    out
}

/// Global 64 KiB-page readability cache for the `!safecopy::on()` fallback path,
/// invalidated automatically whenever `(shadow::buffers_changed(), watch::remap_epoch())` advances.
#[cfg(windows)]
static READABLE_PAGE_CACHE: OnceLock<Mutex<ReadablePageCache>> = OnceLock::new();

/// Safely reads one little-endian `u32` from title memory without calling `VirtualQuery`.
#[cfg(windows)]
#[inline]
fn read_title_u32_safe(va: u64) -> Option<u32> {
    if va == 0 {
        return None;
    }
    let mut bytes = [0u8; 4];
    if crate::host::read_into(va as *const u8, &mut bytes) {
        Some(u32::from_le_bytes(bytes))
    } else {
        None
    }
}

/// Safely reads `[va, va + bytes)` from title memory and hashes its raw
/// `D3D12_RAYTRACING_INSTANCE_DESC[]` bytes for TLAS skip detection.
///
/// - When `crate::safecopy::on()` is enabled (default), reads directly via VEH-protected
///   `host::read_into` into a reusable thread-local scratch buffer: **0 `VirtualQuery` kernel
///   syscalls** (eliminating `ntoskrnl.exe!MiGetPageProtection` / `MiQueryAddressState` PTE walks)
///   and 100% fault-safe even under concurrent `VirtualFree`.
/// - When `VICTORY_SAFE_COPY=0`, gates `VirtualQuery` through [`READABLE_PAGE_CACHE`] (64 KiB
///   page granularity, invalidated on `(buffers_changed, remap_epoch)`) so `VirtualQuery` runs at
///   most once per new 64 KiB page/region per epoch, then reads via `host::read_into`.
#[cfg(windows)]
fn read_and_hash_tlas_instances(va: u64, bytes: u64) -> Option<u64> {
    if va == 0 || bytes == 0 || bytes > (32 << 20) || va.checked_add(bytes).is_none() {
        return None;
    }
    let len = bytes as usize;

    if !crate::safecopy::on() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
            PAGE_WRITECOPY, VirtualQuery,
        };
        const READABLE: u32 = PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY;
        let epoch = (crate::shadow::buffers_changed(), crate::watch::remap_epoch());
        let cache_lock = READABLE_PAGE_CACHE.get_or_init(|| Mutex::new(ReadablePageCache::new()));
        let readable = {
            let mut cache = cache_lock.lock().unwrap_or_else(|e| e.into_inner());
            cache.verify_range_with(va, bytes, epoch, |cur| {
                HOOK_COUNTS[15].fetch_add(1, Ordering::Relaxed);
                let mut mbi = MEMORY_BASIC_INFORMATION::default();
                // SAFETY: plain VirtualQuery over caller-validated range on cache miss.
                let got = unsafe {
                    VirtualQuery(
                        cur as *const std::ffi::c_void,
                        &mut mbi,
                        size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if got == 0
                    || mbi.State != MEM_COMMIT
                    || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0
                    || (mbi.Protect & READABLE) == 0
                {
                    return None;
                }
                let r_lo = mbi.BaseAddress as u64;
                let r_hi = r_lo.checked_add(mbi.RegionSize as u64)?;
                (r_hi > cur).then_some((r_lo, r_hi))
            })
        };
        if !readable {
            return None;
        }
    }

    thread_local! {
        static TLAS_HASH_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    TLAS_HASH_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0);
        }
        let ok = crate::host::read_into(va as *const u8, &mut buf[..len]);
        let out = ok.then(|| hash_tlas_instance_bytes(&buf[..len]));
        if buf.capacity() > (1 << 20) && len <= (512 << 10) {
            buf.truncate(512 << 10);
            buf.shrink_to_fit();
        }
        out
    })
}

#[cfg(windows)]
#[inline]
fn push_q3_pin_dedup(pins: &mut Vec<ID3D12Resource>, buf: &ID3D12Resource) {
    if pins.last().is_none_or(|p| p.as_raw() != buf.as_raw()) {
        pins.push(buf.clone());
    }
}

#[cfg(windows)]
fn resolve_geom_for_host(
    hl: &crate::host::HostList,
    raw: &RawGeometryDesc,
    heap_id: u64,
    last_srv_slot: &mut (u64, u32),
    owned_pins: &mut OwnedShadowPins,
    mut q3_pins: Option<&mut Vec<ID3D12Resource>>,
    intra_list_gpu_dep: &mut bool,
) -> ResolvedGeomInput {
    if raw.geom_type != 0 {
        let aabb_va = raw.aabb_start();
        let aabb_bytes = raw
            .aabb_count()
            .saturating_mul(raw.aabb_stride().max(24))
            .clamp(24, MAX_RT_GEOM_BUFFER_BYTES);
        let (aabb_buf_gpuva, aabb_byte_off) = if aabb_va != 0 && raw.aabb_count() > 0 {
            if let Some(sh) = crate::shadow::find(aabb_va, aabb_bytes) {
                sh.refresh(hl, aabb_va, aabb_bytes);
                hl.keep(&sh.buffer);
                if !*intra_list_gpu_dep
                    && hl.has_gpu_write_overlapping(
                        std::sync::Arc::as_ptr(&sh) as usize,
                        aabb_va as usize,
                        aabb_bytes as usize,
                    )
                {
                    *intra_list_gpu_dep = true;
                }
                if !*intra_list_gpu_dep
                    && let Some(pins) = q3_pins.as_deref_mut()
                {
                    push_q3_pin_dedup(pins, &sh.buffer);
                }
                (sh.buffer_gpu(), sh.offset(aabb_va) as u32)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        return ResolvedGeomInput {
            raw: *raw,
            vb_buf_gpuva: aabb_buf_gpuva,
            vb_byte_off: aabb_byte_off,
            vb_buf_bytes: 0,
            vb_host_slot: 0,
            ib_buf_gpuva: 0,
            ib_byte_off: 0,
            ib_buf_bytes: 0,
            ib_host_slot: 0,
            transform_gpuva: 0,
        };
    }
    let canon = canonicalize_geometry_desc(raw);
    let (vb_buf_gpuva, vb_byte_off, vb_buf_bytes, vb_host_slot) =
        if raw.vertex_buffer != 0 && raw.vertex_count() > 0 {
            let vb_bytes = u64::from(raw.vertex_count())
                .saturating_mul(canon.clean_vertex_stride.max(12))
                .clamp(64, MAX_RT_GEOM_BUFFER_BYTES);
            let query_va = if canon.orig_vertex_format == dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED {
                raw.vertex_buffer.saturating_sub(32)
            } else {
                raw.vertex_buffer
            };
            let query_len = if query_va < raw.vertex_buffer {
                vb_bytes.saturating_add(32).min(MAX_RT_GEOM_BUFFER_BYTES)
            } else {
                vb_bytes
            };
            if let Some(sh) = crate::shadow::find(query_va, query_len)
                .or_else(|| crate::shadow::find(raw.vertex_buffer, vb_bytes))
            {
                let eff_va = query_va.max(sh.span().0);
                sh.refresh(hl, eff_va, query_len);
                hl.keep(&sh.buffer);
                if !*intra_list_gpu_dep
                    && hl.has_gpu_write_overlapping(
                        std::sync::Arc::as_ptr(&sh) as usize,
                        eff_va as usize,
                        query_len as usize,
                    )
                {
                    *intra_list_gpu_dep = true;
                }
                if !*intra_list_gpu_dep
                    && let Some(pins) = q3_pins.as_deref_mut()
                {
                    push_q3_pin_dedup(pins, &sh.buffer);
                }
                let slot = ensure_shadow_srv_slot_for_heap(&sh, heap_id, last_srv_slot, owned_pins);
                let width = sh.width().min(u64::from(u32::MAX)) as u32;
                (sh.buffer_gpu(), sh.offset(raw.vertex_buffer) as u32, width, slot)
            } else {
                (0, 0, 0, 0)
            }
        } else {
            (0, 0, 0, 0)
        };

    let (ib_buf_gpuva, ib_byte_off, ib_buf_bytes, ib_host_slot) =
        if raw.index_buffer != 0 && raw.index_count() > 0 {
            let (ib_sh, ib_bytes) = if canon.orig_index_format == dxgi_fmt::R16_TYPELESS_MESHLET {
                // Single shadow lookup up front instead of locking the global shadow table per cluster
                // header (up to 4,096x per meshlet geometry!).
                if let Some(initial_sh) = crate::shadow::find(raw.index_buffer, 16) {
                    let (span_start, span_len) = initial_sh.span();
                    let span_end = span_start.saturating_add(span_len);
                    let computed = meshlet_ib_byte_span(raw.index_count(), |off| {
                        let addr = raw.index_buffer.checked_add(off)?;
                        let in_initial = addr >= span_start && addr.saturating_add(4) <= span_end;
                        if in_initial || crate::shadow::find(addr, 4).is_some() {
                            read_title_u32_safe(addr)
                        } else {
                            None
                        }
                    });
                    let need = computed.clamp(16, MAX_RT_GEOM_BUFFER_BYTES);
                    let sh = if raw.index_buffer.saturating_add(need) <= span_end {
                        Some(initial_sh)
                    } else {
                        crate::shadow::find(raw.index_buffer, need)
                    };
                    (sh, need)
                } else {
                    (None, 0)
                }
            } else {
                let elem = if canon.orig_index_format == dxgi_fmt::R32_UINT { 4u64 } else { 2u64 };
                let need = u64::from(raw.index_count())
                    .saturating_mul(elem)
                    .clamp(16, MAX_RT_GEOM_BUFFER_BYTES);
                (crate::shadow::find(raw.index_buffer, need), need)
            };
            if let Some(sh) = ib_sh {
                sh.refresh(hl, raw.index_buffer, ib_bytes);
                hl.keep(&sh.buffer);
                if !*intra_list_gpu_dep
                    && hl.has_gpu_write_overlapping(
                        std::sync::Arc::as_ptr(&sh) as usize,
                        raw.index_buffer as usize,
                        ib_bytes as usize,
                    )
                {
                    *intra_list_gpu_dep = true;
                }
                if !*intra_list_gpu_dep
                    && let Some(pins) = q3_pins.as_deref_mut()
                {
                    push_q3_pin_dedup(pins, &sh.buffer);
                }
                let slot = ensure_shadow_srv_slot_for_heap(&sh, heap_id, last_srv_slot, owned_pins);
                let width = sh.width().min(u64::from(u32::MAX)) as u32;
                (sh.buffer_gpu(), sh.offset(raw.index_buffer) as u32, width, slot)
            } else {
                (0, 0, 0, 0)
            }
        } else {
            (0, 0, 0, 0)
        };

    let transform_gpuva = if raw.f0 != 0 {
        if let Some(sh) = crate::shadow::find(raw.f0, 48) {
            sh.refresh(hl, raw.f0, 48);
            hl.keep(&sh.buffer);
            if !*intra_list_gpu_dep
                && hl.has_gpu_write_overlapping(
                    std::sync::Arc::as_ptr(&sh) as usize,
                    raw.f0 as usize,
                    48,
                )
            {
                *intra_list_gpu_dep = true;
            }
            if !*intra_list_gpu_dep
                && let Some(pins) = q3_pins.as_deref_mut()
            {
                push_q3_pin_dedup(pins, &sh.buffer);
            }
            sh.gpu(raw.f0)
        } else {
            0
        }
    } else {
        0
    };

    ResolvedGeomInput {
        raw: *raw,
        vb_buf_gpuva,
        vb_byte_off,
        vb_buf_bytes,
        vb_host_slot,
        ib_buf_gpuva,
        ib_byte_off,
        ib_buf_bytes,
        ib_host_slot,
        transform_gpuva,
    }
}

/// Stack-backed geometry resolution buffer (zero heap allocation for `<= 8` geometries per BLAS).
#[cfg(windows)]
enum ResolvedGeomsBuf {
    Inline([ResolvedGeomInput; 8], usize),
    Heap(Vec<ResolvedGeomInput>),
}

#[cfg(windows)]
impl ResolvedGeomsBuf {
    #[inline]
    fn as_slice(&self) -> &[ResolvedGeomInput] {
        match self {
            Self::Inline(arr, len) => &arr[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Executes a `BUILD_RTAS` / `REHYDRATE_RTAS` command on an open `HostList` (called from `list/thin.rs`
/// translation workers in submission order or directly when `VICTORY_THIN=0`).
#[cfg(windows)]
pub(crate) fn execute_build_rtas(
    hl: &crate::host::HostList,
    hdr: &EncodedRtasBuildHeader,
    geoms: &[RawGeometryDesc],
    rehydrate: bool,
) {
    let mode = rt_mode();
    if !mode.uses_dxr() || hdr.dest_va == 0 {
        return;
    }

    if hdr.kind == 1 {
        // Empty BLAS -> immediate null PC GPUVA (`0`), safely retiring any prior slice/geom range.
        if hdr.num_descs == 0 || geoms.is_empty() {
            let mut flight = hl.take_rtas_flight().unwrap_or_default();
            let handled = with_runtime(|rt| {
                let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
                let (_, live_tlas) = reg.counts();
                if let Some((old_entry, old_slice)) = reg.remove_deferred(hdr.dest_va) {
                    let prev_geom = (old_entry.geom_base != 0 && old_entry.geom_count != 0)
                        .then_some((old_entry.geom_base, old_entry.geom_count));
                    if let Some(s) = old_slice {
                        flight.retired_slices.push((s, true, live_tlas, prev_geom));
                    } else if let Some((gb, gc)) = prev_geom {
                        reg.free_geom_range(gb, gc);
                    }
                }
                reg.insert(hdr.dest_va, 0, 0, true, 0, false);
                let _ = rt;
            })
            .is_some();
            if !handled {
                let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.insert(hdr.dest_va, 0, 0, true, 0, false);
            }
            if !flight.is_empty() {
                hl.append_rtas_flight(flight);
            }
            drain_pending_srv_releases();
            HOOK_COUNTS[6].fetch_add(1, Ordering::Relaxed);
            return;
        }

        let cur_frame = crate::frame::current();
        let blas_cap = max_blas_per_frame();

        // Fast-path: if the burst governor already hit its cap on `cur_frame`, defer immediately
        // BEFORE running `resolve_geom_for_host` / `shadow::find` / `sh.refresh`!
        if GOVERNOR_FULL_FRAME.load(Ordering::Relaxed) == cur_frame {
            let deferred_now = with_runtime(|rt| {
                if rt.governor_frame == cur_frame && rt.governor_blas_this_frame >= blas_cap {
                    if rt.deferred_blas.len() < MAX_DEFERRED_BLAS {
                        rt.deferred_blas.push_back(DeferredBlas {
                            hdr: *hdr,
                            geoms: geoms.to_vec(),
                            rehydrate,
                        });
                        DEFERRED_BLAS_COUNT.store(rt.deferred_blas.len(), Ordering::Relaxed);
                    }
                    HOOK_COUNTS[7].fetch_add(1, Ordering::Relaxed);
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
            if deferred_now {
                return;
            }
        }

        // Resolve resident shadows BEFORE acquiring DXR runtime lock (avoids lock-order inversion).
        // Fetch `heap_id` once per BLAS and store `<= 8` geoms inline on the stack (0 heap allocs!).
        let heap_id = crate::descriptor::with_view_heap(|h| h.id()).unwrap_or(0);
        let mut last_srv_slot = (0u64, 0u32);
        let mut owned_pins = OwnedShadowPins::new();
        let use_q3_pins = rt_async_q_enabled();
        let mut q3_pins = if use_q3_pins {
            Vec::with_capacity(geoms.len().min(16) * 2)
        } else {
            Vec::new()
        };
        let mut intra_list_gpu_dep = false;
        let resolved = if geoms.len() <= 8 {
            let mut arr = [ResolvedGeomInput::default(); 8];
            for (dst, g) in arr.iter_mut().zip(geoms.iter()) {
                *dst = resolve_geom_for_host(
                    hl,
                    g,
                    heap_id,
                    &mut last_srv_slot,
                    &mut owned_pins,
                    if use_q3_pins {
                        Some(&mut q3_pins)
                    } else {
                        None
                    },
                    &mut intra_list_gpu_dep,
                );
            }
            ResolvedGeomsBuf::Inline(arr, geoms.len())
        } else {
            let mut v = Vec::with_capacity(geoms.len());
            for g in geoms {
                v.push(resolve_geom_for_host(
                    hl,
                    g,
                    heap_id,
                    &mut last_srv_slot,
                    &mut owned_pins,
                    if use_q3_pins {
                        Some(&mut q3_pins)
                    } else {
                        None
                    },
                    &mut intra_list_gpu_dep,
                ));
            }
            ResolvedGeomsBuf::Heap(v)
        };
        let allow_q3 = !intra_list_gpu_dep;

        hl.list.flush_barriers();
        hl.note_light_marker("rtas:build_blas");
        let raw_list = hl.list.raw();
        let compact_cap = max_compacts_per_frame();

        // Take any existing flight on `hl` so multiple BLAS builds in one `HostList` share ONE open `Q[3]` list!
        let mut flight = hl.take_rtas_flight().unwrap_or_default();
        let clobbered = with_runtime(|rt| {
            let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
            // Reset burst & compaction governors on frame boundary.
            if rt.governor_frame != cur_frame {
                rt.governor_frame = cur_frame;
                rt.governor_blas_this_frame = 0;
                rt.governor_compacts_this_frame = 0;
            }
            // Drain ready compaction readbacks strictly within the per-frame RT-30 cap,
            // disabled when `VICTORY_RT_COMPACT=0`.
            let compact_room = compact_cap.saturating_sub(rt.governor_compacts_this_frame) as usize;
            if compact_room > 0 {
                let done = rt.drain_compactions_with_flight(
                    &mut reg,
                    mode,
                    raw_list,
                    compact_room,
                    Some(&mut flight),
                );
                rt.governor_compacts_this_frame =
                    rt.governor_compacts_this_frame.saturating_add(done as u32);
            }

            // Burst Governor: cap heavy BLAS builds per frame (`VICTORY_RT_MAX_BLAS_PER_FRAME`).
            if rt.governor_blas_this_frame >= blas_cap {
                GOVERNOR_FULL_FRAME.store(cur_frame, Ordering::Relaxed);
                if rt.deferred_blas.len() < MAX_DEFERRED_BLAS {
                    rt.deferred_blas.push_back(DeferredBlas {
                        hdr: *hdr,
                        geoms: geoms.to_vec(),
                        rehydrate,
                    });
                    DEFERRED_BLAS_COUNT.store(rt.deferred_blas.len(), Ordering::Relaxed);
                }
                HOOK_COUNTS[7].fetch_add(1, Ordering::Relaxed);
                return false;
            }
            rt.governor_blas_this_frame += 1;
            if rt.governor_blas_this_frame >= blas_cap {
                GOVERNOR_FULL_FRAME.store(cur_frame, Ordering::Relaxed);
            }
            let emit_compact = !rehydrate && rt_compact_enabled();
            if allow_q3 && rt.has_async_q() && !q3_pins.is_empty() {
                flight.q3_kept_resources.extend(q3_pins.drain(..));
            }
            let (entry_opt, did_dispatch) = rt.build_blas_resolved_with_flight_ex(
                &mut reg,
                mode,
                raw_list,
                hdr.dest_va,
                resolved.as_slice(),
                emit_compact,
                Some(&mut flight),
                allow_q3,
            );
            // Transfer pin ownership while `reg` is still locked so `free_geom_range` cannot race ahead.
            if let Some(entry) = entry_opt
                && entry.geom_base != 0
            {
                attach_geom_pins(entry.geom_base, owned_pins.take_keys());
            }
            did_dispatch
        })
        .unwrap_or(false);

        // Drop any unattached pins (deferred/early-bail) and drain any pending releases outside RTAS locks.
        drop(owned_pins);
        drain_pending_srv_releases();

        for tb in flight.temp_bufs.drain(..) {
            hl.keep(&tb);
        }
        if !flight.is_empty() {
            hl.append_rtas_flight(flight);
        }

        if clobbered {
            hl.mark_clobbered();
        }
    } else if hdr.kind == 0 {
        // TLAS build: never throttled by BLAS burst governor; also drains deferred BLASes if budget remains.
        let cur_frame = crate::frame::current();
        let tlas_stride = rt_tlas_stride();

        // Fast-path staggered secondary-TLAS throttling: skip BEFORE shadow lookup / refresh / VirtualQuery /
        // hash / GPU build when an already-live secondary TLAS is off-stride on `cur_frame`!
        if tlas_stride > 1 && hdr.instance_descs_va != 0 && hdr.num_descs > 0 {
            let staggered_skip = with_runtime(|rt| {
                let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
                let bank = rtas_bank().read().unwrap_or_else(|e| e.into_inner());
                rt.try_stagger_skip_tlas(
                    &mut reg,
                    &bank,
                    hdr.dest_va,
                    hdr.num_descs,
                    cur_frame,
                    tlas_stride,
                )
                .is_some()
            })
            .unwrap_or(false);
            if staggered_skip {
                return;
            }
        }

        let skip_enabled = rt_tlas_skip_enabled();
        let (src_inst_gpuva, safe_inst_count, inst_hash) = if hdr.instance_descs_va != 0 && hdr.num_descs > 0 {
            let bytes = u64::from(hdr.num_descs).saturating_mul(64);
            if let Some(sh) = crate::shadow::find(hdr.instance_descs_va, bytes) {
                sh.refresh(hl, hdr.instance_descs_va, bytes);
                hl.keep(&sh.buffer);
                let avail_bytes = sh.width().saturating_sub(sh.offset(hdr.instance_descs_va));
                let clamped = hdr.num_descs.min((avail_bytes / 64) as u32);
                let clamped_bytes = u64::from(clamped).saturating_mul(64);
                let hash = if skip_enabled && clamped > 0 {
                    let sh_ptr = std::sync::Arc::as_ptr(&sh) as usize;
                    let va_usize = hdr.instance_descs_va as usize;
                    let end_usize = va_usize.saturating_add(clamped_bytes as usize);
                    let in_span = sh.offset_in(hdr.instance_descs_va).is_some()
                        && hdr.instance_descs_va.saturating_add(clamped_bytes)
                            <= sh.span().0.saturating_add(sh.span().1);
                    let gpu_written = sh.writes_pending_in(va_usize, end_usize)
                        || hl.has_gpu_write_overlapping(sh_ptr, va_usize, clamped_bytes as usize)
                        || crate::host::shadow_has_wc_gpu_write(sh_ptr);
                    if !in_span {
                        TLAS_SKIP_REJECTS[2].fetch_add(1, Ordering::Relaxed);
                        None
                    } else if gpu_written {
                        TLAS_SKIP_REJECTS[1].fetch_add(1, Ordering::Relaxed);
                        None
                    } else {
                        let h = read_and_hash_tlas_instances(hdr.instance_descs_va, clamped_bytes);
                        if h.is_none() {
                            TLAS_SKIP_REJECTS[2].fetch_add(1, Ordering::Relaxed);
                        }
                        h
                    }
                } else {
                    None
                };
                (sh.gpu(hdr.instance_descs_va), clamped, hash)
            } else {
                (0, 0, None)
            }
        } else {
            (0, 0, None)
        };

        // Drain up to 4 deferred BLAS builds before TLAS if frame governor has budget left
        // (skip extra DXR_RUNTIME lock completely when `DEFERRED_BLAS_COUNT == 0`!).
        let blas_cap = max_blas_per_frame();
        let compact_cap = max_compacts_per_frame();
        if DEFERRED_BLAS_COUNT.load(Ordering::Relaxed) > 0 {
            let deferred_batch: Vec<DeferredBlas> = with_runtime(|rt| {
                if rt.governor_frame != cur_frame {
                    rt.governor_frame = cur_frame;
                    rt.governor_blas_this_frame = 0;
                    rt.governor_compacts_this_frame = 0;
                }
                let room = blas_cap.saturating_sub(rt.governor_blas_this_frame).min(4) as usize;
                let mut batch = Vec::with_capacity(room);
                for _ in 0..room {
                    if let Some(item) = rt.deferred_blas.pop_front() {
                        batch.push(item);
                    } else {
                        break;
                    }
                }
                DEFERRED_BLAS_COUNT.store(rt.deferred_blas.len(), Ordering::Relaxed);
                batch
            })
            .unwrap_or_default();

            for item in deferred_batch {
                execute_build_rtas(hl, &item.hdr, &item.geoms, item.rehydrate);
            }
        }

        hl.list.flush_barriers();
        hl.note_light_marker("rtas:build_tlas");
        let raw_list = hl.list.raw();

        let mut flight = hl.take_rtas_flight().unwrap_or_default();
        let tlas_update: Option<(u32, u64, bool)> = with_runtime(|rt| {
            let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
            let mut bank = rtas_bank().write().unwrap_or_else(|e| e.into_inner());
            if rt.governor_frame != cur_frame {
                rt.governor_frame = cur_frame;
                rt.governor_blas_this_frame = 0;
                rt.governor_compacts_this_frame = 0;
            }
            let compact_room = compact_cap.saturating_sub(rt.governor_compacts_this_frame) as usize;
            if compact_room > 0 {
                let done = rt.drain_compactions_with_flight(
                    &mut reg,
                    mode,
                    raw_list,
                    compact_room,
                    Some(&mut flight),
                );
                rt.governor_compacts_this_frame =
                    rt.governor_compacts_this_frame.saturating_add(done as u32);
            }
            rt.build_tlas_resolved_with_flight_ex(
                &mut reg,
                &mut bank,
                mode,
                raw_list,
                hdr.dest_va,
                src_inst_gpuva,
                safe_inst_count,
                inst_hash,
                skip_enabled,
                1, // stagger already evaluated before shadow refresh
                cur_frame,
                Some(&mut flight),
            )
            .map(|(entry, slot, skipped)| (slot, entry.pc_gpuva, skipped))
        })
        .flatten();

        for tb in flight.temp_bufs.drain(..) {
            hl.keep(&tb);
        }
        if !flight.is_empty() {
            hl.append_rtas_flight(flight);
        }

        let was_skipped = tlas_update.is_some_and(|(_, _, skipped)| skipped);
        // Mark clobbered ONLY when TLAS_PATCH_HLSL actually ran (not when TLAS rebuild was skipped!).
        if !was_skipped && safe_inst_count > 0 && src_inst_gpuva != 0 {
            hl.mark_clobbered();
        }

        // Publish fresh non-aliasing rotating `bank_slot` OUTSIDE locks (no-op when skipped, since
        // the existing live bank slot & GPUVA remain intact!).
        if let Some((bank_slot, pc_tlas_gpuva, skipped)) = tlas_update {
            if !skipped && bank_slot != 0 {
                crate::descriptor::host::update_rtas_bank_slot(bank_slot, pc_tlas_gpuva);
            }
        }
    }
}

/// Executes a `COPY_RTAS` command on an open `HostList`.
#[cfg(windows)]
pub(crate) fn execute_copy_rtas(hl: &crate::host::HostList, dest_va: u64, src_va: u64, copy_mode: u32) {
    let mode = rt_mode();
    if !mode.uses_dxr() || dest_va == 0 {
        return;
    }
    hl.list.flush_barriers();
    hl.note_light_marker("rtas:copy_as");
    let raw_list = hl.list.raw();
    let mut flight = hl.take_rtas_flight().unwrap_or_default();
    let _ = with_runtime(|rt| {
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        rt.copy_as_on_list_with_flight(
            &mut reg,
            mode,
            raw_list,
            dest_va,
            src_va,
            copy_mode,
            Some(&mut flight),
        )
    });
    for tb in flight.temp_bufs.drain(..) {
        hl.keep(&tb);
    }
    if !flight.is_empty() {
        hl.append_rtas_flight(flight);
    }
}

/// Merges `other` into `self` when a single `HostList` executes multiple RTAS operations.
#[cfg(windows)]
impl ListRtasFlight {
    pub(crate) fn extend(&mut self, mut other: ListRtasFlight) {
        self.unpack_ids.extend(other.unpack_ids.drain(..));
        self.scratch_ids.extend(other.scratch_ids.drain(..));
        self.geom_upload_ids.extend(other.geom_upload_ids.drain(..));
        self.tlas_hash_ids.extend(other.tlas_hash_ids.drain(..));
        self.pending_compacts.extend(other.pending_compacts.drain(..));
        self.pending_compact_copies
            .extend(other.pending_compact_copies.drain(..));
        self.pending_blas_ready
            .extend(other.pending_blas_ready.drain(..));
        self.retired_slices.extend(other.retired_slices.drain(..));
        self.tlas_builds = self.tlas_builds.saturating_add(other.tlas_builds);
        self.tlas_bank_retires
            .extend(other.tlas_bank_retires.drain(..));
        self.tlas_view_refreshes
            .extend(other.tlas_view_refreshes.drain(..));
        self.temp_bufs.extend(other.temp_bufs.drain(..));
        self.q3_cmds.extend(other.q3_cmds.drain(..));
        self.q3_has_blas_build |= other.q3_has_blas_build;
        self.q3_unpack_ids.extend(other.q3_unpack_ids.drain(..));
        self.q3_scratch_ids.extend(other.q3_scratch_ids.drain(..));
        self.q3_pending_compacts
            .extend(other.q3_pending_compacts.drain(..));
        self.q3_pending_compact_copies
            .extend(other.q3_pending_compact_copies.drain(..));
        self.q3_pending_blas_ready
            .extend(other.q3_pending_blas_ready.drain(..));
        self.q3_kept_resources
            .extend(other.q3_kept_resources.drain(..));
        self.needs_q3_wait |= other.needs_q3_wait;
        self.wait_q3_fence = self.wait_q3_fence.max(other.wait_q3_fence);
    }
}

/// Submits a batch of `Q[3]` compute lists belonging to `flights` in `host.rs::submit_with`,
/// optionally issuing a GPU-side `q3.Wait(q0_fence, q0_val)` first.
/// Strictly O(1) no-op returning `0` when `VICTORY_RT_MODE != hw` or `VICTORY_RT_ASYNC_Q=0`.
#[cfg(windows)]
pub(crate) fn submit_q3_flights(
    flights: &mut [(usize, ListRtasFlight)],
    wait_q0: Option<(&ID3D12Fence, u64)>,
) -> u64 {
    if !rt_async_q_enabled() || flights.is_empty() {
        return 0;
    }
    let cur_frame = crate::frame::current();
    if let Ok(mut guard) = DXR_RUNTIME.lock()
        && let Some(rt) = guard.as_mut()
    {
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        let mut refs: Vec<&mut ListRtasFlight> = flights.iter_mut().map(|(_, f)| f).collect();
        return rt.submit_q3_flights_inner(&mut reg, &mut refs, wait_q0, cur_frame);
    }
    0
}

/// Issues a non-blocking GPU-side `q0.Wait(&q3_fence, target_q3)` before `Q[0]` runs TLAS/RayQuery
/// work that depends on `Q[3]` BLAS/compaction work. Strictly O(1) no-op in RT-OFF or `ASYNC_Q=0`.
#[cfg(windows)]
pub(crate) fn wait_q3_on_queue(q0: &ID3D12CommandQueue, target_q3: u64) {
    if !rt_async_q_enabled() {
        return;
    }
    if let Ok(mut guard) = DXR_RUNTIME.lock()
        && let Some(rt) = guard.as_mut()
    {
        let _ = rt.wait_q3_on_queue_inner(q0, target_q3);
    }
}

/// CPU-waits for `Q[3]` idle ONLY for synchronous `VICTORY_LATE_WAIT=0` submissions.
#[cfg(windows)]
pub(crate) fn wait_q3_cpu_idle() {
    if !rt_async_q_enabled() {
        return;
    }
    if let Ok(guard) = DXR_RUNTIME.lock()
        && let Some(rt) = guard.as_ref()
    {
        rt.wait_q3_cpu_idle_inner();
    }
}

/// Called from `host.rs::submit_with` after `queue.Signal(&fence, fence_value)` with ONLY the
/// per-`HostList` RTAS flights belonging to the submitted `runs`.
/// Strictly O(1) no-op when `RtMode::Off`.
#[cfg(windows)]
pub(crate) fn commit_flights(flights: Vec<ListRtasFlight>, fence_value: u64) {
    if !rt_mode().uses_dxr() || flights.is_empty() {
        return;
    }
    let cur_frame = crate::frame::current();
    if let Ok(mut guard) = DXR_RUNTIME.lock()
        && let Some(rt) = guard.as_mut()
        && let Ok(mut bank) = rtas_bank().write()
    {
        rt.commit_list_flights_at(flights, &mut bank, fence_value, cur_frame);
    }
}

/// Called from `HostList::reset()` / `Drop` if a speculative/unsubmitted `HostList` still held
/// uncommitted RTAS ring/postbuild/compaction state. Strictly O(1) no-op when `RtMode::Off`.
#[cfg(windows)]
pub(crate) fn cancel_flight(flight: ListRtasFlight) {
    if !rt_mode().uses_dxr() || flight.is_empty() {
        return;
    }
    if let Ok(mut guard) = DXR_RUNTIME.lock()
        && let Some(rt) = guard.as_mut()
    {
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        let mut bank = rtas_bank().write().unwrap_or_else(|e| e.into_inner());
        rt.cancel_list_flight(flight, &mut reg, &mut bank);
    }
    drain_pending_srv_releases();
}

/// Called from `host.rs::land()` once GPU submissions up to `completed_fence` have finished.
/// Strictly O(1) no-op when `RtMode::Off`.
#[cfg(windows)]
pub(crate) fn reclaim(completed_fence: u64) {
    if !rt_mode().uses_dxr() || completed_fence == u64::MAX {
        return;
    }
    if let Ok(mut bank) = rtas_bank().write() {
        bank.reclaim(completed_fence);
    }
    let cur_frame = crate::frame::current();
    let refreshes = if let Ok(mut guard) = DXR_RUNTIME.lock()
        && let Some(rt) = guard.as_mut()
    {
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        let (_, _, refreshes) = rt.reclaim_full(&mut reg, completed_fence, cur_frame);
        refreshes
    } else {
        Vec::new()
    };
    drain_pending_srv_releases();
    if !refreshes.is_empty() {
        bump_tlas_view_epoch();
    }
    for (title_tlas_va, pc_tlas_gpuva) in refreshes {
        crate::descriptor::host::refresh_rtas_views(title_tlas_va, pc_tlas_gpuva);
    }
}

/// Synchronous submit completion hook called from `host.rs` when `VICTORY_LATE_WAIT=0`.
/// Strictly O(1) no-op when `RtMode::Off`.
#[cfg(windows)]
pub(crate) fn reclaim_sync(flights: Vec<ListRtasFlight>, fence_value: u64) {
    if !rt_mode().uses_dxr() {
        return;
    }
    wait_q3_cpu_idle();
    commit_flights(flights, fence_value);
    reclaim(fence_value);
}

/// Pure helper formatting whether a DRED page-fault `va` lies inside one of `ranges` `(name, base, size)`.
pub fn format_rtas_va_hit(va: u64, ranges: &[(&str, u64, u64)]) -> String {
    if va == 0 {
        return String::new();
    }
    for &(label, base, len) in ranges {
        if base != 0 && len != 0 && va >= base && va < base.saturating_add(len) {
            return format!("; in RTAS {label} (+{:#x} of {:#x})", va - base, len);
        }
    }
    String::new()
}

/// Lock-safe (`try_lock`) DRED page-fault VA lookup across all DXR 1.1 runtime buffers and sub-heap chunks.
/// Returns empty string in `RtMode::Off` or when `va` is outside RTAS buffers.
#[cfg(windows)]
pub(crate) fn near_dred_va(va: u64) -> String {
    if va == 0 || !rt_mode().uses_dxr() {
        return String::new();
    }
    if let Ok(guard) = DXR_RUNTIME.try_lock()
        && let Some(rt) = guard.as_ref()
    {
        let geom_bytes = u64::from(RT_GEOM_RECORDS_OFFSET)
            + u64::from(RT_GEOM_MAX_RECORDS) * u64::from(RT_GEOM_RECORD_BYTES);
        let postbuild_bytes = (COMPACT_RING_SLOTS * 8) as u64;
        let (q3_unpack_va, q3_scratch_va) = rt
            .async_q
            .as_ref()
            .map_or((0, 0), |q| (q.unpack_ring_gpuva, q.scratch_ring_gpuva));
        let hit = format_rtas_va_hit(
            va,
            &[
                ("unpack_ring", rt.unpack_ring_gpuva, rt.unpack_ring_alloc.capacity()),
                ("scratch_ring", rt.scratch_ring_gpuva, rt.scratch_ring_alloc.capacity()),
                ("q3_unpack_ring", q3_unpack_va, Q3_UNPACK_RING_BYTES),
                ("q3_scratch_ring", q3_scratch_va, Q3_SCRATCH_RING_BYTES),
                ("geom_table_t252", rt.geom_table_gpuva, geom_bytes),
                ("tlas_hash_upload", rt.tlas_hash_upload_gpuva, TLAS_HASH_UPLOAD_RING_BYTES),
                ("postbuild_uav", rt.postbuild_uav_gpuva, postbuild_bytes),
                ("null_tlas", rt.null_tlas_gpuva, AS_ALIGN),
            ],
        );
        if !hit.is_empty() {
            return hit;
        }
    }
    if let Ok(reg) = registry().try_lock()
        && let Some((chunk_idx, off, cap)) = reg.find_subheap_va(va)
    {
        return format!("; in RTAS subheap_chunk_{chunk_idx} (+{off:#x} of {cap:#x})");
    }
    String::new()
}

/// FXC `cs_5_1` geometry unpack shader (ZERO `groupshared`, ZERO `GroupMemoryBarrierWithGroupSync()`).
///
/// Entry points:
/// - `unpack_vertices`: decodes Rockstar's `vfmt=16` (`VB-0x20` 32B quantizer header + 64-bit `(24,24,16)`
///   positions with `axisPerm` swizzle, exact 0.0-ULP parity with `LoadTriangles.dxil:260-311`) and the
///   7 Xbox-only UNORM/SNORM formats (`11, 24, 28, 31, 35, 49, 51`) into tightly-packed `R32G32B32_FLOAT`.
/// - `unpack_indices`: decodes Rockstar's `ifmt=53` (`R16_TYPELESS`) meshlet-compressed index buffers
///   (and flat `R16_UINT` / non-indexed triangles) into flat `R16_UINT`, applying the Xbox `bit15`
///   winding swap (`i0 <-> i2`) with 2 triangles per thread so every `RWByteAddressBuffer` store is
///   4-byte aligned and race-free.
pub const RTAS_UNPACK_HLSL: &str = r#"
#define UNPACK_RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0)"

cbuffer UnpackParams : register(b0) {
    uint count;            // vertex_count (unpack_vertices) or tri_count (unpack_indices)
    uint format_or_mode;   // DXGI_FORMAT (unpack_vertices) or 0=meshlet53 / 1=u16 / 2=non-indexed / 3=u32
    uint stride_or_flags;  // clean vertex stride (unpack_vertices) or flags bit0=bit15 winding swap
    uint src_offset;       // byte offset in src_buf (for vfmt=16, 32B quantizer header is at src_offset - 32)
    uint dst_offset;       // byte offset in dst_buf
    uint src_buf_bytes;    // exact byte size of src_buf (0 = unchecked legacy caller)
    uint max_vertex_count; // vertex_count bound for unpack_indices (0 = unchecked legacy caller)
    uint pad2;
};

ByteAddressBuffer src_buf : register(t0);
RWByteAddressBuffer dst_buf : register(u0);

float decode_snorm8(uint b) {
    int s = asint((b & 0xFFu) << 24u) >> 24;
    return max((float)s / 127.0f, -1.0f);
}

float sanitize_finite(float v) {
    return ((asuint(v) & 0x7F800000u) == 0x7F800000u) ? 0.0f : v;
}

bool src_in_bounds(uint byte_addr, uint need_bytes) {
    if (src_buf_bytes == 0u) {
        return true;
    }
    return (byte_addr <= src_buf_bytes) && (need_bytes <= (src_buf_bytes - byte_addr));
}

uint load_u16(uint byte_addr) {
    if (!src_in_bounds(byte_addr, 2u)) {
        return 0u;
    }
    uint dw = src_buf.Load(byte_addr & ~3u);
    return ((byte_addr & 2u) != 0u) ? (dw >> 16u) : (dw & 0xFFFFu);
}

[RootSignature(UNPACK_RS)]
[numthreads(64, 1, 1)]
void unpack_vertices(uint3 dtid : SV_DispatchThreadID) {
    uint vid = dtid.x;
    if (vid >= count) {
        return;
    }

    uint addr = src_offset + vid * stride_or_flags;
    float3 pos = float3(0.0f, 0.0f, 0.0f);

    if (format_or_mode == 16u) {
        // Rockstar custom 64-bit quantized vertex format + 32B header at VB - 0x20.
        if (src_offset >= 32u && src_in_bounds(src_offset - 32u, 28u) && src_in_bounds(addr, 8u)) {
            uint hdr_off = src_offset - 32u;
            uint4 h0 = src_buf.Load4(hdr_off);
            uint3 h1 = src_buf.Load3(hdr_off + 16u);
            float3 origin = asfloat(h0.xyz);
            uint axis_perm = h0.w;
            float3 scale = asfloat(h1.xyz);

            uint2 v = src_buf.Load2(addr);
            uint qx = (v.x >> 8u) & 0x00FFFFFFu;
            uint qy = (v.x & 0xFFu) | ((v.y & 0xFFFFu) << 8u);
            uint qz = (v.y >> 16u) & 0xFFFFu;

            precise float sx = scale.x * (float)qx;
            precise float sy = scale.y * (float)qy;
            precise float sz = scale.z * (float)qz;
            precise float px = origin.x + sx;
            precise float py = origin.y + sy;
            precise float pz = origin.z + sz;

            if (axis_perm == 0u) {
                pos = float3(pz, py, px);
            } else if (axis_perm == 1u) {
                pos = float3(py, pz, px);
            } else {
                pos = float3(px, py, pz);
            }
        }
    } else if (format_or_mode == 11u) {
        // DXGI_FORMAT_R16G16B16A16_UNORM
        if (src_in_bounds(addr, 8u)) {
            uint2 w = src_buf.Load2(addr);
            pos = float3(
                (float)(w.x & 0xFFFFu) / 65535.0f,
                (float)((w.x >> 16u) & 0xFFFFu) / 65535.0f,
                (float)(w.y & 0xFFFFu) / 65535.0f
            );
        }
    } else if (format_or_mode == 24u) {
        // DXGI_FORMAT_R10G10B10A2_UNORM
        if (src_in_bounds(addr, 4u)) {
            uint w = src_buf.Load(addr);
            pos = float3(
                (float)(w & 0x3FFu) / 1023.0f,
                (float)((w >> 10u) & 0x3FFu) / 1023.0f,
                (float)((w >> 20u) & 0x3FFu) / 1023.0f
            );
        }
    } else if (format_or_mode == 28u) {
        // DXGI_FORMAT_R8G8B8A8_UNORM
        if (src_in_bounds(addr, 4u)) {
            uint w = src_buf.Load(addr);
            pos = float3(
                (float)(w & 0xFFu) / 255.0f,
                (float)((w >> 8u) & 0xFFu) / 255.0f,
                (float)((w >> 16u) & 0xFFu) / 255.0f
            );
        }
    } else if (format_or_mode == 31u) {
        // DXGI_FORMAT_R8G8B8A8_SNORM
        if (src_in_bounds(addr, 4u)) {
            uint w = src_buf.Load(addr);
            pos = float3(
                decode_snorm8(w),
                decode_snorm8(w >> 8u),
                decode_snorm8(w >> 16u)
            );
        }
    } else if (format_or_mode == 35u) {
        // DXGI_FORMAT_R16G16_UNORM
        if (src_in_bounds(addr, 4u)) {
            uint w = src_buf.Load(addr);
            pos = float3(
                (float)(w & 0xFFFFu) / 65535.0f,
                (float)((w >> 16u) & 0xFFFFu) / 65535.0f,
                0.0f
            );
        }
    } else if (format_or_mode == 49u) {
        // DXGI_FORMAT_R8G8_UNORM (unaligned-safe for 2-byte stride)
        if (src_in_bounds(addr, 2u)) {
            uint aligned = addr & ~3u;
            uint shift = (addr & 3u) * 8u;
            uint w = src_buf.Load(aligned);
            uint b0 = (w >> shift) & 0xFFu;
            uint b1 = (shift == 24u) ? (src_buf.Load(aligned + 4u) & 0xFFu) : ((w >> (shift + 8u)) & 0xFFu);
            pos = float3((float)b0 / 255.0f, (float)b1 / 255.0f, 0.0f);
        }
    } else if (format_or_mode == 51u) {
        // DXGI_FORMAT_R8G8_SNORM (unaligned-safe for 2-byte stride)
        if (src_in_bounds(addr, 2u)) {
            uint aligned = addr & ~3u;
            uint shift = (addr & 3u) * 8u;
            uint w = src_buf.Load(aligned);
            uint b0 = (w >> shift) & 0xFFu;
            uint b1 = (shift == 24u) ? (src_buf.Load(aligned + 4u) & 0xFFu) : ((w >> (shift + 8u)) & 0xFFu);
            pos = float3(decode_snorm8(b0), decode_snorm8(b1), 0.0f);
        }
    } else {
        // R32G32B32_FLOAT passthrough
        if (src_in_bounds(addr, 12u)) {
            pos = asfloat(src_buf.Load3(addr));
        }
    }

    pos = float3(sanitize_finite(pos.x), sanitize_finite(pos.y), sanitize_finite(pos.z));
    dst_buf.Store3(dst_offset + vid * 12u, asuint(pos));
}

uint3 decode_triangle(uint tri) {
    uint i0 = 0u;
    uint i1 = 0u;
    uint i2 = 0u;

    if (format_or_mode == 0u) {
        // Rockstar meshlet-compressed IB (IndexFormat == 53, DXGI_FORMAT_R16_TYPELESS).
        if (!src_in_bounds(src_offset, 12u)) {
            return uint3(0u, 0u, 0u);
        }
        uint2 hdr = src_buf.Load2(src_offset);
        uint num_clusters = hdr.x & 0x1FFFFu;
        uint num_tri_dwords = hdr.y;
        if (num_clusters == 0u || num_clusters > 2048u || tri >= num_tri_dwords) {
            return uint3(0u, 0u, 0u);
        }
        uint prim_base = 12u + (num_clusters << 4u);
        uint vert_table_base = prim_base + (num_tri_dwords << 2u);
        uint prim_addr = src_offset + prim_base + (tri << 2u);
        if (!src_in_bounds(prim_addr, 4u)) {
            return uint3(0u, 0u, 0u);
        }

        uint tri_word = src_buf.Load(prim_addr);
        uint cluster_id = tri_word >> 21u;
        if (cluster_id >= num_clusters) {
            return uint3(0u, 0u, 0u);
        }
        uint ch_addr = src_offset + 12u + (cluster_id << 4u);
        if (!src_in_bounds(ch_addr, 8u)) {
            return uint3(0u, 0u, 0u);
        }
        uint2 ch = src_buf.Load2(ch_addr);
        uint vert_off = ((ch.x << 2u) & 0x10000u) | (ch.y & 0xFFFFu);

        uint base_bytes = src_offset + vert_table_base + (vert_off << 1u);
        i0 = load_u16(base_bytes + ((tri_word << 1u) & 0xFEu));
        i1 = load_u16(base_bytes + ((tri_word >> 6u) & 0xFEu));
        i2 = load_u16(base_bytes + ((tri_word >> 13u) & 0xFEu));
    } else if (format_or_mode == 1u) {
        // Flat R16_UINT input (for bit15 winding swap).
        uint base_bytes = src_offset + tri * 6u;
        if (!src_in_bounds(base_bytes, 6u)) {
            return uint3(0u, 0u, 0u);
        }
        i0 = load_u16(base_bytes);
        i1 = load_u16(base_bytes + 2u);
        i2 = load_u16(base_bytes + 4u);
    } else if (format_or_mode == 3u) {
        // Flat R32_UINT input (for bit15 winding swap when vertex_count <= 65535).
        uint base_bytes = src_offset + tri * 12u;
        if (!src_in_bounds(base_bytes, 12u)) {
            return uint3(0u, 0u, 0u);
        }
        uint3 idx3 = src_buf.Load3(base_bytes);
        i0 = idx3.x;
        i1 = idx3.y;
        i2 = idx3.z;
    } else {
        // Non-indexed triangle list (for bit15 winding swap).
        i0 = tri * 3u;
        i1 = i0 + 1u;
        i2 = i0 + 2u;
    }

    if ((stride_or_flags & 1u) != 0u) {
        uint tmp = i0;
        i0 = i2;
        i2 = tmp;
    }
    if (max_vertex_count != 0u && (i0 >= max_vertex_count || i1 >= max_vertex_count || i2 >= max_vertex_count)) {
        return uint3(0u, 0u, 0u);
    }
    return uint3(i0, i1, i2);
}

[RootSignature(UNPACK_RS)]
[numthreads(64, 1, 1)]
void unpack_indices(uint3 dtid : SV_DispatchThreadID) {
    uint pair_idx = dtid.x;
    uint tri0 = pair_idx * 2u;
    if (tri0 >= count) {
        return;
    }

    uint3 t0 = decode_triangle(tri0);
    uint out_byte = dst_offset + pair_idx * 12u;
    if (tri0 + 1u < count) {
        uint3 t1 = decode_triangle(tri0 + 1u);
        uint dw0 = (t0.x & 0xFFFFu) | ((t0.y & 0xFFFFu) << 16u);
        uint dw1 = (t0.z & 0xFFFFu) | ((t1.x & 0xFFFFu) << 16u);
        uint dw2 = (t1.y & 0xFFFFu) | ((t1.z & 0xFFFFu) << 16u);
        dst_buf.Store3(out_byte, uint3(dw0, dw1, dw2));
    } else {
        uint dw0 = (t0.x & 0xFFFFu) | ((t0.y & 0xFFFFu) << 16u);
        uint dw1 = t0.z & 0xFFFFu;
        dst_buf.Store2(out_byte, uint2(dw0, dw1));
    }
}
"#;

/// FXC `cs_5_1` TLAS instance VA patcher (ZERO `groupshared`, ZERO `GroupMemoryBarrierWithGroupSync()`).
///
/// Copies bytes `0x00..0x38` of each 64-byte `D3D12_RAYTRACING_INSTANCE_DESC` bit-for-bit
/// (never touching `InstanceContributionToHitGroupIndex` at `+0x34`), translates the 40-bit
/// Xbox BLAS VA at `+0x38` into its native PC DXR BLAS GPUVA via an open-addressed 32B-slot
/// GPU hash table (writing `0` if unmapped), and writes `blas_geom_base[inst_idx]` to `u1`.
pub const TLAS_PATCH_HLSL: &str = r#"
#define TLAS_PATCH_RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"

cbuffer TlasPatchParams : register(b0) {
    uint instance_count;
    uint table_mask;
    uint max_probes;
    uint _pad;
};

ByteAddressBuffer src_instances : register(t0);
ByteAddressBuffer hash_table : register(t1);
RWByteAddressBuffer dst_instances : register(u0);
RWByteAddressBuffer dst_geom_base : register(u1);

uint hash_va(uint va_lo, uint va_hi) {
    uint key32 = (va_lo >> 8u) | (va_hi << 24u);
    uint h = (key32 ^ (key32 >> 16u)) * 0x45d9f3bu;
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    return h ^ (h >> 16u);
}

bool vec4_is_finite(uint4 v) {
    return ((v.x & 0x7F800000u) != 0x7F800000u)
        && ((v.y & 0x7F800000u) != 0x7F800000u)
        && ((v.z & 0x7F800000u) != 0x7F800000u)
        && ((v.w & 0x7F800000u) != 0x7F800000u);
}

[RootSignature(TLAS_PATCH_RS)]
[numthreads(64, 1, 1)]
void patch_instances(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= instance_count) {
        return;
    }

    uint base = idx * 64u;
    // Preserve bytes 0x00..0x38 (Transform3x4, InstanceID|Mask, InstanceContributionToHitGroupIndex|Flags),
    // stripping any Xbox-private InstanceFlags bits (bits 28..31) and rejecting NaN/Inf transforms.
    uint4 r0 = src_instances.Load4(base);
    uint4 r1 = src_instances.Load4(base + 16u);
    uint4 r2 = src_instances.Load4(base + 32u);
    uint2 r3 = src_instances.Load2(base + 48u);
    uint2 xbox_va = src_instances.Load2(base + 56u);

    bool xform_ok = vec4_is_finite(r0) && vec4_is_finite(r1) && vec4_is_finite(r2);
    // Keep 24-bit InstanceContributionToHitGroupIndex + 4 standard PC DXR InstanceFlags (bits 24..27).
    r3.y = r3.y & 0x0FFFFFFFu;

    uint2 pc_va = uint2(0u, 0u);
    uint geom_base = 0u;

    if (xform_ok && (xbox_va.x != 0u || xbox_va.y != 0u)) {
        uint slot = hash_va(xbox_va.x, xbox_va.y) & table_mask;
        uint limit = max_probes;
        for (uint p = 0u; p < limit; ++p) {
            uint entry_off = slot * 32u;
            uint2 key = hash_table.Load2(entry_off);
            if (key.x == 0u && key.y == 0u) {
                break;
            }
            if (key.x == xbox_va.x && key.y == xbox_va.y) {
                uint3 val = hash_table.Load3(entry_off + 8u);
                pc_va = val.xy;
                geom_base = val.z;
                break;
            }
            slot = (slot + 1u) & table_mask;
        }
    }

    // CRITICAL for RX 6800 GPURT: if BLAS hash missed OR transform was non-finite, zero InstanceMask
    // (bits 24..31 of r3.x) AND write pc_va = 0 so DXR cleanly skips the inactive instance!
    if (pc_va.x == 0u && pc_va.y == 0u) {
        r3.x = r3.x & 0x00FFFFFFu;
        if (!xform_ok) {
            r0 = uint4(0u, 0u, 0u, 0u);
            r1 = uint4(0u, 0u, 0u, 0u);
            r2 = uint4(0u, 0u, 0u, 0u);
        }
    }

    dst_instances.Store4(base, r0);
    dst_instances.Store4(base + 16u, r1);
    dst_instances.Store4(base + 32u, r2);
    dst_instances.Store2(base + 48u, r3);
    dst_instances.Store2(base + 56u, pc_va);
    if (idx < 16384u) {
        dst_geom_base.Store(idx * 4u, geom_base);
    }
}
"#;

/// Compiles an HLSL `cs_5_1` entry point with IEEE strictness (preventing FMA contraction for 0.0-ULP parity).
#[cfg(windows)]
pub fn compile_cs_5_1_strict(source: &str, entry: PCSTR) -> windows::core::Result<Vec<u8>> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: source and entry strings live through the D3DCompile call.
    let res = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("rtas.hlsl"),
            None,
            None,
            entry,
            windows::core::s!("cs_5_1"),
            D3DCOMPILE_IEEE_STRICTNESS,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = res {
        if let Some(err) = errors {
            // SAFETY: valid D3DBlob buffer.
            let msg = unsafe {
                std::slice::from_raw_parts(err.GetBufferPointer().cast::<u8>(), err.GetBufferSize())
            };
            tracing::warn!("rtas shader compile error: {}", String::from_utf8_lossy(msg));
        }
        return Err(e);
    }
    let blob = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: valid D3DBlob buffer.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU reference matching `XboxBvhBuilder.dll` `LoadTriangles.dxil:260-311` (`vfmt=16`).
    fn cpu_decode_vfmt16(origin: [f32; 3], axis_perm: u32, scale: [f32; 3], w0: u32, w1: u32) -> [f32; 3] {
        let qx = (w0 >> 8) & 0x00FF_FFFF;
        let qy = (w0 & 0xFF) | ((w1 & 0xFFFF) << 8);
        let qz = (w1 >> 16) & 0xFFFF;
        let px = origin[0] + (scale[0] * (qx as f32));
        let py = origin[1] + (scale[1] * (qy as f32));
        let pz = origin[2] + (scale[2] * (qz as f32));
        match axis_perm {
            0 => [pz, py, px],
            1 => [py, pz, px],
            _ => [px, py, pz],
        }
    }

    #[test]
    fn tlas_stagger_primary_first_build_stride_rollback_and_retirer_uaf_safety() {
        // 1. Parse VICTORY_RT_TLAS_STRIDE safe defaults (=1) & opt-in (=2..=8).
        assert_eq!(parse_rt_tlas_stride(None, RtPreset::Rt30), DEFAULT_TLAS_STRIDE_RT30);
        assert_eq!(DEFAULT_TLAS_STRIDE_RT30, 1);
        assert_eq!(parse_rt_tlas_stride(None, RtPreset::Full), DEFAULT_TLAS_STRIDE_FULL);
        assert_eq!(DEFAULT_TLAS_STRIDE_FULL, 1);
        assert_eq!(parse_rt_tlas_stride(Some("2"), RtPreset::Rt30), 2);
        assert_eq!(parse_rt_tlas_stride(Some("1"), RtPreset::Rt30), 1);
        assert_eq!(parse_rt_tlas_stride(Some("0"), RtPreset::Rt30), 1);
        assert_eq!(parse_rt_tlas_stride(Some("3"), RtPreset::Full), 3);
        assert_eq!(parse_rt_tlas_stride(Some("99"), RtPreset::Rt30), MAX_TLAS_STRIDE);

        // 2. Simulate 5 GTA VI TLASes: 1 primary (4000 insts) + 4 secondaries (800, 600, 400, 200).
        let tlas_vas = [
            (0x20_0001_0000u64, 4000u32), // primary
            (0x20_0002_0000u64, 800u32),  // secondary 1
            (0x20_0003_0000u64, 600u32),  // secondary 2
            (0x20_0004_0000u64, 400u32),  // secondary 3
            (0x20_0005_0000u64, 200u32),  // secondary 4
        ];
        let mut tracker = TlasStaggerTracker::new();

        // Frame 1: none are live yet (`is_live = false` / `ready_on_gpu = false`) -> ALL 5 MUST build!
        for &(va, count) in &tlas_vas {
            assert_eq!(
                tracker.evaluate(va, count, 1, 2, false, false),
                TlasStaggerDecision::Build,
                "first build of TLAS {va:#x} must NEVER be skipped"
            );
            tracker.note_built(va, count, 1);
        }
        assert_eq!(tracker.primary_va(), tlas_vas[0].0, "largest TLAS must be elected primary");

        // Frames 2..=11 at stride=2 with all 5 live:
        // - Primary builds EVERY single frame (10/10).
        // - Exactly 2 secondaries build and 2 secondaries stagger-skip every frame (total 3 built, 2 skipped).
        // - Every secondary rebuilds at least once every 2 frames (never skipped 2 frames in a row).
        let mut built_per_tlas = [0u32; 5];
        let mut prev_skipped = [false; 5];
        for frame in 2..=11u64 {
            let mut frame_built = 0u32;
            let mut frame_staggered = 0u32;
            for (idx, &(va, count)) in tlas_vas.iter().enumerate() {
                let dec = tracker.evaluate(va, count, frame, 2, true, false);
                if dec == TlasStaggerDecision::Build {
                    tracker.note_built(va, count, frame);
                    built_per_tlas[idx] += 1;
                    frame_built += 1;
                    prev_skipped[idx] = false;
                } else {
                    assert_ne!(idx, 0, "primary TLAS must NEVER be stagger-skipped");
                    assert!(
                        !prev_skipped[idx],
                        "secondary TLAS {idx} must never skip 2 consecutive frames at stride=2"
                    );
                    prev_skipped[idx] = true;
                    frame_staggered += 1;
                }
            }
            assert_eq!(frame_built, 3, "frame {frame}: expected 1 primary + 2 secondary builds");
            assert_eq!(frame_staggered, 2, "frame {frame}: expected 2 staggered secondary skips");
        }
        assert_eq!(built_per_tlas[0], 10, "primary built every frame");
        for i in 1..5 {
            assert_eq!(built_per_tlas[i], 5, "secondary {i} built on half the frames");
        }

        // Urgent retirer backlog bypasses staggering -> ALL 5 build immediately!
        for &(va, count) in &tlas_vas {
            assert_eq!(
                tracker.evaluate(va, count, 12, 2, true, true),
                TlasStaggerDecision::Build,
                "urgent retirer backlog must disable staggering"
            );
        }

        // VICTORY_RT_TLAS_STRIDE=1 rollback disables staggering -> ALL 5 build every frame!
        for &(va, count) in &tlas_vas {
            assert_eq!(
                tracker.evaluate(va, count, 12, 1, true, false),
                TlasStaggerDecision::Build,
                "stride=1 rollback must build all TLASes every frame"
            );
        }

        // 3. DeferredSliceRetirer 100% UAF-safety when secondary TLASes stagger at stride=2:
        //    5 live TLASes * stride 2 = min 10 completed TLAS rebuilds AND min 5 frames (+4 + (2-1))!
        let mut ret = DeferredSliceRetirer::with_tlas_stride(2);
        let old_blas = AsSlice {
            chunk_idx: 0,
            offset: 0x2000,
            size: 0x4000,
            pc_gpuva: 0x5_0000_2000,
        };
        // Retire BLAS at frame 100, fence 10 while 5 TLASes are live.
        ret.retire_committed(old_blas, true, 5, Some((1, 2)), 10, 100);
        assert_eq!(ret.pending_blas_count(), 1);
        assert!(!ret.needs_urgent_tlas_rebuild(TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD));

        // Simulate 3 frames of staggered TLAS builds (3 rebuilds/frame = 9 total < 10 required).
        // Even if frame reaches 105, only 9 TLAS rebuilds have landed -> MUST STAY PINNED!
        for step in 1..=3u64 {
            ret.note_tlas_built_committed(3, 10 + step);
        }
        assert!(
            ret.reclaim(13, 105).is_empty(),
            "displaced BLAS must stay pinned at 9 < 10 TLAS rebuilds under stride=2"
        );
        // 4th staggered frame brings total completed TLAS rebuilds to 12 >= 10, BUT frame 104 < 105 -> STILL PINNED!
        ret.note_tlas_built_committed(3, 14);
        assert!(
            ret.reclaim(14, 104).is_empty(),
            "displaced BLAS must stay pinned before +5 frame grace under stride=2"
        );
        // Once fence 14 lands (12 >= 10 TLAS rebuilds, guaranteeing every staggered secondary rebuilt)
        // AND frame >= 105 (+5 frames) -> cleanly freed!
        assert_eq!(ret.reclaim(14, 105), vec![(old_blas, Some((1, 2)))]);
        assert_eq!(ret.pending_blas_count(), 0);

        // Verify urgent backlog threshold trips strictly above TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD.
        for i in 0..=TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD {
            let s = AsSlice {
                chunk_idx: 0,
                offset: (i as u64) * 256,
                size: 256,
                pc_gpuva: 0x6_0000_0000 + (i as u64) * 256,
            };
            ret.retire_committed(s, true, 5, None, 20, 200);
        }
        assert!(ret.needs_urgent_tlas_rebuild(TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD));
    }

    #[test]
    fn cached_blas_gen_hash_table_bit_identical_and_shared_ring_retain() {
        let mut reg = RtasRegistry::default();
        for i in 1..=120u64 {
            let title_va = 0x10_0000_0000 + i * 0x1000;
            let pc_gpuva = 0xA_0000_0000 + i * 0x1000;
            let gb = reg.alloc_geom_base(1);
            reg.insert_with_meta(title_va, pc_gpuva, gb, 1, i % 3 == 0, 4096, false, 1);
        }
        // Insert 5 TLASes (excluded from BLAS hash table).
        for t in 1..=5u64 {
            reg.insert_with_meta(0x20_0000_0000 + t * 0x1000, 0xB_0000_0000 + t * 0x1000, 0, 0, false, 8192, true, 1);
        }

        let list_a = 0x1111usize;
        let list_b = 0x2222usize;
        let baseline = reg.build_gpu_hash_table_for_list(64, list_a);

        // Multiple calls at same blas_gen produce bit-identical slices and hit the Cow::Borrowed cache!
        let c1 = reg.build_gpu_hash_table_cached(64, list_a);
        assert!(matches!(c1, Cow::Borrowed(_)));
        assert_eq!(c1.as_ref(), baseline.as_slice());
        drop(c1);

        let c2 = reg.build_gpu_hash_table_cached(64, list_b);
        assert!(matches!(c2, Cow::Borrowed(_)));
        assert_eq!(c2.as_ref(), baseline.as_slice());
        drop(c2);

        // Marking a TLAS ready on GPU must NOT bump blas_gen or invalidate the BLAS hash table!
        let gen_before_tlas = reg.blas_gen();
        reg.set_pending_gpu(0x20_0000_1000, list_a);
        assert!(!reg.has_pending_local_blas(list_a), "pending TLAS is not a pending local BLAS");
        reg.mark_tlas_ready_on_gpu(0x20_0000_1000);
        assert_eq!(reg.blas_gen(), gen_before_tlas);
        assert!(reg.get(0x20_0000_1000).unwrap().ready_on_gpu);

        // Add a pending list-local BLAS on `list_a`:
        // - `list_a` sees it (Cow::Owned, bit-identical to uncached build_gpu_hash_table_for_list).
        // - `list_b` does NOT see it (Cow::Borrowed cache hit without unready BLAS!).
        let local_va = 0x10_9999_0000u64;
        let local_gpuva = 0xA_9999_0000u64;
        reg.insert_with_meta(local_va, local_gpuva, 1, 1, false, 4096, false, 2);
        reg.set_pending_gpu(local_va, list_a);
        assert!(reg.has_pending_local_blas(list_a));
        assert!(!reg.has_pending_local_blas(list_b));

        let expected_a = reg.build_gpu_hash_table_for_list(64, list_a);
        let expected_b = reg.build_gpu_hash_table_for_list(64, list_b);
        assert_ne!(expected_a, expected_b);

        let got_a = reg.build_gpu_hash_table_cached(64, list_a);
        assert!(matches!(got_a, Cow::Owned(_)));
        assert_eq!(got_a.as_ref(), expected_a.as_slice());
        drop(got_a);

        let got_b = reg.build_gpu_hash_table_cached(64, list_b);
        assert!(matches!(got_b, Cow::Borrowed(_)));
        assert_eq!(got_b.as_ref(), expected_b.as_slice());
        drop(got_b);

        // Once submitted on Q[3], `list_a` is no longer local-only and BOTH lists hit the updated cache!
        reg.mark_q3_submitted(local_va, local_gpuva, 7);
        assert!(!reg.has_pending_local_blas(list_a));
        let expected_post_q3 = reg.build_gpu_hash_table_for_list(64, list_b);
        let got_post_q3 = reg.build_gpu_hash_table_cached(64, list_b);
        assert!(matches!(got_post_q3, Cow::Borrowed(_)));
        assert_eq!(got_post_q3.as_ref(), expected_post_q3.as_slice());
        drop(got_post_q3);

        // Verify FenceGatedRing::retain_id keeps a shared tlas_hash_upload slice pinned across
        // multiple HostList flights until ALL owners commit/cancel AND the highest fence lands!
        let mut ring = FenceGatedRing::new(4096);
        let (off, _, id) = ring.alloc_tracked(1024, 256).unwrap();
        assert_eq!(off, 0);
        // Flight 2 and speculative Flight 3 share the exact same uploaded hash slice!
        assert!(ring.retain_id(id));
        assert!(ring.retain_id(id));
        assert_eq!(ring.used_bytes(), 1024, "retaining shared slice consumes 0 extra ring bytes");

        // Flight 1 submits at fence 10; Flight 3 cancels; Flight 2 still uncommitted -> MUST STAY PINNED!
        ring.commit_ids(&[id], 10);
        ring.cancel_ids(&[id]);
        assert_eq!(ring.reclaim(10), 0, "uncommitted Flight 2 must keep shared slice pinned");
        assert_eq!(ring.used_bytes(), 1024);

        // Flight 2 submits at fence 12 -> fence 10/11 MUST NOT reclaim; fence 12 reclaims cleanly!
        ring.commit_ids(&[id], 12);
        assert_eq!(ring.reclaim(11), 0);
        assert_eq!(ring.reclaim(12), 1024);
        assert_eq!(ring.used_bytes(), 0);
        assert!(!ring.retain_id(id), "reclaimed slice must reject retain_id");
    }

    #[test]
    fn rt_mode_parsing_and_default_off() {
        assert_eq!(parse_rt_mode(None), RtMode::Off);
        assert_eq!(parse_rt_mode(Some("")), RtMode::Off);
        assert_eq!(parse_rt_mode(Some("off")), RtMode::Off);
        assert_eq!(parse_rt_mode(Some("OFF")), RtMode::Off);
        assert_eq!(parse_rt_mode(Some("sw")), RtMode::Sw);
        assert_eq!(parse_rt_mode(Some(" SW ")), RtMode::Sw);
        assert_eq!(parse_rt_mode(Some("shadow")), RtMode::Shadow);
        assert_eq!(parse_rt_mode(Some("Shadow")), RtMode::Shadow);
        assert_eq!(parse_rt_mode(Some("hw")), RtMode::Hw);
        assert_eq!(parse_rt_mode(Some("HW")), RtMode::Hw);
        assert_eq!(parse_rt_mode(Some("garbage")), RtMode::Off);
        assert!(!RtMode::Off.uses_dxr());
        assert!(!RtMode::Sw.uses_dxr());
        assert!(RtMode::Shadow.uses_dxr());
        assert!(RtMode::Hw.uses_dxr());
    }

    #[test]
    fn canonicalize_geometry_desc_all_rockstar_formats() {
        for &vfmt in &[16u32, 11, 24, 28, 31, 35, 49, 51] {
            let raw = RawGeometryDesc::triangles(
                1,
                0x1_0000_0000,
                dxgi_fmt::R16_TYPELESS_MESHLET,
                vfmt,
                30,
                12,
                0x2_0000_0000,
                0x3_0000_0000,
                0x8000 | 8,
            );
            let canon = canonicalize_geometry_desc(&raw);
            assert_eq!(canon.desc.vertex_format(), dxgi_fmt::R32G32B32_FLOAT, "vfmt {vfmt}");
            assert_eq!(canon.desc.vertex_stride, 12, "vfmt {vfmt}");
            assert_eq!(canon.desc.index_format(), dxgi_fmt::R16_UINT);
            assert!(canon.needs_vertex_unpack);
            assert!(canon.needs_index_unpack);
            assert!(canon.winding_swap);
            assert!(canon.needs_unpack());
            assert_eq!(canon.clean_vertex_stride, 8);
        }

        // Standard PC DXR triangle geometry passes through with no unpack.
        let std_raw = RawGeometryDesc::triangles(
            1,
            0,
            dxgi_fmt::R16_UINT,
            dxgi_fmt::R32G32B32_FLOAT,
            3,
            3,
            0x2_0000_0000,
            0x3_0000_0000,
            16,
        );
        let std_canon = canonicalize_geometry_desc(&std_raw);
        assert!(!std_canon.needs_unpack());
        assert_eq!(std_canon.desc.vertex_format(), dxgi_fmt::R32G32B32_FLOAT);
        assert_eq!(std_canon.desc.vertex_stride, 16);
        assert_eq!(std_canon.desc.index_format(), dxgi_fmt::R16_UINT);

        // Bit 15 alone on R32G32B32_FLOAT strips bit 15 and flags winding_swap.
        let swap_raw = RawGeometryDesc::triangles(
            1,
            0,
            dxgi_fmt::R16_UINT,
            dxgi_fmt::R32G32B32_FLOAT,
            3,
            3,
            0x2_0000_0000,
            0x3_0000_0000,
            0x8000 | 16,
        );
        let swap_canon = canonicalize_geometry_desc(&swap_raw);
        assert!(swap_canon.winding_swap);
        assert!(!swap_canon.needs_vertex_unpack);
        assert!(!swap_canon.needs_index_unpack);
        assert!(swap_canon.needs_unpack());
        assert_eq!(swap_canon.desc.vertex_stride, 16);

        // AABB passes through untouched.
        let aabb = RawGeometryDesc::aabbs(1, 4, 0x4_0000_0000, 24);
        let aabb_canon = canonicalize_geometry_desc(&aabb);
        assert!(!aabb_canon.needs_unpack());
        assert_eq!(aabb_canon.desc, aabb);
    }

    #[test]
    fn rtas_registry_lifecycle_and_hash_table() {
        let mut reg = RtasRegistry::default();
        assert!(reg.is_empty());

        let g0 = reg.alloc_geom_base(4);
        let e0 = reg.insert(0x10_0000_0100, 0xA000_0100, g0, false, 4096, false);
        assert_eq!(e0.pc_gpuva, 0xA000_0100);
        assert_eq!(e0.geom_base, g0);
        assert!(!e0.compacted);
        assert_eq!(e0.generation, 1);

        let e0_comp = reg
            .mark_compacted(0x10_0000_0100, 0xB000_0200, 2048, None)
            .unwrap();
        assert!(e0_comp.compacted);
        assert_eq!(e0_comp.pc_gpuva, 0xB000_0200);
        assert_eq!(e0_comp.generation, 2);

        // TLAS entries are excluded from the BLAS GPU hash table.
        let _tlas = reg.insert(0x20_0000_0000, 0xC000_0000, 0, false, 8192, true);
        let table = reg.build_gpu_hash_table(32);
        assert_eq!(table.len(), 32);
        let mask = (table.len() - 1) as u32;
        let mut slot = (hash_title_va(0x10_0000_0100) & mask) as usize;
        let mut found = None;
        for _ in 0..table.len() {
            let ent = table[slot];
            let k = u64::from(ent.title_va_lo) | (u64::from(ent.title_va_hi) << 32);
            if k == 0 {
                break;
            }
            if k == 0x10_0000_0100 {
                found = Some(ent);
                break;
            }
            slot = (slot + 1) & (mask as usize);
        }
        let ent = found.expect("BLAS present in GPU hash table");
        assert_eq!(
            u64::from(ent.pc_gpuva_lo) | (u64::from(ent.pc_gpuva_hi) << 32),
            0xB000_0200
        );
        assert_eq!(ent.geom_base, g0);

        // Overlapping range eviction.
        assert_eq!(reg.evict_overlapping(0x10_0000_0000, 512), 1);
        assert!(reg.get(0x10_0000_0100).is_none());
        assert!(reg.get(0x20_0000_0000).is_some());
    }

    #[test]
    fn meshlet_ib_byte_span_computes_exact_bound() {
        // 2 clusters, 5 triangles:
        // prim_base = 12 + 2*16 = 44
        // vert_table_base = 44 + 5*4 = 64
        // cluster 0 vertOff = 0, cluster 1 vertOff = 0x1_0020 (bit 16 set via c0 bit 14!)
        // expected span = 64 + (0x1_0020 + 128) * 2
        let mut words = vec![0u32; 16];
        words[0] = 2; // numClusters
        words[1] = 5; // numTriDwords
        // cluster 0 @ dword 3..7 (bytes 12..28): c0=0, c1=0
        // cluster 1 @ dword 7..11 (bytes 28..44): c0 = 0x4000 (bit14 -> <<2 = 0x10000), c1 = 0x0020
        words[7] = 0x4000;
        words[8] = 0x0020;
        let span = meshlet_ib_byte_span(15, |off| words.get((off / 4) as usize).copied());
        assert_eq!(span, 64 + (0x1_0020 + 128) * 2);
    }

    #[test]
    fn rt30_config_knobs_and_burst_governor_defaults() {
        assert_eq!(parse_rt_preset(None), RtPreset::Rt30);
        assert_eq!(parse_rt_preset(Some("rt30")), RtPreset::Rt30);
        assert_eq!(parse_rt_preset(Some("FULL")), RtPreset::Full);
        assert_eq!(parse_rt_preset(Some("unknown")), RtPreset::Rt30);

        assert_eq!(parse_rt_tier(None, RtPreset::Rt30), 0);
        assert_eq!(parse_rt_tier(None, RtPreset::Full), 2);
        assert_eq!(parse_rt_tier(Some("0"), RtPreset::Full), 0);
        assert_eq!(parse_rt_tier(Some("1"), RtPreset::Rt30), 1);
        assert_eq!(parse_rt_tier(Some("2"), RtPreset::Rt30), 2);
        assert_eq!(parse_rt_tier(Some("99"), RtPreset::Rt30), 2);

        assert_eq!(DEFAULT_MAX_BLAS_RT30, 16);
        assert_eq!(DEFAULT_MAX_BLAS_PER_FRAME, 24);
        assert_eq!(parse_max_blas_for_preset(None, RtPreset::Rt30), DEFAULT_MAX_BLAS_RT30);
        assert_eq!(parse_max_blas_for_preset(None, RtPreset::Full), DEFAULT_MAX_BLAS_PER_FRAME);
        assert_eq!(parse_max_blas_per_frame(None), DEFAULT_MAX_BLAS_PER_FRAME);
        assert_eq!(parse_max_blas_per_frame(Some("0")), 1);
        assert_eq!(parse_max_blas_per_frame(Some("48")), 48);
        assert_eq!(parse_max_blas_per_frame(Some("99999")), 4096);

        assert_eq!(parse_max_compacts_per_frame(None, RtPreset::Rt30), DEFAULT_MAX_COMPACTS_RT30);
        assert_eq!(DEFAULT_MAX_COMPACTS_RT30, 4);
        assert_eq!(parse_max_compacts_per_frame(None, RtPreset::Full), DEFAULT_MAX_COMPACTS_FULL);
        assert_eq!(parse_max_compacts_per_frame(Some("4"), RtPreset::Full), 4);
        assert_eq!(parse_max_compacts_per_frame(Some("0"), RtPreset::Rt30), 0);
        assert_eq!(parse_max_compacts_per_frame(Some("999"), RtPreset::Rt30), 64);

        assert!(!parse_rt_compact(None));
        assert!(parse_rt_compact(Some("1")));
        assert!(parse_rt_compact(Some("true")));
        assert!(parse_rt_compact(Some("on")));
        assert!(parse_rt_compact(Some("yes")));
        assert!(!parse_rt_compact(Some("0")));
        assert!(!parse_rt_compact(Some("false")));
        assert!(!parse_rt_compact(Some("off")));
        assert!(!parse_rt_compact(Some("no")));
    }

    #[test]
    fn rt_async_q_tlas_skip_and_compute_barrier_rules() {
        // VICTORY_RT_ASYNC_Q: default ON ONLY in RtMode::Hw; strictly false in Off/Sw/Shadow (zero cost in RT-OFF!).
        assert!(parse_rt_async_q(None, RtMode::Hw));
        assert!(parse_rt_async_q(Some("1"), RtMode::Hw));
        assert!(parse_rt_async_q(Some("true"), RtMode::Hw));
        assert!(!parse_rt_async_q(Some("0"), RtMode::Hw));
        assert!(!parse_rt_async_q(Some("false"), RtMode::Hw));
        assert!(!parse_rt_async_q(Some("OFF"), RtMode::Hw));
        assert!(!parse_rt_async_q(Some("no"), RtMode::Hw));
        for &inactive in &[RtMode::Off, RtMode::Sw, RtMode::Shadow] {
            assert!(!parse_rt_async_q(None, inactive), "must be OFF in {inactive:?}");
            assert!(!parse_rt_async_q(Some("1"), inactive), "must stay OFF in {inactive:?}");
            assert!(!parse_rt_async_q(Some("true"), inactive), "must stay OFF in {inactive:?}");
        }

        // VICTORY_RT_TLAS_SKIP: default ON, clean rollback via 0/false/off/no.
        assert!(parse_rt_tlas_skip(None));
        assert!(parse_rt_tlas_skip(Some("1")));
        assert!(!parse_rt_tlas_skip(Some("0")));
        assert!(!parse_rt_tlas_skip(Some("false")));
        assert!(!parse_rt_tlas_skip(Some("off")));
        assert!(!parse_rt_tlas_skip(Some("no")));

        // RX 6800 compute-queue (Q[3]) barrier validation: accepts compute/RTAS/copy, rejects ALL_SHADING/graphics bits.
        #[cfg(windows)]
        let (s_compute, s_copy, s_build, s_copy_rtas, s_emit, s_all_shading) = (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
            D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0 as u32,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
        );
        #[cfg(not(windows))]
        let (s_compute, s_copy, s_build, s_copy_rtas, s_emit, s_all_shading) =
            (0x20u32, 0x80, 0x80_0000, 0x100_0000, 0x200_0000, 0x1000);
        #[cfg(windows)]
        let (a_srv, a_uav, a_copy_src, a_rtas_r, a_rtas_w) = (
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32,
        );
        #[cfg(not(windows))]
        let (a_srv, a_uav, a_copy_src, a_rtas_r, a_rtas_w) =
            (0x80u32, 0x10, 0x800, 0x4000, 0x8000);

        assert_eq!(validate_rx6800_compute_barrier(s_compute, s_build, a_uav, a_srv), Ok(()));
        assert_eq!(validate_rx6800_compute_barrier(s_build, s_compute, a_srv, a_uav), Ok(()));
        assert_eq!(validate_rx6800_compute_barrier(s_emit, s_copy, a_uav, a_copy_src), Ok(()));
        assert_eq!(
            validate_rx6800_compute_barrier(s_build, s_emit | s_build | s_copy_rtas | s_compute, a_rtas_w, a_rtas_r),
            Ok(())
        );
        assert_eq!(
            validate_rx6800_compute_barrier(s_copy_rtas, s_build | s_compute, a_rtas_w, a_rtas_r),
            Ok(())
        );
        // Graphics-only ALL_SHADING MUST be rejected on Q[3] compute command lists!
        assert!(validate_rx6800_compute_barrier(s_build, s_all_shading, a_rtas_w, a_rtas_r).is_err());
        assert!(validate_rx6800_compute_barrier(s_all_shading, s_compute, a_srv, a_uav).is_err());
    }

    #[test]
    fn tlas_skip_on_unchanged_hash_gen_and_retirement_guard() {
        let mut buf = vec![0xA5u8; 256];
        let h1 = hash_tlas_instance_bytes(&buf);
        let h1_repeat = hash_tlas_instance_bytes(&buf);
        assert_eq!(h1, h1_repeat);
        buf[137] ^= 0x01;
        let h2 = hash_tlas_instance_bytes(&buf);
        assert_ne!(h1, h2, "1-bit mutation in TLAS instances must change content hash");

        let sig = TlasBuildSignature {
            instance_count: 4,
            inst_hash: h1,
            blas_gen: 7,
            pc_gpuva: 0x5_0001_0000,
        };
        // Exact match with live GPUVA, live bank slot, and no retiring BLAS needing TLAS epochs -> skip!
        assert!(should_skip_tlas_rebuild(
            true,
            Some(sig),
            4,
            Some(h1),
            7,
            0x5_0001_0000,
            2,
            0x5_0001_0000,
            false,
        ));
        // Any difference or guard triggers full TLAS rebuild:
        assert!(!should_skip_tlas_rebuild(false, Some(sig), 4, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0001_0000, false));
        assert!(!should_skip_tlas_rebuild(true, None, 4, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0001_0000, false));
        assert!(!should_skip_tlas_rebuild(true, Some(sig), 4, None, 7, 0x5_0001_0000, 2, 0x5_0001_0000, false));
        assert!(!should_skip_tlas_rebuild(true, Some(sig), 5, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0001_0000, false));
        assert!(!should_skip_tlas_rebuild(true, Some(sig), 4, Some(h2), 7, 0x5_0001_0000, 2, 0x5_0001_0000, false));
        assert!(!should_skip_tlas_rebuild(true, Some(sig), 4, Some(h1), 8, 0x5_0001_0000, 2, 0x5_0001_0000, false));
        assert!(!should_skip_tlas_rebuild(true, Some(sig), 4, Some(h1), 7, 0x5_0002_0000, 2, 0x5_0002_0000, false));
        assert!(!should_skip_tlas_rebuild(true, Some(sig), 4, Some(h1), 7, 0x5_0001_0000, 0, 0x5_0001_0000, false));
        assert!(!should_skip_tlas_rebuild(true, Some(sig), 4, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0009_0000, false));
        assert!(!should_skip_tlas_rebuild(true, Some(sig), 4, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0001_0000, true));

        // Verify exact granular skip-reject reasons used in `rtas::line` telemetry.
        assert_eq!(
            tlas_skip_decision(false, Some(sig), 4, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0001_0000, false),
            TlasSkipDecision::Disabled
        );
        assert_eq!(
            tlas_skip_decision(true, None, 4, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0001_0000, false),
            TlasSkipDecision::NoPriorSignature
        );
        assert_eq!(
            tlas_skip_decision(true, Some(sig), 4, None, 7, 0x5_0001_0000, 2, 0x5_0001_0000, false),
            TlasSkipDecision::NoHash
        );
        assert_eq!(
            tlas_skip_decision(true, Some(sig), 4, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0001_0000, true),
            TlasSkipDecision::RetirerNeedsEpoch
        );
        assert_eq!(
            tlas_skip_decision(true, Some(sig), 4, Some(h1), 8, 0x5_0001_0000, 2, 0x5_0001_0000, false),
            TlasSkipDecision::BlasGenChanged
        );
        assert_eq!(
            tlas_skip_decision(true, Some(sig), 5, Some(h1), 7, 0x5_0001_0000, 2, 0x5_0001_0000, false),
            TlasSkipDecision::CountChanged
        );
        assert_eq!(
            tlas_skip_decision(true, Some(sig), 4, Some(h2), 7, 0x5_0001_0000, 2, 0x5_0001_0000, false),
            TlasSkipDecision::HashChanged
        );

        // Verify RtasRegistry::blas_gen bumps on BLAS mutations and NOT on TLAS inserts.
        let mut reg = RtasRegistry::default();
        let g0 = reg.blas_gen();
        let _ = reg.insert(0x10_0000_0100, 0xA000_0100, 1, false, 4096, false);
        let g1 = reg.blas_gen();
        assert!(g1 > g0);
        let _ = reg.insert(0x20_0000_0100, 0xB000_0100, 0, false, 8192, true);
        assert_eq!(reg.blas_gen(), g1, "TLAS insert must NOT bump blas_gen");
        reg.set_pending_gpu(0x10_0000_0100, 0x1111);
        reg.mark_q3_submitted(0x10_0000_0100, 0xA000_0100, 5);
        let g2 = reg.blas_gen();
        assert!(g2 > g1, "Q[3] BLAS visibility bump must advance blas_gen");
        assert_eq!(reg.max_in_flight_q3_fence(), 5);
        reg.mark_ready_on_gpu(0x10_0000_0100, 0xA000_0100);
        assert_eq!(reg.max_in_flight_q3_fence(), 0);
        let g3 = reg.blas_gen();
        let _ = reg.mark_compacted(0x10_0000_0100, 0xA000_0200, 2048, None);
        assert!(reg.blas_gen() > g3, "compaction publication must advance blas_gen");

        // Verify DeferredSliceRetirer::needs_tlas_rebuild prevents skipping while displaced BLAS awaits TLAS epochs.
        let mut ret = DeferredSliceRetirer::new();
        assert!(!ret.needs_tlas_rebuild());
        let slice = AsSlice { chunk_idx: 0, offset: 0x1000, size: 4096, pc_gpuva: 0x5_0000_1000 };
        ret.retire_committed(slice, true, 2, None, 10, 100);
        assert!(ret.needs_tlas_rebuild());
        ret.note_tlas_built_committed(1, 11);
        assert!(ret.needs_tlas_rebuild());
        ret.note_tlas_built_committed(1, 12);
        assert!(!ret.needs_tlas_rebuild());
    }

    #[test]
    fn per_list_ring_commit_and_cancel_prevent_out_of_order_overwrite() {
        let mut ring = FenceGatedRing::new(1024);
        // Speculative/future List A allocates [0..512), earlier-submitted List B allocates [512..1024).
        let (off_a, _, id_a) = ring.alloc_tracked(512, 256).unwrap();
        let (off_b, _, id_b) = ring.alloc_tracked(512, 256).unwrap();
        assert_eq!(off_a, 0);
        assert_eq!(off_b, 512);
        assert!(ring.alloc_tracked(256, 256).is_none());

        // Submission N contains ONLY List B (`id_b`), NOT List A (`id_a`)!
        ring.commit_ids(&[id_b], 10);
        // When fence 10 lands, `id_a` is STILL uncommitted -> NOTHING may be reclaimed!
        assert_eq!(ring.reclaim(10), 0);
        assert_eq!(ring.used_bytes(), 1024);

        // Once List A is submitted at fence 11 and fence 11 lands, BOTH reclaim cleanly!
        ring.commit_ids(&[id_a], 11);
        assert_eq!(ring.reclaim(10), 0);
        assert_eq!(ring.reclaim(11), 1024);
        assert_eq!(ring.used_bytes(), 0);

        // Cancelled speculative list releases immediately without leaking ring space.
        let (_, _, id_c) = ring.alloc_tracked(512, 256).unwrap();
        let (_, _, id_d) = ring.alloc_tracked(512, 256).unwrap();
        ring.commit_ids(&[id_d], 12);
        ring.cancel_ids(&[id_c]);
        assert_eq!(ring.reclaim(12), 1024);
        assert_eq!(ring.used_bytes(), 0);
    }

    #[test]
    fn cross_list_blas_visibility_and_compaction_source_pinning() {
        let mut reg = RtasRegistry::default();
        let va = 0x20_1234_0000u64;
        let gpuva = 0x5_0001_0000u64;
        reg.insert_with_meta(va, gpuva, 1, 1, false, 4096, false, 1);
        reg.set_pending_gpu(va, 0xAAAA);

        // Unrelated parallel list 0xBBBB must NOT see unbuilt BLAS; same list 0xAAAA DOES see it.
        let other_tbl = reg.build_gpu_hash_table_for_list(16, 0xBBBB);
        assert!(other_tbl.iter().all(|e| e.title_va_lo == 0 && e.title_va_hi == 0));
        let same_tbl = reg.build_gpu_hash_table_for_list(16, 0xAAAA);
        assert!(same_tbl.iter().any(|e| e.pc_gpuva_lo == gpuva as u32));

        // Once GPU fence completes, ALL lists see the built BLAS.
        reg.mark_ready_on_gpu(va, gpuva);
        let ready_tbl = reg.build_gpu_hash_table_for_list(16, 0xBBBB);
        assert!(ready_tbl.iter().any(|e| e.pc_gpuva_lo == gpuva as u32));

        // Compaction-source pin keeps displaced slice alive even past frame + TLAS grace!
        let mut ret = DeferredSliceRetirer::new();
        let slice = AsSlice {
            chunk_idx: 0,
            offset: 0x2000,
            size: 4096,
            pc_gpuva: gpuva,
        };
        ret.retire_committed(slice, true, 2, None, 1, 10);
        ret.note_tlas_built_committed(3, 2);
        let pinned_out = ret.reclaim_with_pins(5, 20, |v| v == gpuva);
        assert!(pinned_out.is_empty(), "pinned compaction source MUST NOT be freed");
        let unpinned_out = ret.reclaim_with_pins(5, 20, |_| false);
        assert_eq!(unpinned_out.len(), 1);
    }

    #[test]
    fn deferred_blas_retirement_pins_uncompacted_slice_across_frames_and_tlas_rebuilds() {
        let mut ret = DeferredSliceRetirer::new();
        let old_blas = AsSlice {
            chunk_idx: 0,
            offset: 0x1000,
            size: 0x4000,
            pc_gpuva: 0x5_0000_1000,
        };
        let old_tlas = AsSlice {
            chunk_idx: 0,
            offset: 0x8000,
            size: 0x2000,
            pc_gpuva: 0x5_0000_8000,
        };

        // Frame 100, fence 10: BLAS is compacted while 5 TLASes are live (like live GTA VI!).
        ret.retire_slice(old_blas, true, 5, Some((10, 4)));
        ret.commit_flight(10, 100);
        assert_eq!(ret.pending_count(), 1);

        // Compaction fence 10 lands immediately at frame 100 -> MUST NOT free (0 premature reuse!).
        assert!(ret.reclaim(10, 100).is_empty());
        // Queue 5 subsequent TLAS rebuilds across fences 11..=15.
        for i in 0..5 {
            ret.note_tlas_built();
            ret.commit_flight(11 + i, 101 + (i / 2));
        }
        // Frame 104 (+4 frames), BUT only fence 12 landed (2 TLAS rebuilds < 5 live TLASes) -> STILL pinned!
        assert!(ret.reclaim(12, 104).is_empty());
        // Even if all 5 TLAS rebuilds land (fence 15), at frame 103 (< +4 frames) -> STILL pinned!
        assert!(ret.reclaim(15, 103).is_empty());

        // Once fence 15 lands (all 5 subsequent TLAS rebuilds landed on GPU) AND frame >= 104 -> freed!
        let freed = ret.reclaim(15, 104);
        assert_eq!(freed, vec![(old_blas, Some((10, 4)))]);
        assert_eq!(ret.pending_count(), 0);

        // Verify TLAS retirement pins across +2 frames and never prematurely frees.
        ret.retire_slice(old_tlas, false, 5, None);
        ret.commit_flight(20, 105);
        assert!(ret.reclaim(20, 105).is_empty());
        assert!(ret.reclaim(20, 106).is_empty());
        let freed_tlas = ret.reclaim(20, 107);
        assert_eq!(freed_tlas, vec![(old_tlas, None)]);

        // Verify when TLAS rebuilds STALL completely (e.g. sub-heap pressure), a displaced BLAS
        // stays pinned indefinitely even after +100 frames so active TLASes can NEVER UAF!
        ret.retire_slice(old_blas, true, 2, None);
        ret.commit_flight(30, 110);
        assert!(ret.reclaim(30, 210).is_empty());
        // 1 TLAS rebuild lands -> still < 2!
        ret.note_tlas_built();
        ret.commit_flight(31, 211);
        assert!(ret.reclaim(31, 215).is_empty());
        // 2nd TLAS rebuild lands -> now safe to free!
        ret.note_tlas_built();
        ret.commit_flight(32, 212);
        assert_eq!(ret.reclaim(32, 216), vec![(old_blas, None)]);
    }

    #[test]
    fn fence_gated_ring_wraparound_never_overlaps_in_flight_slices() {
        let mut ring = FenceGatedRing::new(4096);

        // Flight 1 allocates [0, 1536) and [1536, 3072).
        assert_eq!(ring.alloc(1536, 256), Some((0, false)));
        assert_eq!(ring.alloc(1536, 256), Some((1536, false)));
        ring.commit_flight(1);

        // Flight 2 tries to allocate 1536: only [3072, 4096) = 1024B left at end, and [0, 1536)
        // is STILL owned by in-flight Flight 1 -> MUST return None (zero overlap!).
        assert_eq!(ring.alloc(1536, 256), None);
        // 1024B still fits at [3072, 4096) without touching Flight 1!
        assert_eq!(ring.alloc(1024, 256), Some((3072, false)));
        ring.commit_flight(2);
        assert_eq!(ring.used_bytes(), 4096);
        assert_eq!(ring.alloc(256, 256), None);

        // Reclaim Flight 1 -> [0, 3072) is free, [3072, 4096) is still live in Flight 2!
        assert_eq!(ring.reclaim(1), 3072);
        assert_eq!(ring.used_bytes(), 1024);

        // Flight 3 wraps cleanly into [0, 2048) without touching Flight 2's [3072, 4096)!
        let (off3, _wrapped) = ring.alloc(2048, 256).expect("wraps into reclaimed head");
        assert_eq!(off3, 0);
        // Remaining free space is [2048, 3072) = 1024B; requesting 1280B MUST fail (never overwrite Flight 2!).
        assert_eq!(ring.alloc(1280, 256), None);
        assert_eq!(ring.alloc(1024, 256), Some((2048, false)));
        ring.commit_flight(3);

        // Reclaim Flights 2 and 3 -> ring resets cleanly to 0 used.
        ring.reclaim(3);
        assert_eq!(ring.used_bytes(), 0);
        assert_eq!(ring.alloc(4096, 256), Some((0, false)));
    }

    #[test]
    fn subheap_free_list_coalesces_best_fit_and_prevents_tlas_fragmentation_oom() {
        // Simulate 64 MiB chunk with 64 x 1 MiB BLAS allocations, freed in non-contiguous
        // order (odd then even) — without coalescing, a 4 MiB TLAS allocation would OOM!
        let chunk_sz = 64u64 << 20;
        let one_mb = 1u64 << 20;
        let mut fl = SubHeapFreeList::new(chunk_sz);

        let mut offs = Vec::new();
        for _ in 0..64 {
            offs.push(fl.allocate(one_mb).expect("1 MiB alloc"));
        }
        assert_eq!(fl.live_bytes(), chunk_sz);
        assert!(fl.allocate(256).is_none());

        // Free 4 adjacent 1 MiB slices out-of-order: [10, 12, 11, 13] -> must coalesce into one 4 MiB run!
        assert!(fl.free(offs[10], one_mb));
        assert!(fl.free(offs[12], one_mb));
        assert_eq!(fl.largest_free_run(), one_mb);
        assert!(fl.free(offs[11], one_mb));
        assert_eq!(fl.largest_free_run(), 3 * one_mb);
        assert!(fl.free(offs[13], one_mb));
        assert_eq!(fl.largest_free_run(), 4 * one_mb);
        assert_eq!(fl.free_fragment_count(), 1);

        // Duplicate free must be rejected cleanly without corrupting the free list.
        assert!(!fl.free(offs[11], one_mb));

        // Now a 4 MiB TLAS allocation succeeds cleanly inside the coalesced hole!
        let tlas_off = fl.allocate(4 * one_mb).expect("4 MiB TLAS fits coalesced run");
        assert_eq!(tlas_off, offs[10]);
        assert_eq!(fl.free_fragment_count(), 0);

        // Free tail slices [63, 62] -> bump pointer must rewind back to 62 MiB!
        assert!(fl.free(offs[63], one_mb));
        assert!(fl.free(offs[62], one_mb));
        assert_eq!(fl.bump(), 62 * one_mb);
        assert_eq!(fl.free_fragment_count(), 0);
    }

    #[test]
    fn rx6800_enhanced_barrier_legality_for_all_rtas_transitions() {
        #[cfg(windows)]
        let (s_none, s_all, s_all_shading, s_compute, s_copy, s_build_rtas, s_copy_rtas, s_emit_postbuild) = (
            D3D12_BARRIER_SYNC_NONE.0 as u32,
            D3D12_BARRIER_SYNC_ALL.0 as u32,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
            D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0 as u32,
        );
        #[cfg(not(windows))]
        let (s_none, s_all, s_all_shading, s_compute, s_copy, s_build_rtas, s_copy_rtas, s_emit_postbuild) = (
            0x0u32, 0x1, 0x1000, 0x20, 0x80, 0x80_0000, 0x100_0000, 0x200_0000,
        );
        #[cfg(windows)]
        let (a_common, a_srv, a_uav, a_dsw, a_copy_dest, a_copy_source, a_rtas_read, a_rtas_write, a_no_access) = (
            D3D12_BARRIER_ACCESS_COMMON.0 as u32,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32,
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32,
            D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32,
        );
        #[cfg(not(windows))]
        let (a_common, a_srv, a_uav, a_dsw, a_copy_dest, a_copy_source, a_rtas_read, a_rtas_write, a_no_access) = (
            0x0u32, 0x80, 0x10, 0x20, 0x400, 0x800, 0x4000, 0x8000, 0x8000_0000,
        );

        // Every Enhanced Barrier transition emitted by `rtas.rs` MUST pass RX 6800 legality:
        let legal_transitions = [
            // unpack_ring: COMPUTE/UAV -> BUILD_RTAS/SRV and restore BUILD_RTAS/SRV -> COMPUTE/UAV
            (s_compute, s_build_rtas, a_uav, a_srv),
            (s_build_rtas, s_compute, a_srv, a_uav),
            // scratch_ring: BUILD_RTAS/UAV -> BUILD_RTAS/UAV
            (s_build_rtas, s_build_rtas, a_uav, a_uav),
            // BLAS global barrier: BUILD_RTAS/RTAS_WRITE -> (EMIT|BUILD|COPY|ALL_SHADING)/RTAS_READ
            (s_build_rtas, s_emit_postbuild | s_build_rtas | s_copy_rtas | s_all_shading, a_rtas_write, a_rtas_read),
            // Compaction/Copy global barrier: COPY_RTAS/RTAS_WRITE -> (BUILD|COPY|ALL_SHADING)/RTAS_READ
            (s_copy_rtas, s_build_rtas | s_copy_rtas | s_all_shading, a_rtas_write, a_rtas_read),
            // TLAS global barrier: BUILD_RTAS/RTAS_WRITE -> ALL_SHADING/RTAS_READ
            (s_build_rtas, s_all_shading, a_rtas_write, a_rtas_read),
            // postbuild_uav: EMIT_POSTBUILD/UAV -> COPY/COPY_SOURCE and restore
            (s_emit_postbuild, s_copy, a_uav, a_copy_source),
            (s_copy, s_emit_postbuild, a_copy_source, a_uav),
            // t252 geom_table copy upload: ALL_SHADING/SRV -> COPY/COPY_DEST -> ALL_SHADING/SRV
            (s_all_shading, s_copy, a_srv, a_copy_dest),
            (s_copy, s_all_shading, a_copy_dest, a_srv),
            // t252 geom_table TLAS patch: ALL_SHADING/SRV -> COMPUTE/UAV -> ALL_SHADING/SRV
            (s_all_shading, s_compute, a_srv, a_uav),
            (s_compute, s_all_shading, a_uav, a_srv),
        ];
        for (sb, sa, ab, aa) in legal_transitions {
            assert_eq!(
                validate_rx6800_barrier(sb, sa, ab, aa),
                Ok(()),
                "expected legal barrier sync=({sb:#x}->{sa:#x}) access=({ab:#x}->{aa:#x})"
            );
        }

        // All 4 RX 6800 forbidden patterns MUST be rejected!
        assert!(validate_rx6800_barrier(s_all | s_copy, s_all_shading, a_common, a_srv).is_err());
        assert!(validate_rx6800_barrier(s_compute, s_all | s_compute, a_uav, a_common).is_err());
        assert!(validate_rx6800_barrier(s_all_shading, s_copy, a_dsw, a_copy_dest).is_err());
        assert!(validate_rx6800_barrier(s_none, s_copy, a_srv, a_copy_dest).is_err());
        assert!(validate_rx6800_barrier(s_compute, s_copy, a_no_access, a_copy_dest).is_err());
        assert!(validate_rx6800_barrier(s_compute, s_copy, a_common, a_copy_dest).is_err());
        assert!(validate_rx6800_barrier(s_compute, s_all_shading, a_copy_dest, a_srv).is_err());
    }

    #[test]
    fn geom_slot_allocator_bounds_and_recycling_never_oob() {
        let mut alloc = GeomSlotAllocator::new(16);
        let a = alloc.allocate(5);
        let b = alloc.allocate(5);
        let c = alloc.allocate(5);
        assert_eq!((a, b, c), (1, 6, 11));
        assert!(c + 5 <= 16);
        // Saturated: MUST return 0 (sentinel), NEVER an OOB slot >= 16!
        assert_eq!(alloc.allocate(1), 0);
        assert_eq!(alloc.allocate(10), 0);

        // Free `b` and `c` -> coalesces and rewinds tail!
        assert!(alloc.free(b, 5));
        assert!(alloc.free(c, 5));
        assert_eq!(alloc.allocate(10), 6);
        // Double-free rejected cleanly.
        assert!(!alloc.free(a, 0));
        assert!(alloc.free(a, 5));
        assert!(!alloc.free(a, 5));
    }

    #[test]
    fn dred_rtas_va_formatter_matches_exact_buffer_and_offset() {
        let ranges = [
            ("unpack_ring", 0x4_0000_0000u64, 64u64 << 20),
            ("geom_table_t252", 0x4_1000_0000u64, 2u64 << 20),
        ];
        assert_eq!(format_rtas_va_hit(0, &ranges), "");
        assert_eq!(format_rtas_va_hit(0x3_ffff_fff0, &ranges), "");
        assert_eq!(
            format_rtas_va_hit(0x4_0000_1234, &ranges),
            "; in RTAS unpack_ring (+0x1234 of 0x4000000)"
        );
        assert_eq!(
            format_rtas_va_hit(0x4_1001_0000, &ranges),
            "; in RTAS geom_table_t252 (+0x10000 of 0x200000)"
        );
        // Exclusive end boundary must not match.
        assert_eq!(format_rtas_va_hit(0x4_0400_0000, &ranges), "");
    }

    #[test]
    fn rtas_bank_64_slots_double_buffered_retirement() {
        let mut bank = RtasBank::new();
        assert_eq!(RTAS_BANK_SLOTS, 64);
        assert_eq!(bank.free_count(), 63);
        assert_eq!(bank.lookup_slot(0x10_0000_0000), 0);
        assert_eq!(bank.lookup_gpuva(0x10_0000_0000), 0);

        // Assign initial TLAS -> slot 1.
        let s1 = bank.assign(0x20_0000_0100, 0xA000_0100);
        assert_eq!(s1, 1);
        assert_eq!(bank.lookup_slot(0x20_0000_0100), 1);
        assert_eq!(bank.lookup_gpuva(0x20_0000_0100), 0xA000_0100);
        assert_eq!(bank.free_count(), 62);

        // Rebuild same TLAS -> double-buffered fresh slot 2, old slot 1 queued for retirement.
        let s2 = bank.assign(0x20_0000_0100, 0xA000_0200);
        assert_eq!(s2, 2);
        assert_eq!(bank.lookup_slot(0x20_0000_0100), 2);
        assert_eq!(bank.lookup_gpuva(0x20_0000_0100), 0xA000_0200);
        assert_eq!(bank.retired_in_flight_count(), 1);
        assert_eq!(bank.free_count(), 61);

        // Commit flight fence 10 -> not reclaimed at fence 9, reclaimed at fence 10.
        bank.commit_flight(10);
        assert_eq!(bank.reclaim(9), 0);
        assert_eq!(bank.free_count(), 61);
        assert_eq!(bank.reclaim(10), 1);
        assert_eq!(bank.free_count(), 62);
        assert_eq!(bank.retired_in_flight_count(), 0);

        // Null TLAS update releases active slot 2 to retirement and returns slot 0.
        assert_eq!(bank.assign(0x20_0000_0100, 0), 0);
        assert_eq!(bank.lookup_slot(0x20_0000_0100), 0);
        assert_eq!(bank.lookup_gpuva(0x20_0000_0100), 0);
        bank.commit_flight(11);
        assert_eq!(bank.reclaim(11), 1);
        assert_eq!(bank.free_count(), 63);
    }

    #[test]
    fn rt_mode_off_fast_noop_zero_allocations() {
        // Under default `VICTORY_RT_MODE=off`, all lookup/hook/telemetry paths are O(1) no-ops
        // with zero DXR runtime or GPU sub-heap allocations.
        if rt_mode() == RtMode::Off {
            assert_eq!(lookup_pc_tlas_gpuva(0x20_0000_0100), 0);
            assert_eq!(lookup_tlas_slot(0x20_0000_0100), 0);
            assert_eq!(geom_table_gpuva(), 0);
            assert_eq!(null_tlas_gpuva(), 0);
            unsafe {
                record_build_batched(0, 1, std::ptr::null());
                record_rehydrate_batched(0, 1, std::ptr::null(), std::ptr::null());
            }
            record_copy_as(0, 0x1000, 0x2000, 1);
            line(10.0);
            #[cfg(windows)]
            {
                commit_flights(Vec::new(), 1);
                reclaim(1);
                reclaim_sync(Vec::new(), 1);
                cancel_flight(ListRtasFlight::default());
                assert!(
                    DXR_RUNTIME
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_none(),
                    "RtMode::Off must allocate ZERO DxrRuntime resources"
                );
                assert!(
                    !registry()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .has_subheap(),
                    "RtMode::Off must allocate ZERO DXR sub-heap chunks"
                );
            }
        }
    }

    #[cfg(windows)]
    mod gpu_tests {
        use super::*;
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_12_1};
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        struct ComputeRig {
            device: ID3D12Device,
            queue: ID3D12CommandQueue,
            allocator: ID3D12CommandAllocator,
            list: ID3D12GraphicsCommandList,
            fence: ID3D12Fence,
            event: HANDLE,
            fence_val: u64,
            info_queue: Option<ID3D12InfoQueue>,
        }

        impl Drop for ComputeRig {
            fn drop(&mut self) {
                unsafe {
                    let _ = CloseHandle(self.event);
                }
            }
        }

        impl ComputeRig {
            fn new(prefer_hw: bool) -> Option<Self> {
                unsafe {
                    let mut dbg: Option<ID3D12Debug> = None;
                    if D3D12GetDebugInterface(&mut dbg).is_ok()
                        && let Some(d) = dbg
                    {
                        d.EnableDebugLayer();
                    }
                    let mut device: Option<ID3D12Device> = None;
                    if prefer_hw {
                        // Prefer first hardware adapter supporting DXR 1.1.
                        if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() {
                            let mut idx = 0u32;
                            while let Ok(adapter) = factory.EnumAdapters1(idx) {
                                idx += 1;
                                if let Ok(desc) = adapter.GetDesc1()
                                    && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0
                                {
                                    continue;
                                }
                                let mut cand: Option<ID3D12Device> = None;
                                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_1, &mut cand).is_ok()
                                    && let Some(d) = cand
                                {
                                    if dxr_1_1_supported(&d) {
                                        device = Some(d);
                                        break;
                                    }
                                    if device.is_none() {
                                        device = Some(d);
                                    }
                                }
                            }
                        }
                        if device.is_none() {
                            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                        }
                    } else {
                        let adapter = crate::host::warp_adapter().ok()?;
                        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                    }
                    let device = device?;
                    let info_queue = device.cast::<ID3D12InfoQueue>().ok();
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
                    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                    let event = CreateEventW(None, false, false, None).ok()?;
                    Some(Self {
                        device,
                        queue,
                        allocator,
                        list,
                        fence,
                        event,
                        fence_val: 0,
                        info_queue,
                    })
                }
            }

            fn assert_no_debug_errors(&self, step: &str) {
                let Some(iq) = &self.info_queue else {
                    return;
                };
                unsafe {
                    let count = iq.GetNumStoredMessages();
                    let mut errs = Vec::new();
                    for i in 0..count {
                        let mut len = 0usize;
                        if iq.GetMessage(i, None, &mut len).is_ok() && len > 0 {
                            let mut buf = vec![0u64; len.div_ceil(8)];
                            if iq
                                .GetMessage(i, Some(buf.as_mut_ptr().cast()), &mut len)
                                .is_ok()
                            {
                                let msg = &*(buf.as_ptr().cast::<D3D12_MESSAGE>());
                                if msg.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                                    || msg.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                                {
                                    let text = std::ffi::CStr::from_ptr(msg.pDescription.cast())
                                        .to_string_lossy()
                                        .into_owned();
                                    errs.push(text);
                                }
                            }
                        }
                    }
                    iq.ClearStoredMessages();
                    assert!(errs.is_empty(), "D3D12 debug errors at {step}: {errs:#?}");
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
                    Width: size.max(256),
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                    ..Default::default()
                };
                let mut res: Option<ID3D12Resource> = None;
                unsafe {
                    self.device
                        .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
                        .expect("CreateCommittedResource");
                }
                res.unwrap()
            }

            fn upload_bytes(&self, bytes: &[u8]) -> ID3D12Resource {
                let buf = self.make_buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    bytes.len() as u64,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                unsafe {
                    let mut p = std::ptr::null_mut();
                    buf.Map(0, None, Some(&mut p)).expect("Map upload");
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
                    buf.Unmap(0, None);
                }
                buf
            }

            fn readback_bytes(&self, buf: &ID3D12Resource, len: usize) -> Vec<u8> {
                let mut out = vec![0u8; len];
                unsafe {
                    let mut p = std::ptr::null_mut();
                    buf.Map(0, None, Some(&mut p)).expect("Map readback");
                    std::ptr::copy_nonoverlapping(p.cast::<u8>(), out.as_mut_ptr(), len);
                    buf.Unmap(0, None);
                }
                out
            }

            fn execute_and_wait(&mut self) {
                unsafe {
                    self.list.Close().expect("Close list");
                    let cl: ID3D12CommandList = self.list.cast().unwrap();
                    self.queue.ExecuteCommandLists(&[Some(cl)]);
                    self.fence_val += 1;
                    self.queue.Signal(&self.fence, self.fence_val).expect("Signal");
                    if self.fence.GetCompletedValue() < self.fence_val {
                        self.fence
                            .SetEventOnCompletion(self.fence_val, self.event)
                            .expect("SetEventOnCompletion");
                        WaitForSingleObject(self.event, INFINITE);
                    }
                    assert!(
                        self.device.GetDeviceRemovedReason().is_ok(),
                        "device removed during GPU test"
                    );
                    self.allocator.Reset().expect("Reset allocator");
                    self.list.Reset(&self.allocator, None).expect("Reset list");
                }
            }

            fn transition(
                &self,
                res: &ID3D12Resource,
                before: D3D12_RESOURCE_STATES,
                after: D3D12_RESOURCE_STATES,
            ) {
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
                unsafe {
                    self.list.ResourceBarrier(&[barrier]);
                }
            }

            fn uav_barrier(&self) {
                let barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                };
                unsafe {
                    self.list.ResourceBarrier(&[barrier]);
                }
            }

            fn make_compute_pso(&self, bytecode: &[u8]) -> (ID3D12RootSignature, ID3D12PipelineState) {
                unsafe {
                    let rs: ID3D12RootSignature = self
                        .device
                        .CreateRootSignature(0, bytecode)
                        .expect("CreateRootSignature from shader blob");
                    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytecode.as_ptr().cast(),
                            BytecodeLength: bytecode.len(),
                        },
                        ..Default::default()
                    };
                    let pso: ID3D12PipelineState = self
                        .device
                        .CreateComputePipelineState(&desc)
                        .expect("CreateComputePipelineState");
                    std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
                    (rs, pso)
                }
            }
        }

        fn run_unpack_test_on(mut rig: ComputeRig, label: &str) {
            let vb_bc = compile_cs_5_1_strict(RTAS_UNPACK_HLSL, windows::core::s!("unpack_vertices"))
                .expect("FXC compile unpack_vertices");
            let ib_bc = compile_cs_5_1_strict(RTAS_UNPACK_HLSL, windows::core::s!("unpack_indices"))
                .expect("FXC compile unpack_indices");
            let (vb_rs, vb_pso) = rig.make_compute_pso(&vb_bc);
            let (ib_rs, ib_pso) = rig.make_compute_pso(&ib_bc);

            // 1. Verify vfmt=16 across all 3 axisPerm values (0, 1, 2) with 16-byte stride at 0.0 ULP!
            let test_verts: [(u32, u32); 4] = [
                (0x1234_5678, 0xABCD_EF01),
                (0xFFFF_FFFF, 0xFFFF_FFFF),
                (0x0000_0000, 0x0000_0000),
                (0x0080_015A, 0x7F01_BEEF),
            ];
            let origin = [-123.75f32, 42.125f32, 999.5f32];
            let scale = [0.00012207031f32, 0.00024414063f32, 0.015625f32];

            for axis_perm in 0u32..3u32 {
                let mut src_bytes = Vec::new();
                // 32B quantizer header at offset 0 (VB starts at offset 32).
                for &f in &origin {
                    src_bytes.extend_from_slice(&f.to_le_bytes());
                }
                src_bytes.extend_from_slice(&axis_perm.to_le_bytes());
                for &f in &scale {
                    src_bytes.extend_from_slice(&f.to_le_bytes());
                }
                src_bytes.extend_from_slice(&0u32.to_le_bytes());
                assert_eq!(src_bytes.len(), 32);
                // 4 vertices at stride 16 (8B payload + 8B trailing attrs).
                for &(w0, w1) in &test_verts {
                    src_bytes.extend_from_slice(&w0.to_le_bytes());
                    src_bytes.extend_from_slice(&w1.to_le_bytes());
                    src_bytes.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
                    src_bytes.extend_from_slice(&0xCAFE_BABEu32.to_le_bytes());
                }

                let src = rig.upload_bytes(&src_bytes);
                let out_bytes = test_verts.len() * 12;
                let dst = rig.make_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    out_bytes as u64,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let rb = rig.make_buffer(
                    D3D12_HEAP_TYPE_READBACK,
                    out_bytes as u64,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );

                let params: [u32; 8] = [
                    test_verts.len() as u32,
                    dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED,
                    16, // stride
                    32, // src_offset (header at 0)
                    0,  // dst_offset
                    0,
                    0,
                    0,
                ];
                unsafe {
                    rig.list.SetComputeRootSignature(&vb_rs);
                    rig.list.SetPipelineState(&vb_pso);
                    rig.list
                        .SetComputeRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
                    rig.list
                        .SetComputeRootShaderResourceView(1, src.GetGPUVirtualAddress());
                    rig.list
                        .SetComputeRootUnorderedAccessView(2, dst.GetGPUVirtualAddress());
                    rig.list.Dispatch(1, 1, 1);
                }
                rig.transition(
                    &dst,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                unsafe {
                    rig.list.CopyBufferRegion(&rb, 0, &dst, 0, out_bytes as u64);
                }
                rig.execute_and_wait();
                rig.assert_no_debug_errors("unpack_vertices vfmt=16");

                let got = rig.readback_bytes(&rb, out_bytes);
                for (i, &(w0, w1)) in test_verts.iter().enumerate() {
                    let expected = cpu_decode_vfmt16(origin, axis_perm, scale, w0, w1);
                    for c in 0..3 {
                        let off = i * 12 + c * 4;
                        let actual = f32::from_le_bytes(got[off..off + 4].try_into().unwrap());
                        assert_eq!(
                            actual.to_bits(),
                            expected[c].to_bits(),
                            "{label}: vfmt=16 0.0 ULP mismatch axis_perm={axis_perm} vert={i} comp={c}: got {actual} ({:#x}) expected {} ({:#x})",
                            actual.to_bits(),
                            expected[c],
                            expected[c].to_bits()
                        );
                    }
                }
            }

            // 2. Verify ifmt=53 meshlet IB + bit15 winding swap (odd count = 5 tris, 2 clusters).
            // Header: numClusters=2, numTriDwords=5 -> prim_base = 12 + 32 = 44, vert_table_base = 44 + 20 = 64.
            // Cluster 0: vertOff = 0 (verts [10, 20, 30, 40, 50])
            // Cluster 1: vertOff = 5 (verts [100, 200, 300, 400, 500])
            let mut meshlet_bytes = Vec::new();
            let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
            push_u32(&mut meshlet_bytes, 2); // numClusters
            push_u32(&mut meshlet_bytes, 5); // numTriDwords
            push_u32(&mut meshlet_bytes, 0); // pad
            // Cluster 0 header (16B): c0=0, c1=0
            for _ in 0..4 {
                push_u32(&mut meshlet_bytes, 0);
            }
            // Cluster 1 header (16B): c0=0, c1=5
            push_u32(&mut meshlet_bytes, 0);
            push_u32(&mut meshlet_bytes, 5);
            push_u32(&mut meshlet_bytes, 0);
            push_u32(&mut meshlet_bytes, 0);
            assert_eq!(meshlet_bytes.len(), 44);
            let pack_tri = |cid: u32, i0: u32, i1: u32, i2: u32| {
                (cid << 21) | ((i2 & 0x7F) << 14) | ((i1 & 0x7F) << 7) | (i0 & 0x7F)
            };
            push_u32(&mut meshlet_bytes, pack_tri(0, 0, 1, 2)); // 10, 20, 30
            push_u32(&mut meshlet_bytes, pack_tri(0, 2, 3, 4)); // 30, 40, 50
            push_u32(&mut meshlet_bytes, pack_tri(1, 0, 1, 2)); // 100, 200, 300
            push_u32(&mut meshlet_bytes, pack_tri(1, 1, 3, 4)); // 200, 400, 500
            push_u32(&mut meshlet_bytes, pack_tri(1, 4, 2, 0)); // 500, 300, 100
            assert_eq!(meshlet_bytes.len(), 64);
            let vert_table: [u16; 10] = [10, 20, 30, 40, 50, 100, 200, 300, 400, 500];
            for &v in &vert_table {
                meshlet_bytes.extend_from_slice(&v.to_le_bytes());
            }
            while meshlet_bytes.len() % 4 != 0 {
                meshlet_bytes.push(0);
            }

            let expected_no_swap: [[u16; 3]; 5] = [
                [10, 20, 30],
                [30, 40, 50],
                [100, 200, 300],
                [200, 400, 500],
                [500, 300, 100],
            ];
            for swap in [false, true] {
                let src = rig.upload_bytes(&meshlet_bytes);
                let out_bytes = 32usize; // 5 tris = 30B, aligned up to 32B
                let dst = rig.make_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    out_bytes as u64,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let rb = rig.make_buffer(
                    D3D12_HEAP_TYPE_READBACK,
                    out_bytes as u64,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let params: [u32; 8] = [5, 0, u32::from(swap), 0, 0, 0, 0, 0];
                unsafe {
                    rig.list.SetComputeRootSignature(&ib_rs);
                    rig.list.SetPipelineState(&ib_pso);
                    rig.list
                        .SetComputeRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
                    rig.list
                        .SetComputeRootShaderResourceView(1, src.GetGPUVirtualAddress());
                    rig.list
                        .SetComputeRootUnorderedAccessView(2, dst.GetGPUVirtualAddress());
                    rig.list.Dispatch(1, 1, 1);
                }
                rig.transition(
                    &dst,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                unsafe {
                    rig.list.CopyBufferRegion(&rb, 0, &dst, 0, out_bytes as u64);
                }
                rig.execute_and_wait();
                rig.assert_no_debug_errors("unpack_indices ifmt=53");

                let got = rig.readback_bytes(&rb, 30);
                for (t, exp) in expected_no_swap.iter().enumerate() {
                    let want = if swap { [exp[2], exp[1], exp[0]] } else { *exp };
                    let a0 = u16::from_le_bytes([got[t * 6], got[t * 6 + 1]]);
                    let a1 = u16::from_le_bytes([got[t * 6 + 2], got[t * 6 + 3]]);
                    let a2 = u16::from_le_bytes([got[t * 6 + 4], got[t * 6 + 5]]);
                    assert_eq!(
                        [a0, a1, a2], want,
                        "{label}: ifmt=53 mismatch tri={t} swap={swap}"
                    );
                }
            }
        }

        #[test]
        fn rtas_unpack_hlsl_zero_ulp_and_meshlet_bit15_on_gpu() {
            if let Some(warp) = ComputeRig::new(false) {
                run_unpack_test_on(warp, "WARP");
            }
            if let Some(hw) = ComputeRig::new(true) {
                run_unpack_test_on(hw, "HW");
            }
        }

        fn run_tlas_patch_test_on(mut rig: ComputeRig, label: &str) {
            let bc = compile_cs_5_1_strict(TLAS_PATCH_HLSL, windows::core::s!("patch_instances"))
                .expect("FXC compile patch_instances");
            let (rs, pso) = rig.make_compute_pso(&bc);

            let mut reg = RtasRegistry::default();
            let va_a = 0x10_1234_5600u64;
            let va_b = 0x18_ABCD_EF00u64;
            let va_unmapped = 0x1F_9999_9900u64;
            reg.insert(va_a, 0x0000_7000_0010_0100, 17, true, 4096, false);
            reg.insert(va_b, 0x0000_7000_0020_0300, 42, false, 8192, false);

            let table = reg.build_gpu_hash_table(32);
            let table_bytes: Vec<u8> = unsafe {
                std::slice::from_raw_parts(
                    table.as_ptr().cast::<u8>(),
                    table.len() * size_of::<TlasHashEntry>(),
                )
                .to_vec()
            };

            // 5 instances: mapped A, unmapped, null (0), mapped B (with Xbox-private high flag bits 0xF0),
            // and mapped A with a NaN transform (must be zeroed & deactivated!).
            // Each carries distinct InstanceContributionToHitGroupIndex at +0x34!
            let cases: [(u64, u32, u64, u32, bool); 5] = [
                (va_a, 0x0500_1234, 0x0000_7000_0010_0100, 17, false),
                (va_unmapped, 0x0300_5678, 0, 0, false),
                (0, 0x0100_9ABC, 0, 0, false),
                (va_b, 0xF700_DEF0, 0x0000_7000_0020_0300, 42, false),
                (va_a, 0x0500_4321, 0, 0, true),
            ];
            let mut src_inst_bytes = vec![0u8; cases.len() * 64];
            for (i, &(va, hit_group_and_flags, _, _, inject_nan)) in cases.iter().enumerate() {
                let base = i * 64;
                // Identity 3x4 with unique translation per instance.
                let xform: [f32; 12] = [
                    if inject_nan { f32::NAN } else { 1.0 }, 0.0, 0.0, (i as f32) * 10.0,
                    0.0, 1.0, 0.0, (i as f32) * 20.0,
                    0.0, 0.0, 1.0, (i as f32) * 30.0,
                ];
                for (k, &f) in xform.iter().enumerate() {
                    src_inst_bytes[base + k * 4..base + k * 4 + 4].copy_from_slice(&f.to_le_bytes());
                }
                let id_mask: u32 = 0xFF00_0000 | (i as u32 + 1);
                src_inst_bytes[base + 48..base + 52].copy_from_slice(&id_mask.to_le_bytes());
                src_inst_bytes[base + 52..base + 56]
                    .copy_from_slice(&hit_group_and_flags.to_le_bytes());
                src_inst_bytes[base + 56..base + 64].copy_from_slice(&va.to_le_bytes());
            }

            let src_inst = rig.upload_bytes(&src_inst_bytes);
            let tbl_buf = rig.upload_bytes(&table_bytes);
            let dst_inst = rig.make_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                src_inst_bytes.len() as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let dst_geom = rig.make_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                (cases.len() * 4) as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let rb_inst = rig.make_buffer(
                D3D12_HEAP_TYPE_READBACK,
                src_inst_bytes.len() as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let rb_geom = rig.make_buffer(
                D3D12_HEAP_TYPE_READBACK,
                (cases.len() * 4) as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );

            let params: [u32; 4] = [
                cases.len() as u32,
                (table.len() - 1) as u32,
                table.len().min(64) as u32,
                0,
            ];
            unsafe {
                rig.list.SetComputeRootSignature(&rs);
                rig.list.SetPipelineState(&pso);
                rig.list
                    .SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                rig.list
                    .SetComputeRootShaderResourceView(1, src_inst.GetGPUVirtualAddress());
                rig.list
                    .SetComputeRootShaderResourceView(2, tbl_buf.GetGPUVirtualAddress());
                rig.list
                    .SetComputeRootUnorderedAccessView(3, dst_inst.GetGPUVirtualAddress());
                rig.list
                    .SetComputeRootUnorderedAccessView(4, dst_geom.GetGPUVirtualAddress());
                rig.list.Dispatch(1, 1, 1);
            }
            rig.transition(
                &dst_inst,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            rig.transition(
                &dst_geom,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            unsafe {
                rig.list
                    .CopyBufferRegion(&rb_inst, 0, &dst_inst, 0, src_inst_bytes.len() as u64);
                rig.list
                    .CopyBufferRegion(&rb_geom, 0, &dst_geom, 0, (cases.len() * 4) as u64);
            }
            rig.execute_and_wait();
            rig.assert_no_debug_errors("patch_instances");

            let out_inst = rig.readback_bytes(&rb_inst, src_inst_bytes.len());
            let out_geom = rig.readback_bytes(&rb_geom, cases.len() * 4);
            for (i, &(_, _, want_pc_va, want_geom, inject_nan)) in cases.iter().enumerate() {
                let base = i * 64;
                if inject_nan {
                    // Non-finite transform MUST be zeroed and deactivated!
                    assert!(out_inst[base..base + 48].iter().all(|&b| b == 0));
                    assert_eq!(out_inst[base + 51], 0, "{label}: NaN instance mask must be 0");
                } else {
                    // Transform3x4 (0..48) and InstanceID (48..51) preserved bit-for-bit.
                    assert_eq!(
                        &out_inst[base..base + 51],
                        &src_inst_bytes[base..base + 51],
                        "{label}: instance {i} transform/InstanceID mutated!"
                    );
                    let want_mask = if want_pc_va == 0 { 0u8 } else { src_inst_bytes[base + 51] };
                    assert_eq!(
                        out_inst[base + 51], want_mask,
                        "{label}: instance {i} InstanceMask mismatch (unmapped MUST zero mask!)"
                    );
                }
                // InstanceContributionToHitGroupIndex (52..55) preserved bit-for-bit;
                // Flags (byte 55) strips Xbox-private high bits 0xF0 while preserving PC bits 0x0F!
                assert_eq!(
                    &out_inst[base + 52..base + 55],
                    &src_inst_bytes[base + 52..base + 55],
                    "{label}: instance {i} InstanceContributionToHitGroupIndex mutated!"
                );
                assert_eq!(
                    out_inst[base + 55],
                    src_inst_bytes[base + 55] & 0x0F,
                    "{label}: instance {i} InstanceFlags PC mask mismatch"
                );
                let got_pc_va =
                    u64::from_le_bytes(out_inst[base + 56..base + 64].try_into().unwrap());
                let got_geom = u32::from_le_bytes(out_geom[i * 4..i * 4 + 4].try_into().unwrap());
                assert_eq!(got_pc_va, want_pc_va, "{label}: instance {i} pc_va mismatch");
                assert_eq!(got_geom, want_geom, "{label}: instance {i} geom_base mismatch");
            }
        }

        #[test]
        fn tlas_patch_hlsl_mapped_unmapped_and_geom_base_on_gpu() {
            if let Some(warp) = ComputeRig::new(false) {
                run_tlas_patch_test_on(warp, "WARP");
            }
            if let Some(hw) = ComputeRig::new(true) {
                run_tlas_patch_test_on(hw, "HW");
            }
        }

        #[test]
        fn rtas_unpack_hlsl_bounds_nan_and_oob_index_sanitization_on_gpu() {
            let Some(mut rig) = ComputeRig::new(true).or_else(|| ComputeRig::new(false)) else {
                return;
            };
            let vb_bc = compile_cs_5_1_strict(RTAS_UNPACK_HLSL, windows::core::s!("unpack_vertices"))
                .expect("FXC compile unpack_vertices");
            let ib_bc = compile_cs_5_1_strict(RTAS_UNPACK_HLSL, windows::core::s!("unpack_indices"))
                .expect("FXC compile unpack_indices");
            let (vb_rs, vb_pso) = rig.make_compute_pso(&vb_bc);
            let (ib_rs, ib_pso) = rig.make_compute_pso(&ib_bc);

            // 1. NaN/Inf vfmt=16 header + OOB vertex read must sanitize cleanly to finite 0.0f.
            let mut vb_src_bytes = Vec::new();
            for f in [f32::NAN, f32::INFINITY, -f32::INFINITY] {
                vb_src_bytes.extend_from_slice(&f.to_le_bytes());
            }
            vb_src_bytes.extend_from_slice(&2u32.to_le_bytes()); // axis_perm=2
            for f in [1.0f32, 1.0f32, 1.0f32] {
                vb_src_bytes.extend_from_slice(&f.to_le_bytes());
            }
            vb_src_bytes.extend_from_slice(&0u32.to_le_bytes());
            vb_src_bytes.extend_from_slice(&0x0001_0001u32.to_le_bytes());
            vb_src_bytes.extend_from_slice(&0x0001_0001u32.to_le_bytes());
            // Only 1 vertex present (40B total); request 2 vertices with src_buf_bytes=40!
            let vb_src = rig.upload_bytes(&vb_src_bytes);
            let vb_dst = rig.make_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let vb_rb = rig.make_buffer(
                D3D12_HEAP_TYPE_READBACK,
                64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let vb_params: [u32; 8] = [
                2,
                dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED,
                8,
                32,
                0,
                vb_src_bytes.len() as u32,
                2,
                0,
            ];
            unsafe {
                rig.list.SetComputeRootSignature(&vb_rs);
                rig.list.SetPipelineState(&vb_pso);
                rig.list.SetComputeRoot32BitConstants(0, 8, vb_params.as_ptr().cast(), 0);
                rig.list.SetComputeRootShaderResourceView(1, vb_src.GetGPUVirtualAddress());
                rig.list.SetComputeRootUnorderedAccessView(2, vb_dst.GetGPUVirtualAddress());
                rig.list.Dispatch(1, 1, 1);
            }
            rig.transition(&vb_dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            unsafe {
                rig.list.CopyBufferRegion(&vb_rb, 0, &vb_dst, 0, 24);
            }
            rig.execute_and_wait();
            rig.assert_no_debug_errors("unpack_vertices NaN/OOB sanitization");
            let vb_got = rig.readback_bytes(&vb_rb, 24);
            for i in 0..6 {
                let v = f32::from_le_bytes(vb_got[i * 4..i * 4 + 4].try_into().unwrap());
                assert!(v.is_finite() && v == 0.0, "expected finite 0.0 at float {i}, got {v}");
            }

            // 2. Corrupt meshlet IB header (num_clusters=0x1FFFF > 2048) + OOB R16_UINT index >= max_vertex_count
            //    must emit degenerate (0,0,0) triangles with 0 GPU faults!
            let bad_meshlet: [u32; 4] = [0x0001_FFFF, 999999, 0, 0];
            let bad_meshlet_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(bad_meshlet.as_ptr().cast::<u8>(), size_of_val(&bad_meshlet))
            };
            let ib_src_mesh = rig.upload_bytes(bad_meshlet_bytes);
            let bad_u16_indices: [u16; 6] = [0, 1, 2, 0, 1, 99]; // tri 0 valid (<3), tri 1 OOB (99 >= 3)!
            let bad_u16_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(bad_u16_indices.as_ptr().cast::<u8>(), size_of_val(&bad_u16_indices))
            };
            let ib_src_u16 = rig.upload_bytes(bad_u16_bytes);
            let ib_dst = rig.make_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let ib_rb = rig.make_buffer(
                D3D12_HEAP_TYPE_READBACK,
                64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let p_mesh: [u32; 8] = [1, 0, 0, 0, 0, bad_meshlet_bytes.len() as u32, 3, 0];
            let p_u16: [u32; 8] = [2, 1, 0, 0, 16, bad_u16_bytes.len() as u32, 3, 0];
            unsafe {
                rig.list.SetComputeRootSignature(&ib_rs);
                rig.list.SetPipelineState(&ib_pso);
                rig.list.SetComputeRoot32BitConstants(0, 8, p_mesh.as_ptr().cast(), 0);
                rig.list.SetComputeRootShaderResourceView(1, ib_src_mesh.GetGPUVirtualAddress());
                rig.list.SetComputeRootUnorderedAccessView(2, ib_dst.GetGPUVirtualAddress());
                rig.list.Dispatch(1, 1, 1);

                rig.list.SetComputeRoot32BitConstants(0, 8, p_u16.as_ptr().cast(), 0);
                rig.list.SetComputeRootShaderResourceView(1, ib_src_u16.GetGPUVirtualAddress());
                rig.list.SetComputeRootUnorderedAccessView(2, ib_dst.GetGPUVirtualAddress());
                rig.list.Dispatch(1, 1, 1);
            }
            rig.transition(&ib_dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            unsafe {
                rig.list.CopyBufferRegion(&ib_rb, 0, &ib_dst, 0, 32);
            }
            rig.execute_and_wait();
            rig.assert_no_debug_errors("unpack_indices corrupt meshlet + OOB vertex index sanitization");
            let ib_got = rig.readback_bytes(&ib_rb, 32);
            // Meshlet triangle at offset 0 -> degenerate (0,0,0).
            assert_eq!(&ib_got[0..6], &[0u8; 6]);
            // R16_UINT tri 0 at offset 16 -> [0, 1, 2]; tri 1 (had index 99 >= 3) -> degenerate [0, 0, 0]!
            let t0 = [
                u16::from_le_bytes([ib_got[16], ib_got[17]]),
                u16::from_le_bytes([ib_got[18], ib_got[19]]),
                u16::from_le_bytes([ib_got[20], ib_got[21]]),
            ];
            let t1 = [
                u16::from_le_bytes([ib_got[22], ib_got[23]]),
                u16::from_le_bytes([ib_got[24], ib_got[25]]),
                u16::from_le_bytes([ib_got[26], ib_got[27]]),
            ];
            assert_eq!(t0, [0, 1, 2]);
            assert_eq!(t1, [0, 0, 0]);
        }

        #[test]
        fn dxr_1_1_live_blas_tlas_compact_smoke_test() {
            let Some(mut rig) = ComputeRig::new(true) else {
                eprintln!("no hardware D3D12 device available; skipping live DXR 1.1 smoke test");
                return;
            };
            let tier = query_raytracing_tier(&rig.device);
            eprintln!("DXR OPTIONS5 RaytracingTier = {}", tier.0);
            if !dxr_1_1_supported(&rig.device) {
                eprintln!("hardware adapter lacks DXR Tier 1.1; skipping live BLAS/TLAS smoke test");
                return;
            }
            assert!(
                tier.0 >= D3D12_RAYTRACING_TIER_1_1.0,
                "expected DXR Tier >= 1.1, got {}",
                tier.0
            );

            let device5: ID3D12Device5 = rig.device.cast().expect("ID3D12Device5");
            let list4: ID3D12GraphicsCommandList4 =
                rig.list.cast().expect("ID3D12GraphicsCommandList4");

            // 1. 1-triangle vertex buffer (R32G32B32_FLOAT).
            let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            let vb_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), size_of_val(&verts))
            };
            let vb = rig.upload_bytes(vb_bytes);

            let raw_geom = RawGeometryDesc::triangles(
                D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32,
                0,
                0,
                dxgi_fmt::R32G32B32_FLOAT,
                0,
                3,
                0,
                unsafe { vb.GetGPUVirtualAddress() },
                12,
            );
            let canon = canonicalize_geometry_desc(&raw_geom);
            let d3d_geom = to_d3d12_geometry_desc(&canon.desc);

            let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
                    | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: &d3d_geom,
                },
            };
            let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            unsafe {
                device5.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info);
            }
            assert!(blas_info.ResultDataMaxSizeInBytes > 0);
            assert!(blas_info.ScratchDataSizeInBytes > 0);

            // Verify lazy sub-heap allocates NOTHING for RtMode::Off, then allocates GPU-only DEFAULT for RtMode::Hw.
            let mut reg = RtasRegistry::new(64 << 20);
            assert!(
                reg.allocate_as_for_mode(RtMode::Off, &rig.device, blas_info.ResultDataMaxSizeInBytes)
                    .is_none()
            );
            assert!(!reg.has_subheap());

            let blas_slice = reg
                .allocate_as_for_mode(RtMode::Hw, &rig.device, blas_info.ResultDataMaxSizeInBytes)
                .expect("allocate BLAS in GPU-only DEFAULT sub-heap");
            assert!(reg.has_subheap());
            assert_eq!(blas_slice.pc_gpuva % AS_ALIGN, 0);

            let title_blas_va = 0x10_0001_0000u64;
            let gbase = reg.alloc_geom_base(1);
            reg.insert(
                title_blas_va,
                blas_slice.pc_gpuva,
                gbase,
                false,
                blas_slice.size,
                false,
            );
            reg.attach_slice(title_blas_va, blas_slice);

            let scratch = rig.make_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                blas_info.ScratchDataSizeInBytes.max(65536),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let postbuild_uav = rig.make_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                256,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let postbuild_rb = rig.make_buffer(
                D3D12_HEAP_TYPE_READBACK,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );

            // 2. Build 1-triangle BLAS + emit COMPACTED_SIZE.
            let blas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: blas_slice.pc_gpuva,
                Inputs: blas_inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: unsafe { scratch.GetGPUVirtualAddress() },
            };
            let postbuild_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: unsafe { postbuild_uav.GetGPUVirtualAddress() },
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            };
            unsafe {
                list4.BuildRaytracingAccelerationStructure(&blas_desc, Some(&[postbuild_desc]));
            }
            rig.uav_barrier();
            rig.transition(
                &postbuild_uav,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            unsafe {
                rig.list.CopyBufferRegion(&postbuild_rb, 0, &postbuild_uav, 0, 8);
            }
            rig.execute_and_wait();
            rig.assert_no_debug_errors("BuildRaytracingAccelerationStructure(BLAS)");

            let compacted_bytes = rig.readback_bytes(&postbuild_rb, 8);
            let compacted_size = u64::from_le_bytes(compacted_bytes.try_into().unwrap());
            eprintln!(
                "DXR 1.1 1-tri BLAS: raw={} B, compacted={} B",
                blas_info.ResultDataMaxSizeInBytes, compacted_size
            );
            assert!(compacted_size > 0, "compacted BLAS size must be > 0");

            // 3. CopyRaytracingAccelerationStructure(COMPACT).
            let compact_slice = reg
                .allocate_as_for_mode(RtMode::Hw, &rig.device, compacted_size)
                .expect("allocate compacted BLAS slice");
            let list4: ID3D12GraphicsCommandList4 =
                rig.list.cast().expect("ID3D12GraphicsCommandList4");
            unsafe {
                list4.CopyRaytracingAccelerationStructure(
                    compact_slice.pc_gpuva,
                    blas_slice.pc_gpuva,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
                );
            }
            rig.uav_barrier();
            rig.execute_and_wait();
            rig.assert_no_debug_errors("CopyRaytracingAccelerationStructure(COMPACT)");

            let entry = reg
                .mark_compacted(
                    title_blas_va,
                    compact_slice.pc_gpuva,
                    compact_slice.size,
                    Some(compact_slice),
                )
                .unwrap();
            assert!(entry.compacted);
            assert_eq!(entry.pc_gpuva, compact_slice.pc_gpuva);

            // 4. Build 1-instance TLAS referencing the compacted BLAS.
            let inst = D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _bitfield1: 0xFF00_0001, // InstanceID=1, InstanceMask=0xFF
                _bitfield2: 0,           // HitGroup=0, Flags=NONE
                AccelerationStructure: compact_slice.pc_gpuva,
            };
            let inst_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts((&raw const inst).cast::<u8>(), size_of_val(&inst))
            };
            let inst_buf = rig.upload_bytes(inst_bytes);

            let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: unsafe { inst_buf.GetGPUVirtualAddress() },
                },
            };
            let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            unsafe {
                device5.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_info);
            }
            assert!(tlas_info.ResultDataMaxSizeInBytes > 0);

            let tlas_slice = reg
                .allocate_as_for_mode(RtMode::Hw, &rig.device, tlas_info.ResultDataMaxSizeInBytes)
                .expect("allocate TLAS slice");
            let tlas_scratch = rig.make_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                tlas_info.ScratchDataSizeInBytes.max(65536),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let tlas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: tlas_slice.pc_gpuva,
                Inputs: tlas_inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: unsafe { tlas_scratch.GetGPUVirtualAddress() },
            };
            let list4: ID3D12GraphicsCommandList4 =
                rig.list.cast().expect("ID3D12GraphicsCommandList4");
            unsafe {
                list4.BuildRaytracingAccelerationStructure(&tlas_desc, None);
            }
            rig.uav_barrier();
            rig.execute_and_wait();
            rig.assert_no_debug_errors("BuildRaytracingAccelerationStructure(TLAS)");

            let title_tlas_va = 0x20_0001_0000u64;
            let tlas_entry = reg.insert(
                title_tlas_va,
                tlas_slice.pc_gpuva,
                0,
                false,
                tlas_slice.size,
                true,
            );
            assert!(tlas_entry.is_tlas);
            assert_eq!(tlas_entry.pc_gpuva, tlas_slice.pc_gpuva);
            eprintln!(
                "DXR 1.1 smoke PASS: TLAS={} B, subheap_committed={} MiB",
                tlas_info.ResultDataMaxSizeInBytes,
                reg.subheap_committed_bytes() >> 20
            );
        }

        #[test]
        fn dxr_1_1_end_to_end_unpack_blas_compact_tlas_bank_on_hw() {
            let Some(mut rig) = ComputeRig::new(true) else {
                eprintln!("no hardware D3D12 device available; skipping end-to-end DXR 1.1 test");
                return;
            };
            if !dxr_1_1_supported(&rig.device) {
                eprintln!("hardware adapter lacks DXR Tier 1.1; skipping end-to-end DXR 1.1 test");
                return;
            }

            let mut rt = DxrRuntime::new(&rig.device).expect("DxrRuntime::new on DXR 1.1 HW");
            assert!(!rt.has_async_q(), "inline Q[0] rollback mode must not create Q[3]");
            assert_eq!(
                rt.q0_ring_bytes(),
                (UNPACK_RING_BYTES, SCRATCH_RING_BYTES),
                "VICTORY_RT_ASYNC_Q=0 rollback must keep full 64+64 MiB Q[0] rings"
            );
            assert_ne!(
                rt.null_tlas_gpuva(),
                0,
                "permanent 0-instance empty PC TLAS must be built on DXR 1.1 HW"
            );
            assert_eq!(rt.null_tlas_gpuva() % AS_ALIGN, 0);
            let mut reg = RtasRegistry::new(64 << 20);
            let mut bank = RtasBank::new();

            // 1. Construct a custom Rockstar vfmt=16 quantized VB (32B header at offset 0 + 3 verts at offset 32)
            //    and a meshlet-compressed ifmt=53 IB with bit15 winding swap.
            let origin = [0.0f32, 0.0f32, 0.0f32];
            let scale = [1.0f32, 1.0f32, 1.0f32];
            let axis_perm = 2u32; // identity (px, py, pz)
            let pack_v16 = |qx: u32, qy: u32, qz: u32| -> (u32, u32) {
                let w0 = ((qx & 0x00FF_FFFF) << 8) | (qy & 0xFF);
                let w1 = ((qy >> 8) & 0xFFFF) | ((qz & 0xFFFF) << 16);
                (w0, w1)
            };
            let mut vb_bytes = Vec::new();
            for &f in &origin {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
            vb_bytes.extend_from_slice(&axis_perm.to_le_bytes());
            for &f in &scale {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
            vb_bytes.extend_from_slice(&0u32.to_le_bytes());
            assert_eq!(vb_bytes.len(), 32);
            for (qx, qy, qz) in [(0u32, 0u32, 0u32), (2, 0, 0), (0, 2, 0)] {
                let (w0, w1) = pack_v16(qx, qy, qz);
                vb_bytes.extend_from_slice(&w0.to_le_bytes());
                vb_bytes.extend_from_slice(&w1.to_le_bytes());
            }
            let vb_buf = rig.upload_bytes(&vb_bytes);

            // 1-cluster, 1-triangle meshlet IB (`ifmt=53`): indices [0, 1, 2].
            let mut ib_bytes = Vec::new();
            let push_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
            push_u32(&mut ib_bytes, 1); // numClusters
            push_u32(&mut ib_bytes, 1); // numTriDwords
            push_u32(&mut ib_bytes, 0); // pad
            for _ in 0..4 {
                push_u32(&mut ib_bytes, 0); // cluster 0 header (vertOff = 0)
            }
            let tri_word = (0u32 << 21) | (2u32 << 14) | (1u32 << 7) | 0u32;
            push_u32(&mut ib_bytes, tri_word);
            for v in [0u16, 1u16, 2u16, 0u16] {
                ib_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let ib_buf = rig.upload_bytes(&ib_bytes);

            let title_blas_va = 0x10_1234_0000u64;
            let raw_geom = RawGeometryDesc::triangles(
                D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32,
                0,
                dxgi_fmt::R16_TYPELESS_MESHLET,
                dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED,
                3,
                3,
                0x10_5555_0000,
                0x10_6666_0020,
                0x8000 | 8, // bit15 winding swap + 8B stride
            );
            let resolved = ResolvedGeomInput {
                raw: raw_geom,
                vb_buf_gpuva: unsafe { vb_buf.GetGPUVirtualAddress() },
                vb_byte_off: 32,
                vb_buf_bytes: vb_bytes.len() as u32,
                vb_host_slot: 777,
                ib_buf_gpuva: unsafe { ib_buf.GetGPUVirtualAddress() },
                ib_byte_off: 0,
                ib_buf_bytes: ib_bytes.len() as u32,
                ib_host_slot: 888,
                transform_gpuva: 0,
            };

            // 2. Run RTAS_UNPACK_HLSL -> Enhanced Buffer Barrier -> BLAS -> EmitPostbuild(COMPACTED_SIZE) -> geom_table upload!
            let (blas_entry, did_dispatch) = rt.build_blas_resolved(
                &mut reg,
                RtMode::Hw,
                &rig.list,
                title_blas_va,
                &[resolved],
                true,
            );
            assert!(did_dispatch, "custom Rockstar vfmt=16/ifmt=53/bit15 must invoke unpack");
            let blas_entry = blas_entry.expect("BLAS built");
            assert_ne!(blas_entry.pc_gpuva, 0);
            assert!(!blas_entry.compacted);
            assert_eq!(blas_entry.geom_base, 1);

            rig.execute_and_wait();
            rig.assert_no_debug_errors("end-to-end unpack + BLAS + postbuild + geom_table");

            // 3. Commit & reclaim fence -> read COMPACTED_SIZE -> execute CopyRaytracingAccelerationStructure(COMPACT)!
            rt.commit_flight_at(1, 10);
            let (ready_added, _) = rt.reclaim_at(&mut reg, 1, 10);
            eprintln!("end-to-end DXR 1.1: ready_compacts={ready_added}");
            let compacted_count = rt.drain_compactions_on_list(&mut reg, RtMode::Hw, &rig.list, 6);
            if compacted_count > 0 {
                rig.execute_and_wait();
                rig.assert_no_debug_errors("end-to-end CopyRaytracingAccelerationStructure(COMPACT)");
                rt.commit_flight_at(2, 10);
                // Compaction fence landed at frame 10 -> old uncompacted BLAS slice MUST stay pinned (+4 frame grace)!
                let (_, freed_now) = rt.reclaim_at(&mut reg, 2, 10);
                assert_eq!(freed_now, 0, "uncompacted BLAS slice must NOT be freed before +4 frame grace");
                let (_, freed_early) = rt.reclaim_at(&mut reg, 2, 13);
                assert_eq!(freed_early, 0, "uncompacted BLAS slice must stay pinned at +3 frames");
                let post_compact = reg.get(title_blas_va).unwrap();
                assert!(post_compact.compacted);
                assert_ne!(post_compact.pc_gpuva, 0);
            }

            // 4. Build 1-instance TLAS referencing the Xbox 40-bit `title_blas_va` at +0x38
            //    via TLAS_PATCH_HLSL -> Enhanced Buffer Barrier -> BuildRaytracingAccelerationStructure(TLAS)
            //    -> RtasRegistry + 64-slot RtasBank!
            let xbox_inst = D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _bitfield1: 0xFF00_0001,
                _bitfield2: 0x0000_0042, // InstanceContributionToHitGroupIndex preserved bit-for-bit!
                AccelerationStructure: title_blas_va,
            };
            let inst_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    (&raw const xbox_inst).cast::<u8>(),
                    size_of_val(&xbox_inst),
                )
            };
            let src_inst_buf = rig.upload_bytes(inst_bytes);
            let title_tlas_va = 0x20_9999_0000u64;

            let (tlas_entry, bank_slot) = rt
                .build_tlas_resolved(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    title_tlas_va,
                    unsafe { src_inst_buf.GetGPUVirtualAddress() },
                    1,
                )
                .expect("TLAS built");
            assert!(tlas_entry.is_tlas);
            assert_ne!(tlas_entry.pc_gpuva, 0);
            assert_eq!(bank_slot, 1);
            assert_eq!(bank.lookup_slot(title_tlas_va), 1);
            assert_eq!(bank.lookup_gpuva(title_tlas_va), tlas_entry.pc_gpuva);

            // Also read back `blas_geom_base[0]` and `RtGeomRecord[geom_base]` from `geom_table` (`t252`)!
            let rb_base = rig.make_buffer(
                D3D12_HEAP_TYPE_READBACK,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let rb_rec = rig.make_buffer(
                D3D12_HEAP_TYPE_READBACK,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            unsafe {
                DxrRuntime::buffer_barrier(
                    &rig.list,
                    rt.geom_table_resource(),
                    D3D12_BARRIER_SYNC_ALL_SHADING,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                );
                rig.list
                    .CopyBufferRegion(&rb_base, 0, rt.geom_table_resource(), 0, 4);
                let rec_off = u64::from(RT_GEOM_RECORDS_OFFSET)
                    + u64::from(blas_entry.geom_base) * u64::from(RT_GEOM_RECORD_BYTES);
                rig.list.CopyBufferRegion(
                    &rb_rec,
                    0,
                    rt.geom_table_resource(),
                    rec_off,
                    size_of::<RtGeomRecord>() as u64,
                );
                DxrRuntime::buffer_barrier(
                    &rig.list,
                    rt.geom_table_resource(),
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_ALL_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                );
            }
            rig.execute_and_wait();
            rig.assert_no_debug_errors("end-to-end TLAS_PATCH + TLAS + geom_table readback");
            rt.commit_flight_at(3, 11);
            let _ = rt.reclaim_at(&mut reg, 3, 11);

            let got_base_bytes = rig.readback_bytes(&rb_base, 4);
            let got_base = u32::from_le_bytes(got_base_bytes.try_into().unwrap());
            assert_eq!(got_base, blas_entry.geom_base, "t252 blas_geom_base[0] mismatch");

            let got_rec_bytes = rig.readback_bytes(&rb_rec, size_of::<RtGeomRecord>());
            let got_rec: RtGeomRecord =
                unsafe { got_rec_bytes.as_ptr().cast::<RtGeomRecord>().read_unaligned() };
            assert_eq!(got_rec.vb_slot, 777);
            assert_eq!(got_rec.vb_off, 32);
            assert_eq!(got_rec.ib_slot, 888);
            assert_eq!(got_rec.ib_off, 0);
            assert_eq!(got_rec.stride_flags, 0x8000 | 8);
            assert_eq!(
                got_rec.formats,
                (dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED & 0xFFFF)
                    | ((dxgi_fmt::R16_TYPELESS_MESHLET & 0xFFFF) << 16)
            );
            assert_eq!(got_rec.vertex_count, 3);
            assert_eq!(got_rec.index_count, 3);

            // 5. Verify second TLAS build rotates 64-slot bank (slot 1 -> slot 2) and retires old slot cleanly.
            let (tlas_entry2, bank_slot2) = rt
                .build_tlas_resolved(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    title_tlas_va,
                    unsafe { src_inst_buf.GetGPUVirtualAddress() },
                    1,
                )
                .expect("second TLAS built");
            assert_eq!(bank_slot2, 2);
            assert_eq!(bank.lookup_slot(title_tlas_va), 2);
            assert_eq!(bank.lookup_gpuva(title_tlas_va), tlas_entry2.pc_gpuva);
            rig.execute_and_wait();
            rig.assert_no_debug_errors("end-to-end second TLAS + bank rotation");
            rt.commit_flight_at(4, 12);
            bank.commit_flight(4);
            assert_eq!(bank.reclaim(4), 1);
            // At frame 12 (+0 since 2nd TLAS, +2 since compaction), displaced TLAS + compacted BLAS stay pinned!
            let (_, freed_early) = rt.reclaim_at(&mut reg, 4, 12);
            assert_eq!(freed_early, 0);
            // At frame 14 (+4 since compaction at frame 10, +2 since 2nd TLAS at frame 12), both safely retire!
            let (_, freed_final) = rt.reclaim_at(&mut reg, 4, 14);
            let expected_freed = 1 + usize::from(compacted_count > 0);
            assert_eq!(freed_final, expected_freed);

            eprintln!(
                "DXR 1.1 end-to-end PASS on RX 6800: BLAS={:#x} (compacted={}), TLAS={:#x}, bank_slot={}, subheap={:.1} MiB",
                reg.get(title_blas_va).unwrap().pc_gpuva,
                reg.get(title_blas_va).unwrap().compacted,
                tlas_entry2.pc_gpuva,
                bank_slot2,
                reg.subheap_committed_bytes() as f64 / (1024.0 * 1024.0),
            );
        }

        #[test]
        fn dxr_1_1_async_q3_blas_compact_wait_tlas_and_skip_on_hw() {
            let Some(mut rig) = ComputeRig::new(true) else {
                eprintln!("no hardware D3D12 device available; skipping async Q[3] DXR 1.1 test");
                return;
            };
            if !dxr_1_1_supported(&rig.device) {
                eprintln!("hardware adapter lacks DXR Tier 1.1; skipping async Q[3] DXR 1.1 test");
                return;
            }

            let mut rt = DxrRuntime::new_with_async(&rig.device, true)
                .expect("DxrRuntime::new_with_async(true) on DXR 1.1 HW");
            assert!(rt.has_async_q(), "async compute Q[3] must initialize on DXR 1.1 HW");
            assert_eq!(
                rt.q0_ring_bytes(),
                (Q0_ASYNC_UNPACK_RING_BYTES, Q0_ASYNC_SCRATCH_RING_BYTES),
                "Q[3] enabled keeps total unpack+scratch VRAM identical (48+16 = 64 MiB each)"
            );
            let mut reg = RtasRegistry::new(64 << 20);
            let mut bank = RtasBank::new();

            // 1. Custom Rockstar vfmt=16 quantized VB + meshlet ifmt=53 IB with bit15 winding swap.
            let origin = [0.0f32, 0.0f32, 0.0f32];
            let scale = [1.0f32, 1.0f32, 1.0f32];
            let axis_perm = 2u32;
            let pack_v16 = |qx: u32, qy: u32, qz: u32| -> (u32, u32) {
                let w0 = ((qx & 0x00FF_FFFF) << 8) | (qy & 0xFF);
                let w1 = ((qy >> 8) & 0xFFFF) | ((qz & 0xFFFF) << 16);
                (w0, w1)
            };
            let mut vb_bytes = Vec::new();
            for &f in &origin {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
            vb_bytes.extend_from_slice(&axis_perm.to_le_bytes());
            for &f in &scale {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
            vb_bytes.extend_from_slice(&0u32.to_le_bytes());
            for (qx, qy, qz) in [(0u32, 0u32, 0u32), (3, 0, 0), (0, 3, 0)] {
                let (w0, w1) = pack_v16(qx, qy, qz);
                vb_bytes.extend_from_slice(&w0.to_le_bytes());
                vb_bytes.extend_from_slice(&w1.to_le_bytes());
            }
            let vb_buf = rig.upload_bytes(&vb_bytes);

            let mut ib_bytes = Vec::new();
            let push_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
            push_u32(&mut ib_bytes, 1);
            push_u32(&mut ib_bytes, 1);
            push_u32(&mut ib_bytes, 0);
            for _ in 0..4 {
                push_u32(&mut ib_bytes, 0);
            }
            push_u32(&mut ib_bytes, (0u32 << 21) | (2u32 << 14) | (1u32 << 7));
            for v in [0u16, 1u16, 2u16, 0u16] {
                ib_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let ib_buf = rig.upload_bytes(&ib_bytes);

            let title_blas_va = 0x10_3210_0000u64;
            let raw_geom = RawGeometryDesc::triangles(
                D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32,
                0,
                dxgi_fmt::R16_TYPELESS_MESHLET,
                dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED,
                3,
                3,
                0x10_7777_0000,
                0x10_8888_0020,
                0x8000 | 8,
            );
            let resolved = ResolvedGeomInput {
                raw: raw_geom,
                vb_buf_gpuva: unsafe { vb_buf.GetGPUVirtualAddress() },
                vb_byte_off: 32,
                vb_buf_bytes: vb_bytes.len() as u32,
                vb_host_slot: 501,
                ib_buf_gpuva: unsafe { ib_buf.GetGPUVirtualAddress() },
                ib_byte_off: 0,
                ib_buf_bytes: ib_bytes.len() as u32,
                ib_host_slot: 502,
                transform_gpuva: 0,
            };

            // 2. Record BLAS unpack + BuildAS + EmitPostbuild on async compute Q[3], with tiny t252 geom_table
            //    upload on Q[0] (rig.list) and source VB/IB pinned on Q[3]'s fence!
            let mut flight1 = ListRtasFlight::default();
            flight1.q3_kept_resources.push(vb_buf.clone());
            flight1.q3_kept_resources.push(ib_buf.clone());
            let (blas_entry, did_q0_dispatch) = rt.build_blas_resolved_with_flight(
                &mut reg,
                RtMode::Hw,
                &rig.list,
                title_blas_va,
                &[resolved],
                true,
                Some(&mut flight1),
            );
            assert!(!did_q0_dispatch, "Q[3] unpack must NOT clobber Q[0]'s compute PSO/root sig");
            assert!(flight1.has_q3_work(), "BLAS unpack+build must be recorded onto Q[3]");
            let blas_entry = blas_entry.expect("Q[3] BLAS entry created");
            assert_ne!(blas_entry.pc_gpuva, 0);

            // Submit Q[3] compute work -> issue GPU-side q0.Wait(&q3_fence, q3_val) -> build TLAS #1 on Q[0]!
            let q3_val1 = {
                let mut slice = [&mut flight1];
                rt.submit_q3_flights_inner(&mut reg, &mut slice, None, 10)
            };
            assert_eq!(q3_val1, 1);

            let xbox_inst1 = D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _bitfield1: 0xFF00_0001,
                _bitfield2: 0x0000_0017,
                AccelerationStructure: title_blas_va,
            };
            let inst_bytes1: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    (&raw const xbox_inst1).cast::<u8>(),
                    size_of_val(&xbox_inst1),
                )
            };
            let h1 = hash_tlas_instance_bytes(inst_bytes1);
            let src_inst_buf1 = rig.upload_bytes(inst_bytes1);
            let title_tlas_va = 0x20_AAAA_0000u64;

            let (tlas1, slot1, skipped1) = rt
                .build_tlas_resolved_with_flight(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    title_tlas_va,
                    unsafe { src_inst_buf1.GetGPUVirtualAddress() },
                    1,
                    Some(h1),
                    true,
                    Some(&mut flight1),
                )
                .expect("TLAS #1 built on Q[0] after Q[3] BLAS");
            assert!(!skipped1);
            assert!(flight1.needs_q3_wait);
            assert_eq!(flight1.wait_q3_fence, q3_val1);
            assert_eq!(slot1, 1);

            // Non-blocking GPU-side q0.Wait(&q3_fence, q3_val1), then execute Q[0] (rig.queue)!
            let _waited = rt.wait_q3_on_queue_inner(&rig.queue, flight1.wait_q3_fence);
            rig.execute_and_wait();
            rt.wait_q3_cpu_idle_inner();
            rig.assert_no_debug_errors("async Q[3] BLAS -> GPU q0.Wait -> Q[0] TLAS #1");

            rt.commit_list_flights_at(vec![flight1], &mut bank, 1, 10);
            let (ready_added, _) = rt.reclaim_at(&mut reg, 1, 10);
            let _ = bank.reclaim(1);
            eprintln!("async Q[3] DXR 1.1: ready_compacts={ready_added}");

            // 3. If compaction shrank the BLAS, run CopyRaytracingAccelerationStructure(COMPACT) on Q[3]!
            let mut flight2 = ListRtasFlight::default();
            let compacted = rt.drain_compactions_with_flight(
                &mut reg,
                RtMode::Hw,
                &rig.list,
                4,
                Some(&mut flight2),
            );
            let blas_gen_before_compact = reg.blas_gen();
            if compacted > 0 {
                assert!(flight2.has_q3_work(), "compaction copy must record onto Q[3]");
                let q3_val2 = {
                    let mut slice = [&mut flight2];
                    rt.submit_q3_flights_inner(&mut reg, &mut slice, None, 11)
                };
                assert!(q3_val2 > q3_val1);
                rt.wait_q3_cpu_idle_inner();
                rig.assert_no_debug_errors("async Q[3] CopyRaytracingAccelerationStructure(COMPACT)");
                // Two-stage publication happens inside reclaim_q3_inner ONLY after Q[3] fence landed!
                let _ = rt.reclaim_q3_inner(&mut reg, 1, 11);
                assert!(reg.get(title_blas_va).unwrap().compacted);
                assert!(
                    reg.blas_gen() > blas_gen_before_compact,
                    "published compaction must advance blas_gen so TLAS rebuilds with compacted BLAS"
                );
            }

            // 4. Verify TLAS rebuilds when blas_gen changed (or retiring BLAS needs epochs), and then
            //    SKIPS redundant rebuild once hash + blas_gen are unchanged and retirement epochs are met!
            // Advance TLAS rebuilds until `retirer.needs_tlas_rebuild()` is false.
            let mut cur_fence = 2u64;
            let mut last_tlas_va = tlas1.pc_gpuva;
            let mut last_slot = slot1;
            for step in 0..3u64 {
                let mut fl = ListRtasFlight::default();
                let (e, s, skipped) = rt
                    .build_tlas_resolved_with_flight(
                        &mut reg,
                        &mut bank,
                        RtMode::Hw,
                        &rig.list,
                        title_tlas_va,
                        unsafe { src_inst_buf1.GetGPUVirtualAddress() },
                        1,
                        Some(h1),
                        true,
                        Some(&mut fl),
                    )
                    .expect("TLAS rebuild/skip step");
                if step == 0 && compacted > 0 {
                    assert!(!skipped, "first TLAS after compaction must rebuild (blas_gen changed)");
                }
                if !skipped {
                    rig.execute_and_wait();
                    rig.assert_no_debug_errors("async Q[3] post-compaction TLAS rebuild");
                    rt.commit_list_flights_at(vec![fl], &mut bank, cur_fence, 12 + step);
                    let _ = rt.reclaim_at(&mut reg, cur_fence, 12 + step);
                    let _ = bank.reclaim(cur_fence);
                    cur_fence += 1;
                    last_tlas_va = e.pc_gpuva;
                    last_slot = s;
                } else {
                    // Close/reset empty rig.list isn't needed; break as soon as skip fires cleanly.
                    assert_eq!(e.pc_gpuva, last_tlas_va);
                    assert_eq!(s, last_slot);
                    break;
                }
            }

            // Now with unchanged h1 & blas_gen & no pending BLAS retirement epochs, TLAS MUST skip!
            let live_bytes_before_skip = reg.subheap_live_bytes();
            let mut skip_flight = ListRtasFlight::default();
            let (tlas_skip, slot_skip, was_skipped) = rt
                .build_tlas_resolved_with_flight(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    title_tlas_va,
                    unsafe { src_inst_buf1.GetGPUVirtualAddress() },
                    1,
                    Some(h1),
                    true,
                    Some(&mut skip_flight),
                )
                .expect("unchanged TLAS skip");
            assert!(was_skipped, "unchanged TLAS instances + blas_gen must skip rebuild");
            assert_eq!(tlas_skip.pc_gpuva, last_tlas_va);
            assert_eq!(slot_skip, last_slot);
            assert_eq!(
                reg.subheap_live_bytes(),
                live_bytes_before_skip,
                "skipped TLAS must allocate 0 sub-heap bytes"
            );

            // 5. Mutate 1 float in the TLAS instance transform -> hash changes -> MUST rebuild cleanly!
            let xbox_inst2 = D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _bitfield1: 0xFF00_0001,
                _bitfield2: 0x0000_0017,
                AccelerationStructure: title_blas_va,
            };
            let inst_bytes2: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    (&raw const xbox_inst2).cast::<u8>(),
                    size_of_val(&xbox_inst2),
                )
            };
            let h2 = hash_tlas_instance_bytes(inst_bytes2);
            assert_ne!(h1, h2);
            let src_inst_buf2 = rig.upload_bytes(inst_bytes2);
            let mut mutated_flight = ListRtasFlight::default();
            let (tlas_mut, slot_mut, was_skipped_mut) = rt
                .build_tlas_resolved_with_flight(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    title_tlas_va,
                    unsafe { src_inst_buf2.GetGPUVirtualAddress() },
                    1,
                    Some(h2),
                    true,
                    Some(&mut mutated_flight),
                )
                .expect("mutated TLAS rebuild");
            assert!(!was_skipped_mut, "mutated TLAS instance transform must trigger rebuild");
            assert_ne!(tlas_mut.pc_gpuva, last_tlas_va);
            assert_ne!(slot_mut, last_slot);
            rig.execute_and_wait();
            rig.assert_no_debug_errors("async Q[3] mutated TLAS rebuild");
            eprintln!(
                "DXR 1.1 async Q[3] + TLAS skip PASS on RX 6800: compacted={}, q3_submits={}, live_tlas={:#x}",
                compacted, q3_val1, tlas_mut.pc_gpuva
            );
        }

        #[test]
        fn dxr_1_1_staggered_tlas_and_cached_hash_upload_on_hw() {
            let Some(mut rig) = ComputeRig::new(true) else {
                eprintln!("no hardware D3D12 device available; skipping staggered TLAS HW test");
                return;
            };
            if !dxr_1_1_supported(&rig.device) {
                eprintln!("hardware adapter lacks DXR Tier 1.1; skipping staggered TLAS HW test");
                return;
            }

            let mut rt = DxrRuntime::new_with_async(&rig.device, true)
                .expect("DxrRuntime::new_with_async(true)");
            rt.set_tlas_stride(2);
            let mut reg = RtasRegistry::new(64 << 20);
            let mut bank = RtasBank::new();

            // Build 1 simple BLAS so TLAS instances reference a real PC DXR BLAS.
            let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            let vb_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), size_of_val(&verts))
            };
            let vb_buf = rig.upload_bytes(vb_bytes);
            let title_blas_va = 0x10_4444_0000u64;
            let resolved = ResolvedGeomInput {
                raw: RawGeometryDesc::triangles(
                    D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32,
                    0,
                    0,
                    dxgi_fmt::R32G32B32_FLOAT,
                    0,
                    3,
                    0,
                    0x10_1111_0000,
                    12,
                ),
                vb_buf_gpuva: unsafe { vb_buf.GetGPUVirtualAddress() },
                vb_byte_off: 0,
                vb_buf_bytes: vb_bytes.len() as u32,
                vb_host_slot: 100,
                ib_buf_gpuva: 0,
                ib_byte_off: 0,
                ib_buf_bytes: 0,
                ib_host_slot: 0,
                transform_gpuva: 0,
            };
            let mut fl0 = ListRtasFlight::default();
            fl0.q3_kept_resources.push(vb_buf.clone());
            let (blas_e, _) = rt.build_blas_resolved_with_flight(
                &mut reg,
                RtMode::Hw,
                &rig.list,
                title_blas_va,
                &[resolved],
                false,
                Some(&mut fl0),
            );
            assert!(blas_e.is_some());
            {
                let mut slice = [&mut fl0];
                let _ = rt.submit_q3_flights_inner(&mut reg, &mut slice, None, 1);
            }
            rt.wait_q3_cpu_idle_inner();
            rig.execute_and_wait();
            rt.commit_list_flights_at(vec![fl0], &mut bank, 1, 1);
            let _ = rt.reclaim_at(&mut reg, 1, 1);

            // Prepare 3 TLAS instance buffers: primary (4 instances) + 2 secondaries (1 instance each).
            let make_inst = |tx: f32| D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: [1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _bitfield1: 0xFF00_0001,
                _bitfield2: 0,
                AccelerationStructure: title_blas_va,
            };
            let pri_insts = [make_inst(0.0), make_inst(2.0), make_inst(4.0), make_inst(6.0)];
            let pri_buf = rig.upload_bytes(unsafe {
                std::slice::from_raw_parts(pri_insts.as_ptr().cast::<u8>(), size_of_val(&pri_insts))
            });
            let sec_inst = make_inst(1.0);
            let sec_buf = rig.upload_bytes(unsafe {
                std::slice::from_raw_parts((&raw const sec_inst).cast::<u8>(), size_of_val(&sec_inst))
            });

            let pri_va = 0x20_1000_0000u64;
            let sec1_va = 0x20_2000_0000u64;
            let sec2_va = 0x20_3000_0000u64;

            // Frame 10 (first builds, ready_on_gpu == false): ALL 3 MUST build, AND all 3 share ONE
            // `tlas_hash_upload` ring slice (because frame & blas_gen are identical!).
            let mut fl_f10 = ListRtasFlight::default();
            let (_, _, sk_p) = rt
                .build_tlas_resolved_with_flight_ex(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    pri_va,
                    unsafe { pri_buf.GetGPUVirtualAddress() },
                    4,
                    None,
                    false,
                    2,
                    10,
                    Some(&mut fl_f10),
                )
                .expect("primary frame 10");
            assert!(!sk_p);
            let hash_used_after_first = rt.tlas_hash_alloc.used_bytes();
            assert!(hash_used_after_first > 0);

            let (s1_e, s1_slot, sk_s1) = rt
                .build_tlas_resolved_with_flight_ex(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    sec1_va,
                    unsafe { sec_buf.GetGPUVirtualAddress() },
                    1,
                    None,
                    false,
                    2,
                    10,
                    Some(&mut fl_f10),
                )
                .expect("sec1 frame 10");
            assert!(!sk_s1, "first build of sec1 must not skip");
            let (s2_e, s2_slot, sk_s2) = rt
                .build_tlas_resolved_with_flight_ex(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    sec2_va,
                    unsafe { sec_buf.GetGPUVirtualAddress() },
                    1,
                    None,
                    false,
                    2,
                    10,
                    Some(&mut fl_f10),
                )
                .expect("sec2 frame 10");
            assert!(!sk_s2, "first build of sec2 must not skip");
            assert_eq!(
                rt.tlas_hash_alloc.used_bytes(),
                hash_used_after_first,
                "3 TLAS builds at same (frame, blas_gen) must share ONE tlas_hash_upload slice"
            );

            rig.execute_and_wait();
            rig.assert_no_debug_errors("staggered TLAS first frame with shared hash upload");
            rt.commit_list_flights_at(vec![fl_f10], &mut bank, 2, 10);
            let _ = rt.reclaim_at(&mut reg, 2, 10);
            let _ = bank.reclaim(2);
            assert!(reg.get(sec1_va).unwrap().ready_on_gpu);
            assert!(reg.get(sec2_va).unwrap().ready_on_gpu);
            assert_eq!(rt.tlas_hash_alloc.used_bytes(), 0, "shared hash slice reclaimed cleanly");

            // Frame 11 (stride=2, all live): primary MUST rebuild; one secondary rebuilds & the other STAGGER-SKIPS!
            let mut fl_f11 = ListRtasFlight::default();
            let (_, _, sk_p11) = rt
                .build_tlas_resolved_with_flight_ex(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    pri_va,
                    unsafe { pri_buf.GetGPUVirtualAddress() },
                    4,
                    None,
                    false,
                    2,
                    11,
                    Some(&mut fl_f11),
                )
                .expect("primary frame 11");
            assert!(!sk_p11, "primary TLAS must rebuild every frame");
            let (s1_e11, s1_slot11, sk_s1_11) = rt
                .build_tlas_resolved_with_flight_ex(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    sec1_va,
                    unsafe { sec_buf.GetGPUVirtualAddress() },
                    1,
                    None,
                    false,
                    2,
                    11,
                    Some(&mut fl_f11),
                )
                .expect("sec1 frame 11");
            let (s2_e11, s2_slot11, sk_s2_11) = rt
                .build_tlas_resolved_with_flight_ex(
                    &mut reg,
                    &mut bank,
                    RtMode::Hw,
                    &rig.list,
                    sec2_va,
                    unsafe { sec_buf.GetGPUVirtualAddress() },
                    1,
                    None,
                    false,
                    2,
                    11,
                    Some(&mut fl_f11),
                )
                .expect("sec2 frame 11");
            assert_ne!(
                sk_s1_11, sk_s2_11,
                "at stride=2, exactly one of the two secondaries must stagger-skip on frame 11"
            );
            if sk_s1_11 {
                assert_eq!(s1_e11.pc_gpuva, s1_e.pc_gpuva);
                assert_eq!(s1_slot11, s1_slot);
            } else {
                assert_eq!(s2_e11.pc_gpuva, s2_e.pc_gpuva);
                assert_eq!(s2_slot11, s2_slot);
            }
            rig.execute_and_wait();
            rig.assert_no_debug_errors("staggered TLAS frame 11 on RX 6800");
        }
    }

    #[test]
    fn w34_readable_page_cache_hits_and_invalidates_on_epoch_change() {
        let mut cache = ReadablePageCache::new();
        let mut vq_calls = 0usize;
        let base = 0x1_0000_0000u64;
        // 512 KiB uniform readable region (8 x 64 KiB pages).
        let region_end = base + (512 << 10);

        // First query covering 128 KiB (2 pages) calls VirtualQuery ONCE.
        assert!(cache.verify_range_with(base, 128 << 10, (1, 10), |cur| {
            vq_calls += 1;
            (cur >= base && cur < region_end).then_some((base, region_end))
        }));
        assert_eq!(vq_calls, 1, "first lookup must invoke VirtualQuery once");
        assert!(cache.covers(base, 128 << 10, (1, 10)));

        // Repeated lookups at the same epoch hit the 64 KiB page cache with 0 VirtualQuery calls!
        for _ in 0..100 {
            assert!(cache.verify_range_with(base + 0x1000, 120 << 10, (1, 10), |_| {
                vq_calls += 1;
                Some((base, region_end))
            }));
        }
        assert_eq!(vq_calls, 1, "steady-state hits must execute 0 VirtualQuery calls");

        // Adjacent pages within the same region were also cached by insert_verified_region.
        assert!(cache.verify_range_with(base + (128 << 10), 128 << 10, (1, 10), |_| {
            vq_calls += 1;
            Some((base, region_end))
        }));
        assert_eq!(vq_calls, 1, "cached region pages must avoid extra VirtualQuery calls");

        // Bumping buffers_changed invalidates the cache -> re-queries once.
        assert!(!cache.covers(base, 128 << 10, (2, 10)));
        assert!(cache.verify_range_with(base, 128 << 10, (2, 10), |cur| {
            vq_calls += 1;
            (cur >= base && cur < region_end).then_some((base, region_end))
        }));
        assert_eq!(vq_calls, 2, "buffers_changed epoch bump must invalidate cache");

        // Bumping remap_epoch invalidates the cache -> re-queries once.
        assert!(!cache.covers(base, 128 << 10, (2, 11)));
        assert!(cache.verify_range_with(base, 128 << 10, (2, 11), |cur| {
            vq_calls += 1;
            (cur >= base && cur < region_end).then_some((base, region_end))
        }));
        assert_eq!(vq_calls, 3, "remap_epoch bump must invalidate cache");

        // Unmapped / invalid ranges return false cleanly.
        assert!(!cache.verify_range_with(0, 64, (2, 11), |_| Some((0, 64))));
        assert!(!cache.verify_range_with(base, 0, (2, 11), |_| Some((base, region_end))));
        assert!(!cache.verify_range_with(base, (32 << 20) + 1, (2, 11), |_| Some((base, u64::MAX))));
        assert!(!cache.verify_range_with(0x9_0000_0000, 4096, (2, 11), |_| None));
    }

    #[test]
    fn w34_tlas_stagger_stays_active_at_retired_90_and_yields_above_256_or_low_subheap() {
        assert_eq!(TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD, 256);
        assert_eq!(TLAS_STAGGER_MIN_SUBHEAP_FREE_BYTES, 32 << 20);
        assert_eq!(parse_rt_tlas_stagger_backlog(None), 256);
        assert_eq!(parse_rt_tlas_stagger_backlog(Some("128")), 128);
        assert_eq!(parse_rt_tlas_stagger_backlog(Some("4")), 16);
        assert_eq!(parse_rt_tlas_stagger_backlog(Some("99999")), 8192);

        let plenty_free = 300 << 20;
        let low_free = (32 << 20) - 1;
        // Steady-state streaming backlog (69..90) MUST NOT trip urgency when subheap has >= 32 MiB free!
        assert!(!tlas_stagger_retirer_urgent(90, plenty_free, 256));
        assert!(!tlas_stagger_retirer_urgent(256, 32 << 20, 256));
        // Exceeding 256 retired BLAS slices OR dipping below 32 MiB free MUST force urgent rebuild!
        assert!(tlas_stagger_retirer_urgent(257, plenty_free, 256));
        assert!(tlas_stagger_retirer_urgent(0, low_free, 256));

        // Simulate 5 live TLASes (1 primary + 4 secondaries) at stride=2 with retired=90 steady backlog:
        // must sustain exactly 2.0 stagger-skips/frame (5 -> 3 rebuilds/frame) and keep retiring BLASes UAF-safe!
        let mut tracker = TlasStaggerTracker::new();
        let mut retirer = DeferredSliceRetirer::with_tlas_stride(2);
        let vas = [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000];
        let counts = [2000u32, 400, 300, 200, 100];
        // Frame 1: initial builds of all 5 TLASes.
        for (&va, &cnt) in vas.iter().zip(counts.iter()) {
            tracker.note_built(va, cnt, 1);
        }
        // Populate 90 retired BLAS slices (matching W33 steady-state streaming).
        for i in 0..90u64 {
            retirer.retire_committed(
                AsSlice {
                    chunk_idx: 0,
                    offset: i * 4096,
                    size: 4096,
                    pc_gpuva: 0x8_0000_0000 + i * 4096,
                },
                true,
                5,
                None,
                1,
                1,
            );
        }
        assert_eq!(retirer.pending_blas_count(), 90);

        let mut total_skips = 0usize;
        for frame in 2..=11u64 {
            let urgent = tlas_stagger_retirer_urgent(
                retirer.pending_blas_count(),
                plenty_free,
                TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD,
            );
            assert!(!urgent, "frame {frame}: retired<=90 with 300 MiB free must stay non-urgent");
            let mut skips_this_frame = 0usize;
            let mut builds_this_frame = 0u64;
            for (&va, &cnt) in vas.iter().zip(counts.iter()) {
                match tracker.evaluate(va, cnt, frame, 2, true, urgent) {
                    TlasStaggerDecision::StaggerSkip => skips_this_frame += 1,
                    TlasStaggerDecision::Build => {
                        tracker.note_built(va, cnt, frame);
                        builds_this_frame += 1;
                    }
                }
            }
            assert_eq!(
                skips_this_frame, 2,
                "frame {frame}: 5 TLASes at stride=2 with retired<=90 must stagger-skip 2/frame"
            );
            assert_eq!(builds_this_frame, 3);
            total_skips += skips_this_frame;
            retirer.note_tlas_built_committed(builds_this_frame, frame);
            let _ = retirer.reclaim(frame, frame);
        }
        assert_eq!(total_skips, 20, "sustained 2.0 stagger-skips/frame over 10 frames");
        assert_eq!(
            retirer.pending_blas_count(),
            0,
            "all 90 retired BLAS slices must drain cleanly under staggered 3/f TLAS rebuilds"
        );

        // Now push backlog to 257 -> stagger MUST yield and rebuild all 5 TLASes!
        for i in 0..257u64 {
            retirer.retire_committed(
                AsSlice {
                    chunk_idx: 0,
                    offset: i * 256,
                    size: 256,
                    pc_gpuva: 0x9_0000_0000 + i * 256,
                },
                true,
                5,
                None,
                20,
                20,
            );
        }
        let urgent_backlog = tlas_stagger_retirer_urgent(
            retirer.pending_blas_count(),
            plenty_free,
            TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD,
        );
        assert!(urgent_backlog);
        for (&va, &cnt) in vas.iter().zip(counts.iter()) {
            assert_eq!(
                tracker.evaluate(va, cnt, 21, 2, true, urgent_backlog),
                TlasStaggerDecision::Build,
                "retired > 256 must force all TLASes to rebuild"
            );
        }

        // And with retired = 0 but free < 32 MiB -> stagger MUST also yield!
        let urgent_mem = tlas_stagger_retirer_urgent(0, low_free, TLAS_STAGGER_RETIRE_BACKLOG_THRESHOLD);
        assert!(urgent_mem);
        for (&va, &cnt) in vas.iter().zip(counts.iter()) {
            assert_eq!(
                tracker.evaluate(va, cnt, 22, 2, true, urgent_mem),
                TlasStaggerDecision::Build,
                "free < 32 MiB must force all TLASes to rebuild"
            );
        }
    }

    #[test]
    fn w34_meshlet_ib_byte_span_rejects_corrupt_17gb_header() {
        // Reproduces the exact W33 191628 crash pattern (`w1 = 0xffcc_0000` -> `w1 << 2` = ~17.16 GB).
        let corrupt = [2u32, 0xffcc_0000u32, 0, 0];
        let span = meshlet_ib_byte_span(300, |off| corrupt.get((off / 4) as usize).copied());
        assert_eq!(span, 600, "corrupt num_tri_dwords must fall back to 2 * index_count");

        // Excess cluster count (> 2048) must also fall back cleanly.
        let bad_clusters = [0x1_FFFFu32, 100u32, 0, 0];
        let span2 = meshlet_ib_byte_span(300, |off| bad_clusters.get((off / 4) as usize).copied());
        assert_eq!(span2, 600);

        // Even huge index_count fallback is clamped strictly to MAX_RT_GEOM_BUFFER_BYTES (64 MiB).
        let span3 = meshlet_ib_byte_span(u32::MAX, |_| None);
        assert_eq!(span3, MAX_RT_GEOM_BUFFER_BYTES);
    }

    #[test]
    fn tlas_view_epoch_bumps_on_bank_reassign_and_clear() {
        let mut bank = RtasBank::new();
        let e0 = tlas_view_epoch();
        let (s1, d1) = bank.assign_deferred(0x10_0000_0000, 0x6774_80000);
        assert_ne!(s1, 0);
        assert_eq!(d1, None);
        let e1 = tlas_view_epoch();
        assert!(e1 > e0, "first TLAS assignment must bump tlas_view_epoch");

        // Rebuilding the same title TLAS to a new sub-heap GPUVA must bump again.
        let (s2, d2) = bank.assign_deferred(0x10_0000_0000, 0x6775_80000);
        assert_ne!(s2, 0);
        assert_eq!(d2, Some(s1));
        let e2 = tlas_view_epoch();
        assert!(e2 > e1, "TLAS GPUVA change must bump tlas_view_epoch");

        // Clearing the TLAS back to 0 must bump again.
        let (s3, d3) = bank.assign_deferred(0x10_0000_0000, 0);
        assert_eq!(s3, 0);
        assert_eq!(d3, Some(s2));
        let e3 = tlas_view_epoch();
        assert!(e3 > e2, "clearing TLAS must bump tlas_view_epoch");
    }

    #[test]
    fn shadow_srv_pin_tracker_reclaims_slots_and_resources_on_geom_free() {
        let mut tracker = ShadowSrvPinTracker::<&'static str>::new();
        let k_vb = (1u64, 100u64);
        let k_ib = (1u64, 200u64);

        // BLAS 1 acquires VB + IB slots (refs = 1 each) and attaches to geom_base = 10.
        assert_eq!(tracker.insert_or_acquire(k_vb, 500, "vb_buf"), (500, None));
        assert_eq!(tracker.insert_or_acquire(k_ib, 501, "ib_buf"), (501, None));
        tracker.attach_geom_pins(10, vec![k_vb, k_ib]);
        assert_eq!(tracker.live_slot_count(), 2);
        assert_eq!(tracker.live_owner_count(), 1);

        // Concurrent-insert race on k_vb must reuse winning slot 500 and report dup 999 for cleanup.
        assert_eq!(tracker.insert_or_acquire(k_vb, 999, "dup_buf"), (500, Some(999)));
        // BLAS 2 attaches k_vb (refs = 2) to geom_base = 20.
        tracker.attach_geom_pins(20, vec![k_vb]);
        assert_eq!(tracker.live_slot_count(), 2);
        assert_eq!(tracker.live_owner_count(), 2);

        // Releasing BLAS 1 (geom_base = 10) frees k_ib (refs -> 0) while keeping k_vb pinned (refs = 1)!
        tracker.release_geom_pins(10);
        let rel1 = tracker.drain_pending_releases();
        assert_eq!(rel1, vec![(1, 501, "ib_buf")]);
        assert_eq!(tracker.live_slot_count(), 1);
        assert_eq!(tracker.peek_slot(k_vb), Some(500));
        assert_eq!(tracker.peek_slot(k_ib), None);

        // Deferred / early-bail BLAS 3 acquires k_vb (refs -> 2) then drops without attaching:
        // k_vb must stay pinned for BLAS 2 (refs -> 1), zero premature release!
        assert_eq!(tracker.try_acquire_existing(k_vb), Some(500));
        tracker.release_keys(&[k_vb]);
        assert!(tracker.drain_pending_releases().is_empty());
        assert_eq!(tracker.live_slot_count(), 1);

        // Releasing BLAS 2 (geom_base = 20) drops k_vb refs to 0 and releases slot 500 + vb_buf!
        tracker.release_geom_pins(20);
        let rel2 = tracker.drain_pending_releases();
        assert_eq!(rel2, vec![(1, 500, "vb_buf")]);
        assert_eq!(tracker.live_slot_count(), 0);
        assert_eq!(tracker.live_owner_count(), 0);

        // Private FIFO slot recycling keeps RTAS slots isolated from HostHeap::dynamic!
        tracker.push_free_slot(1, 501);
        tracker.push_free_slot(1, 500);
        assert_eq!(tracker.pop_free_slot(1), Some(501));
        assert_eq!(tracker.pop_free_slot(1), Some(500));
        assert_eq!(tracker.pop_free_slot(1), None);
    }
}
