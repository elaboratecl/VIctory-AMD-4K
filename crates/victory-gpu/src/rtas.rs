//! DXR 1.1 Hardware Ray Tracing foundation: `VICTORY_RT_MODE` switch,
//! `RtasRegistry`, lazy GPU-only `DEFAULT` sub-heap (`576–640 MiB` budget,
//! `0 B` Host RAM), Rockstar geometry canonicalization, and FXC-safe `cs_5_1`
//! compute shaders (`RTAS_UNPACK_HLSL` and `TLAS_PATCH_HLSL`).
//!
//! When `VICTORY_RT_MODE=off` (default), this module allocates zero VRAM,
//! zero Host RAM, and zero D3D12 resources.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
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

/// Transient GPU-only `DEFAULT` unpack & patched-instance ring size (32 MiB).
pub const UNPACK_RING_BYTES: u64 = 32 << 20;

/// Transient GPU-only `DEFAULT` DXR scratch ring size (32 MiB).
pub const SCRATCH_RING_BYTES: u64 = 32 << 20;

/// Byte offset inside `SLOT_RT_GEOM_TABLE` (`t252`) where `RtGeomRecord[]` begins
/// (`0x0000..0x10000` holds `blas_geom_base[CommittedInstanceIndex]` as `u32[16384]`).
pub const RT_GEOM_RECORDS_OFFSET: u32 = 65_536;

/// Size in bytes of one [`RtGeomRecord`] inside `SLOT_RT_GEOM_TABLE` (`t252`).
pub const RT_GEOM_RECORD_BYTES: u32 = 32;

/// Maximum resident geometry records in `SLOT_RT_GEOM_TABLE` (`t252`, `2 MiB`).
pub const RT_GEOM_MAX_RECORDS: u32 = 65_536;

/// Maximum instances indexed in `blas_geom_base[inst]` (`0x0000..0x10000`).
pub const RT_MAX_TLAS_INSTANCES: u32 = RT_GEOM_RECORDS_OFFSET / 4;

/// Default burst governor cap on heavy BLAS builds per frame (`VICTORY_RT_MAX_BLAS_PER_FRAME`)
/// to keep p95 build time `<= 1.5 ms`.
pub const DEFAULT_MAX_BLAS_PER_FRAME: u32 = 24;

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

/// Parses `VICTORY_RT_TIER` (`0 | 1 | 2`). When unset, defaults to `1` for [`RtPreset::Rt30`]
/// and `2` for [`RtPreset::Full`].
pub fn parse_rt_tier(value: Option<&str>, preset: RtPreset) -> u8 {
    let default = match preset {
        RtPreset::Rt30 => 1,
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

/// Parses `VICTORY_RT_MAX_BLAS_PER_FRAME` (default [`DEFAULT_MAX_BLAS_PER_FRAME`] = `24`, clamped `1..=4096`).
pub fn parse_max_blas_per_frame(value: Option<&str>) -> u32 {
    value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(DEFAULT_MAX_BLAS_PER_FRAME, |n| n.clamp(1, 4096))
}

/// Cached process-wide `VICTORY_RT_MAX_BLAS_PER_FRAME` burst governor cap.
pub fn max_blas_per_frame() -> u32 {
    static CAP: OnceLock<u32> = OnceLock::new();
    *CAP.get_or_init(|| {
        parse_max_blas_per_frame(std::env::var("VICTORY_RT_MAX_BLAS_PER_FRAME").ok().as_deref())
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
    let fallback = 2u64.saturating_mul(u64::from(index_count));
    let (Some(w0), Some(w1)) = (read_u32(0), read_u32(4)) else {
        return fallback;
    };
    let num_clusters = u64::from(w0 & 0x1_FFFF);
    let num_tri_dwords = u64::from(w1);
    if num_clusters == 0 && num_tri_dwords == 0 {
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
    vert_table_base.saturating_add(vert_table_bytes).max(fallback)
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
    pub compacted: bool,
    pub generation: u64,
    pub size_bytes: u64,
    pub is_tlas: bool,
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

#[cfg(windows)]
struct SubHeapChunk {
    _heap: ID3D12Heap,
    buffer: ID3D12Resource,
    base_gpuva: u64,
    capacity: u64,
    bump: u64,
    /// Recycled `(offset, size)` ranges within this chunk.
    free: Vec<(u64, u64)>,
}

/// Lazy GPU-only `DEFAULT` sub-heap for PC DXR 1.1 acceleration structures (`0 B` Host RAM).
/// Allocated strictly on demand in 64 MiB chunks up to `budget_bytes` (default `640 MiB`).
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

    /// Allocates a 256-byte-aligned acceleration-structure slice in `D3D12_HEAP_TYPE_DEFAULT` (`0 B` Host RAM).
    pub fn allocate(&mut self, device: &ID3D12Device, size_bytes: u64) -> Option<AsSlice> {
        let size = size_bytes.max(AS_ALIGN).next_multiple_of(AS_ALIGN);

        // 1. Try best-fit free range across existing chunks.
        for (chunk_idx, chunk) in self.chunks.iter_mut().enumerate() {
            if let Some(pos) = chunk.free.iter().position(|&(_, sz)| sz >= size) {
                let (off, avail) = chunk.free.swap_remove(pos);
                if avail > size {
                    chunk.free.push((off + size, avail - size));
                }
                self.live_bytes += size;
                return Some(AsSlice {
                    chunk_idx,
                    offset: off,
                    size,
                    pc_gpuva: chunk.base_gpuva + off,
                });
            }
            if chunk.bump + size <= chunk.capacity {
                let off = chunk.bump;
                chunk.bump += size;
                self.live_bytes += size;
                return Some(AsSlice {
                    chunk_idx,
                    offset: off,
                    size,
                    pc_gpuva: chunk.base_gpuva + off,
                });
            }
        }

        // 2. Grow by one GPU-only `DEFAULT` chunk if within `budget_bytes`.
        let new_chunk_bytes = self.chunk_bytes.max(size.next_multiple_of(64 << 10));
        if self.committed_bytes.saturating_add(new_chunk_bytes) > self.budget_bytes {
            tracing::warn!(
                committed_mb = self.committed_bytes >> 20,
                budget_mb = self.budget_bytes >> 20,
                requested = size,
                "DXR GPU-only sub-heap budget reached"
            );
            return None;
        }
        let chunk = Self::create_chunk(device, new_chunk_bytes)?;
        let chunk_idx = self.chunks.len();
        let base_gpuva = chunk.base_gpuva;
        self.committed_bytes += new_chunk_bytes;
        self.chunks.push(chunk);
        self.chunks[chunk_idx].bump = size;
        self.live_bytes += size;
        Some(AsSlice {
            chunk_idx,
            offset: 0,
            size,
            pc_gpuva: base_gpuva,
        })
    }

    /// Returns a slice to its chunk's free list (caller must ensure GPU fence completion first).
    pub fn free(&mut self, slice: AsSlice) {
        if let Some(chunk) = self.chunks.get_mut(slice.chunk_idx) {
            chunk.free.push((slice.offset, slice.size));
            self.live_bytes = self.live_bytes.saturating_sub(slice.size);
        }
    }

    /// Returns the underlying D3D12 buffer resource for a slice's chunk (for barriers/diagnostics).
    pub fn buffer(&self, chunk_idx: usize) -> Option<&ID3D12Resource> {
        self.chunks.get(chunk_idx).map(|c| &c.buffer)
    }

    fn create_chunk(device: &ID3D12Device, bytes: u64) -> Option<SubHeapChunk> {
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
            capacity: bytes,
            bump: 0,
            free: Vec::new(),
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

/// Registry mapping 40-bit Xbox BLAS/TLAS VAs to native PC DXR 1.1 acceleration structures,
/// backed by a lazy GPU-only `DEFAULT` sub-heap (`0 B` Host RAM).
pub struct RtasRegistry {
    entries: HashMap<u64, RtasEntry>,
    slices: HashMap<u64, AsSlice>,
    next_gen: u64,
    next_geom_base: u32,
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
            next_geom_base: 1,
            budget_bytes: budget_bytes.clamp(64 << 20, MAX_DXR_SUBHEAP_BYTES),
            #[cfg(windows)]
            subheap: None,
            #[cfg(windows)]
            dxr_checked: None,
        }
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

    /// Allocates a monotonically increasing geometry-table base slot (`geom_base`) for a BLAS with `num_geoms` geometries.
    pub fn alloc_geom_base(&mut self, num_geoms: u32) -> u32 {
        let base = self.next_geom_base;
        self.next_geom_base = self.next_geom_base.wrapping_add(num_geoms.max(1)).max(1);
        base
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
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let entry = RtasEntry {
            pc_gpuva,
            geom_base,
            compacted,
            generation,
            size_bytes,
            is_tlas,
        };
        self.entries.insert(title_va, entry);
        entry
    }

    /// Looks up the PC DXR entry for `title_va`.
    pub fn get(&self, title_va: u64) -> Option<RtasEntry> {
        self.entries.get(&title_va).copied()
    }

    /// Removes `title_va` from the registry (and frees any sub-heap slice owned by it).
    pub fn remove(&mut self, title_va: u64) -> Option<RtasEntry> {
        #[cfg(windows)]
        if let Some(slice) = self.slices.remove(&title_va)
            && let Some(heap) = self.subheap.as_mut()
        {
            heap.free(slice);
        }
        #[cfg(not(windows))]
        let _ = self.slices.remove(&title_va);
        self.entries.remove(&title_va)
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
        let existing = self.entries.get_mut(&title_va)?;
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        existing.pc_gpuva = new_pc_gpuva;
        existing.compacted = true;
        existing.size_bytes = new_size_bytes;
        existing.generation = generation;
        let updated = *existing;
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

    /// Returns the underlying D3D12 buffer for a sub-heap chunk index.
    #[cfg(windows)]
    pub fn chunk_buffer(&self, chunk_idx: usize) -> Option<&ID3D12Resource> {
        self.subheap.as_ref().and_then(|h| h.buffer(chunk_idx))
    }

    /// Builds a power-of-two open-addressed GPU hash table of all BLAS entries for [`TLAS_PATCH_HLSL`].
    pub fn build_gpu_hash_table(&self, min_capacity: usize) -> Vec<TlasHashEntry> {
        let blas_count = self.entries.values().filter(|e| !e.is_tlas && e.pc_gpuva != 0).count();
        let cap = (blas_count.saturating_mul(2).max(min_capacity).max(16)).next_power_of_two();
        let mask = (cap - 1) as u32;
        let mut table = vec![TlasHashEntry::default(); cap];
        for (&title_va, entry) in &self.entries {
            if entry.is_tlas || title_va == 0 || entry.pc_gpuva == 0 {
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
        table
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

    /// Assigns a fresh double-buffered bank slot (`1..64`) for `title_tlas_va -> pc_tlas_gpuva`
    /// (or slot `0` when `pc_tlas_gpuva == 0`), retiring any previously held slot until its
    /// GPU fence lands.
    pub fn assign(&mut self, title_tlas_va: u64, pc_tlas_gpuva: u64) -> u32 {
        if title_tlas_va == 0 || pc_tlas_gpuva == 0 {
            if let Some((_, old_slot)) = self.active.remove(&title_tlas_va)
                && old_slot != 0
            {
                self.uncommitted_retire.push(old_slot);
            }
            return 0;
        }
        let prev_slot = self.active.get(&title_tlas_va).map(|&(_, s)| s).unwrap_or(0);
        let new_slot = if let Some(s) = self.free.pop_front() {
            s
        } else if prev_slot != 0 {
            // Bank temporarily saturated before fence landing: reuse this TLAS's own slot.
            return {
                self.active.insert(title_tlas_va, (pc_tlas_gpuva, prev_slot));
                prev_slot
            };
        } else if let Some((_, oldest)) = self.in_flight_retire.pop_front() {
            oldest
        } else {
            return 0;
        };
        if prev_slot != 0 && prev_slot != new_slot {
            self.uncommitted_retire.push(prev_slot);
        }
        self.active.insert(title_tlas_va, (pc_tlas_gpuva, new_slot));
        new_slot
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
/// 8=blas_compacted, 9=tlas_built, 10=copies_exec, 11=geom_records_written.
static HOOK_COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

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
    tracing::info!(
        "DXR 1.1 ({:?}, preset={:?}, tier={}, cap={}/f): per frame prebuild={:.1}, BLAS={:.1} (unpack={:.1}, empty={:.1}, defer={:.1}, compact={:.1}), TLAS={:.1}, copy={:.1}, geoms={:.1}; live BLAS={} TLAS={}, bank={}/63 (free={}), subheap={:.1}/{:.1} MiB (0 B Host RAM)",
        mode,
        rt_preset(),
        rt_tier(),
        max_blas_per_frame(),
        prebuild,
        blas,
        unpacked,
        empty,
        deferred,
        compacted,
        tlas,
        copies,
        geoms,
        blas_live,
        tlas_live,
        bank_active,
        bank_free,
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
const GEOM_UPLOAD_RING_BYTES: u64 = 256 << 10;
#[cfg(windows)]
const TLAS_HASH_UPLOAD_RING_BYTES: u64 = 4 << 20;
#[cfg(windows)]
const MAX_DEFERRED_BLAS: usize = 512;

#[cfg(windows)]
struct PendingCompact {
    title_va: u64,
    uncompacted_slice: AsSlice,
    rb_slot: usize,
    fence_value: u64,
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
pub struct ResolvedGeomInput {
    pub raw: RawGeometryDesc,
    pub vb_buf_gpuva: u64,
    pub vb_byte_off: u32,
    pub vb_host_slot: u32,
    pub ib_buf_gpuva: u64,
    pub ib_byte_off: u32,
    pub ib_host_slot: u32,
    pub transform_gpuva: u64,
}

/// Lazy GPU-only DXR 1.1 runtime owning the 32 MiB transient unpack ring, 32 MiB scratch ring,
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
    /// 32 MiB GPU-only `DEFAULT` transient unpack & patched-instance ring.
    unpack_ring: ID3D12Resource,
    unpack_ring_gpuva: u64,
    unpack_head: u64,
    /// 32 MiB GPU-only `DEFAULT` DXR build scratch ring.
    _scratch_ring: ID3D12Resource,
    scratch_ring_gpuva: u64,
    scratch_head: u64,
    /// Permanent 0-instance empty PC TLAS buffer (`0 B` Host RAM) preventing RX 6800 TDR on empty RTAS SRVs.
    _null_tlas_buf: Option<ID3D12Resource>,
    null_tlas_gpuva: u64,
    /// `COMPACT_RING_SLOTS` x 8B postbuild UAV + persistently mapped READBACK ring.
    postbuild_uav: ID3D12Resource,
    postbuild_uav_gpuva: u64,
    postbuild_rb: ID3D12Resource,
    postbuild_rb_ptr: *const u64,
    postbuild_next_slot: usize,
    /// Resident Geometry Table (`SLOT_RT_GEOM_TABLE`, `t252`):
    /// `0x0000..0x10000` = `blas_geom_base[inst]` (`u32[16384]`),
    /// `0x10000..` = `RtGeomRecord[RT_GEOM_MAX_RECORDS]` (`2 MiB`).
    geom_table: ID3D12Resource,
    geom_table_gpuva: u64,
    /// Staging `UPLOAD` ring for uploading `RtGeomRecord` batches into `geom_table`.
    geom_upload: ID3D12Resource,
    geom_upload_ptr: *mut u8,
    geom_upload_head: u64,
    /// Staging `UPLOAD` ring for uploading open-addressed `TlasHashEntry[]` for `TLAS_PATCH_HLSL`.
    _tlas_hash_upload: ID3D12Resource,
    tlas_hash_upload_gpuva: u64,
    tlas_hash_upload_ptr: *mut u8,
    tlas_hash_head: u64,
    /// Pending compaction readbacks awaiting flight fence assignment.
    uncommitted_compacts: Vec<PendingCompact>,
    /// In-flight compaction readbacks awaiting GPU fence completion.
    in_flight_compacts: VecDeque<PendingCompact>,
    /// Completed compaction readbacks ready for `CopyRaytracingAccelerationStructure(COMPACT)`.
    ready_compacts: VecDeque<ReadyCompact>,
    /// Displaced uncompacted/old AS slices awaiting flight fence assignment.
    uncommitted_free_slices: Vec<AsSlice>,
    /// Displaced AS slices awaiting GPU fence completion before returning to `DxrSubHeap`.
    in_flight_free_slices: VecDeque<(u64, AsSlice)>,
    /// Temporary oversized scratch buffers kept alive until flight fence completes.
    uncommitted_temp_bufs: Vec<ID3D12Resource>,
    in_flight_temp_bufs: VecDeque<(u64, ID3D12Resource)>,
    /// Burst governor state (`VICTORY_RT_MAX_BLAS_PER_FRAME`, default `24`).
    governor_frame: u64,
    governor_blas_this_frame: u32,
    deferred_blas: VecDeque<DeferredBlas>,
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

    /// Initializes the DXR 1.1 execution runtime on a DXR Tier 1.1 capable `device`.
    pub fn new(device: &ID3D12Device) -> Option<Self> {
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

        let unpack_ring = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            UNPACK_RING_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        let scratch_ring = Self::make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            SCRATCH_RING_BYTES,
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

        tracing::info!(
            unpack_mb = UNPACK_RING_BYTES >> 20,
            scratch_mb = SCRATCH_RING_BYTES >> 20,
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
            unpack_head: 0,
            _scratch_ring: scratch_ring,
            scratch_ring_gpuva,
            scratch_head: 0,
            _null_tlas_buf: null_tlas_buf,
            null_tlas_gpuva,
            postbuild_uav,
            postbuild_uav_gpuva,
            postbuild_rb,
            postbuild_rb_ptr: rb_ptr.cast::<u64>(),
            postbuild_next_slot: 0,
            geom_table,
            geom_table_gpuva,
            geom_upload,
            geom_upload_ptr: geom_upload_ptr.cast::<u8>(),
            geom_upload_head: 0,
            _tlas_hash_upload: tlas_hash_upload,
            tlas_hash_upload_gpuva,
            tlas_hash_upload_ptr: tlas_hash_ptr.cast::<u8>(),
            tlas_hash_head: 0,
            uncommitted_compacts: Vec::new(),
            in_flight_compacts: VecDeque::new(),
            ready_compacts: VecDeque::new(),
            uncommitted_free_slices: Vec::new(),
            in_flight_free_slices: VecDeque::new(),
            uncommitted_temp_bufs: Vec::new(),
            in_flight_temp_bufs: VecDeque::new(),
            governor_frame: 0,
            governor_blas_this_frame: 0,
            deferred_blas: VecDeque::new(),
        })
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

    fn alloc_unpack(&mut self, size: u64) -> Option<u64> {
        let aligned = size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        if aligned > UNPACK_RING_BYTES {
            return None;
        }
        if self.unpack_head + aligned > UNPACK_RING_BYTES {
            self.unpack_head = 0;
        }
        let off = self.unpack_head;
        self.unpack_head += aligned;
        Some(off)
    }

    fn alloc_scratch(&mut self, size: u64) -> Option<u64> {
        let aligned = size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        if aligned <= SCRATCH_RING_BYTES {
            if self.scratch_head + aligned > SCRATCH_RING_BYTES {
                self.scratch_head = 0;
            }
            let off = self.scratch_head;
            self.scratch_head += aligned;
            return Some(self.scratch_ring_gpuva + off);
        }
        // Oversized scratch: allocate transient DEFAULT buffer and retire after GPU fence lands.
        let tmp = Self::make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            aligned,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .ok()?;
        // SAFETY: live buffer.
        let gpuva = unsafe { tmp.GetGPUVirtualAddress() };
        self.uncommitted_temp_bufs.push(tmp);
        Some(gpuva)
    }

    fn alloc_geom_upload(&mut self, bytes: u64) -> Option<u64> {
        let aligned = bytes.max(32).next_multiple_of(32);
        if aligned > GEOM_UPLOAD_RING_BYTES {
            return None;
        }
        if self.geom_upload_head + aligned > GEOM_UPLOAD_RING_BYTES {
            self.geom_upload_head = 0;
        }
        let off = self.geom_upload_head;
        self.geom_upload_head += aligned;
        Some(off)
    }

    fn alloc_hash_upload(&mut self, bytes: u64) -> Option<u64> {
        let aligned = bytes.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        if aligned > TLAS_HASH_UPLOAD_RING_BYTES {
            return None;
        }
        if self.tlas_hash_head + aligned > TLAS_HASH_UPLOAD_RING_BYTES {
            self.tlas_hash_head = 0;
        }
        let off = self.tlas_hash_head;
        self.tlas_hash_head += aligned;
        Some(off)
    }

    /// Emits a strictly RX 6800-legal Enhanced Buffer Barrier (falling back to a legacy UAV barrier
    /// only when `ID3D12GraphicsCommandList7` is unavailable).
    unsafe fn buffer_barrier(
        list: &ID3D12GraphicsCommandList,
        res: &ID3D12Resource,
        sync_before: D3D12_BARRIER_SYNC,
        sync_after: D3D12_BARRIER_SYNC,
        access_before: D3D12_BARRIER_ACCESS,
        access_after: D3D12_BARRIER_ACCESS,
    ) {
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

    /// Emits an RX 6800-legal Enhanced Global Barrier for acceleration structure write -> read.
    unsafe fn as_global_barrier(
        list: &ID3D12GraphicsCommandList,
        sync_before: D3D12_BARRIER_SYNC,
        sync_after: D3D12_BARRIER_SYNC,
    ) {
        if let Ok(l7) = list.cast::<ID3D12GraphicsCommandList7>() {
            let gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: sync_before,
                SyncAfter: sync_after,
                AccessBefore: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                AccessAfter: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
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

    /// Records a BLAS build onto `list` (standard fast-path OR `RTAS_UNPACK_HLSL` -> Enhanced Barrier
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
        if title_blas_va == 0 {
            return (None, false);
        }
        if resolved.is_empty() {
            let entry = reg.insert(title_blas_va, 0, 0, true, 0, false);
            HOOK_COUNTS[6].fetch_add(1, Ordering::Relaxed);
            return (Some(entry), false);
        }
        let Ok(list4) = list.cast::<ID3D12GraphicsCommandList4>() else {
            return (None, false);
        };

        let mut d3d_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> = Vec::with_capacity(resolved.len());
        let mut geom_records: Vec<RtGeomRecord> = Vec::with_capacity(resolved.len());
        let mut any_unpacked = false;

        for g in resolved {
            let canon = canonicalize_geometry_desc(&g.raw);
            let mut pc_desc = canon.desc;

            if pc_desc.geom_type == 0 {
                // Record resident title VB/IB metadata for `CS_RaytraceVBuffer_*` (NEVER the transient unpack ring!).
                let stride_flags = ((canon.clean_vertex_stride as u32) & 0x7FFF)
                    | if canon.winding_swap { 0x8000 } else { 0 };
                let formats = (canon.orig_vertex_format & 0xFFFF)
                    | ((canon.orig_index_format & 0xFFFF) << 16);
                geom_records.push(RtGeomRecord {
                    vb_slot: g.vb_host_slot,
                    vb_off: g.vb_byte_off,
                    ib_slot: g.ib_host_slot,
                    ib_off: g.ib_byte_off,
                    stride_flags,
                    formats,
                    vertex_count: g.raw.vertex_count(),
                    index_count: g.raw.index_count(),
                });

                pc_desc.f0 = g.transform_gpuva;

                if canon.needs_vertex_unpack && g.raw.vertex_count() > 0 && g.vb_buf_gpuva != 0 {
                    if canon.orig_vertex_format == dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED
                        && g.vb_byte_off < 32
                    {
                        continue;
                    }
                    let vcount = g.raw.vertex_count();
                    let out_bytes = u64::from(vcount) * 12;
                    let Some(ring_off) = self.alloc_unpack(out_bytes) else {
                        continue;
                    };
                    let params: [u32; 8] = [
                        vcount,
                        canon.orig_vertex_format,
                        canon.clean_vertex_stride as u32,
                        g.vb_byte_off,
                        ring_off as u32,
                        0,
                        0,
                        0,
                    ];
                    // SAFETY: valid compute PSO, root signature, and live GPUVAs.
                    unsafe {
                        list.SetComputeRootSignature(&self.unpack_vb_rs);
                        list.SetPipelineState(&self.unpack_vb_pso);
                        list.SetComputeRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, g.vb_buf_gpuva);
                        list.SetComputeRootUnorderedAccessView(2, self.unpack_ring_gpuva);
                        list.Dispatch(vcount.div_ceil(64).max(1), 1, 1);
                    }
                    pc_desc.vertex_buffer = self.unpack_ring_gpuva + ring_off;
                    pc_desc.vertex_stride = 12;
                    any_unpacked = true;
                } else {
                    pc_desc.vertex_buffer = g.vb_buf_gpuva.saturating_add(u64::from(g.vb_byte_off));
                }

                if (canon.needs_index_unpack || canon.winding_swap)
                    && (g.raw.index_count() > 0 || g.raw.vertex_count() >= 3)
                {
                    let (tri_count, unpack_mode, src_gpuva, src_off) =
                        if canon.orig_index_format == dxgi_fmt::R16_TYPELESS_MESHLET
                            && g.ib_buf_gpuva != 0
                        {
                            (g.raw.index_count() / 3, 0u32, g.ib_buf_gpuva, g.ib_byte_off)
                        } else if g.raw.index_count() > 0 && g.ib_buf_gpuva != 0 {
                            (g.raw.index_count() / 3, 1u32, g.ib_buf_gpuva, g.ib_byte_off)
                        } else {
                            (g.raw.vertex_count() / 3, 2u32, self.unpack_ring_gpuva, 0u32)
                        };
                    if tri_count > 0 {
                        let out_bytes = (u64::from(tri_count) * 6).next_multiple_of(4);
                        let Some(ring_off) = self.alloc_unpack(out_bytes) else {
                            continue;
                        };
                        let params: [u32; 8] = [
                            tri_count,
                            unpack_mode,
                            u32::from(canon.winding_swap),
                            src_off,
                            ring_off as u32,
                            0,
                            0,
                            0,
                        ];
                        // SAFETY: valid compute PSO, root signature, and live GPUVAs.
                        unsafe {
                            list.SetComputeRootSignature(&self.unpack_ib_rs);
                            list.SetPipelineState(&self.unpack_ib_pso);
                            list.SetComputeRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, src_gpuva);
                            list.SetComputeRootUnorderedAccessView(2, self.unpack_ring_gpuva);
                            list.Dispatch(tri_count.div_ceil(2).div_ceil(64).max(1), 1, 1);
                        }
                        pc_desc.index_buffer = self.unpack_ring_gpuva + ring_off;
                        pc_desc.f1_lo = dxgi_fmt::R16_UINT;
                        pc_desc.f2_lo = tri_count * 3;
                        any_unpacked = true;
                    }
                } else if g.ib_buf_gpuva != 0 && g.raw.index_count() > 0 {
                    pc_desc.index_buffer = g.ib_buf_gpuva.saturating_add(u64::from(g.ib_byte_off));
                } else {
                    pc_desc.index_buffer = 0;
                }
            } else {
                // Procedural AABB geometry.
                geom_records.push(RtGeomRecord::default());
            }

            d3d_geoms.push(to_d3d12_geometry_desc(&pc_desc));
        }

        if d3d_geoms.is_empty() {
            let entry = reg.insert(title_blas_va, 0, 0, true, 0, false);
            return (Some(entry), any_unpacked);
        }

        if any_unpacked {
            // RX 6800-legal Enhanced Buffer Barrier: COMPUTE_SHADING/UAV -> BUILD_RTAS/SRV.
            // SAFETY: open command list and live unpack_ring.
            unsafe {
                Self::buffer_barrier(
                    list,
                    &self.unpack_ring,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                );
            }
            HOOK_COUNTS[5].fetch_add(1, Ordering::Relaxed);
        }

        let build_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
            | if emit_compaction {
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION
            } else {
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE
            };
        let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: build_flags,
            NumDescs: d3d_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: d3d_geoms.as_ptr(),
            },
        };
        let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: live device5 and valid BLAS inputs.
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut prebuild);
        }
        if prebuild.ResultDataMaxSizeInBytes == 0 {
            let entry = reg.insert(title_blas_va, 0, 0, true, 0, false);
            return (Some(entry), any_unpacked);
        }

        let Some(slice) = reg.allocate_as_for_mode(mode, &self.device, prebuild.ResultDataMaxSizeInBytes)
        else {
            return (None, any_unpacked);
        };
        let Some(scratch_gpuva) = self.alloc_scratch(prebuild.ScratchDataSizeInBytes) else {
            reg.free_slice(slice);
            return (None, any_unpacked);
        };

        let blas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: slice.pc_gpuva,
            Inputs: blas_inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_gpuva,
        };
        // SAFETY: open list4, valid AS/scratch/geometry GPUVAs.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(&blas_desc, None);
            Self::as_global_barrier(
                list,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO
                    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_ALL_SHADING,
            );
        }

        if any_unpacked {
            // Restore unpack_ring to UAV-writable before any subsequent unpack/patch in this list.
            unsafe {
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

        // Emit COMPACTED_SIZE postbuild info -> READBACK ring for asynchronous compaction.
        if emit_compaction {
            let slot = self.postbuild_next_slot;
            self.postbuild_next_slot = (self.postbuild_next_slot + 1) % COMPACT_RING_SLOTS;
            let byte_off = (slot * 8) as u64;
            let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: self.postbuild_uav_gpuva + byte_off,
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            };
            // SAFETY: open list4, valid postbuild UAV and built BLAS GPUVA.
            unsafe {
                list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[slice.pc_gpuva]);
                Self::buffer_barrier(
                    list,
                    &self.postbuild_uav,
                    D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                );
                list.CopyBufferRegion(&self.postbuild_rb, byte_off, &self.postbuild_uav, byte_off, 8);
                Self::buffer_barrier(
                    list,
                    &self.postbuild_uav,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                );
            }
            self.uncommitted_compacts.push(PendingCompact {
                title_va: title_blas_va,
                uncompacted_slice: slice,
                rb_slot: slot,
                fence_value: 0,
            });
        }

        // Upload resident RtGeomRecords into `SLOT_RT_GEOM_TABLE` (`t252`).
        let geom_base = reg.alloc_geom_base(geom_records.len() as u32);
        let rec_bytes = (geom_records.len() * size_of::<RtGeomRecord>()) as u64;
        if (geom_base as u64) + (geom_records.len() as u64) <= u64::from(RT_GEOM_MAX_RECORDS)
            && let Some(up_off) = self.alloc_geom_upload(rec_bytes)
        {
            let dst_off = u64::from(RT_GEOM_RECORDS_OFFSET)
                + u64::from(geom_base) * u64::from(RT_GEOM_RECORD_BYTES);
            // SAFETY: persistently mapped upload ring with bounds checked above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    geom_records.as_ptr().cast::<u8>(),
                    self.geom_upload_ptr.add(up_off as usize),
                    rec_bytes as usize,
                );
                Self::buffer_barrier(
                    list,
                    &self.geom_table,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                );
                list.CopyBufferRegion(&self.geom_table, dst_off, &self.geom_upload, up_off, rec_bytes);
                Self::buffer_barrier(
                    list,
                    &self.geom_table,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_ALL_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                );
            }
            HOOK_COUNTS[11].fetch_add(geom_records.len() as u64, Ordering::Relaxed);
        }

        let entry = reg.insert(title_blas_va, slice.pc_gpuva, geom_base, false, slice.size, false);
        if let Some(old_slice) = reg.replace_slice(title_blas_va, slice) {
            self.uncommitted_free_slices.push(old_slice);
        }
        HOOK_COUNTS[4].fetch_add(1, Ordering::Relaxed);
        (Some(entry), any_unpacked)
    }

    /// Drains ready compaction readbacks (up to `max_per_call`), executing
    /// `CopyRaytracingAccelerationStructure(COMPACT)` into the GPU-only `DEFAULT` sub-heap
    /// and scheduling the displaced uncompacted slice for retirement after GPU fence lands.
    pub fn drain_compactions_on_list(
        &mut self,
        reg: &mut RtasRegistry,
        mode: RtMode,
        list: &ID3D12GraphicsCommandList,
        max_per_call: usize,
    ) -> usize {
        if self.ready_compacts.is_empty() {
            return 0;
        }
        let Ok(list4) = list.cast::<ID3D12GraphicsCommandList4>() else {
            return 0;
        };
        let mut compacted = 0usize;
        while compacted < max_per_call {
            let Some(job) = self.ready_compacts.pop_front() else {
                break;
            };
            // Verify entry still points to this uncompacted BLAS (wasn't rebuilt or evicted).
            let Some(cur) = reg.get(job.title_va) else {
                continue;
            };
            if cur.compacted || cur.pc_gpuva != job.uncompacted_slice.pc_gpuva {
                continue;
            }
            let target_size = job.compacted_size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
            if target_size == 0 || target_size >= job.uncompacted_slice.size {
                continue;
            }
            let Some(compact_slice) = reg.allocate_as_for_mode(mode, &self.device, target_size)
            else {
                break;
            };
            // SAFETY: open list4, live source and compacted destination AS GPUVAs.
            unsafe {
                list4.CopyRaytracingAccelerationStructure(
                    compact_slice.pc_gpuva,
                    job.uncompacted_slice.pc_gpuva,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
                );
            }
            if let Some((_, Some(old_slice))) = reg.mark_compacted_deferred(
                job.title_va,
                compact_slice.pc_gpuva,
                compact_slice.size,
                Some(compact_slice),
            ) {
                self.uncommitted_free_slices.push(old_slice);
            }
            compacted += 1;
        }
        if compacted > 0 {
            // SAFETY: open command list.
            unsafe {
                Self::as_global_barrier(
                    list,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_ALL_SHADING,
                );
            }
            HOOK_COUNTS[8].fetch_add(compacted as u64, Ordering::Relaxed);
        }
        compacted
    }

    /// Records a TLAS build onto `list`:
    /// `TLAS_PATCH_HLSL` (40-bit Xbox BLAS VA `+0x38` -> PC BLAS GPUVA + `blas_geom_base[inst]` into `t252`)
    /// -> RX 6800-legal Enhanced Buffer Barriers -> `BuildRaytracingAccelerationStructure(TLAS, PREFER_FAST_BUILD)`
    /// -> register in `RtasRegistry` + assign permanent 64-slot `RtasBank` slot!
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
        if title_tlas_va == 0 {
            return None;
        }
        if instance_count == 0 || src_instances_gpuva == 0 {
            let entry = reg.insert(title_tlas_va, 0, 0, false, 0, true);
            let slot = bank.assign(title_tlas_va, 0);
            return Some((entry, slot));
        }
        let Ok(list4) = list.cast::<ID3D12GraphicsCommandList4>() else {
            return None;
        };

        // 1. Build and upload open-addressed GPU BLAS hash table for `TLAS_PATCH_HLSL`.
        let hash_table = reg.build_gpu_hash_table(64);
        let hash_bytes = (hash_table.len() * size_of::<TlasHashEntry>()) as u64;
        let hash_off = self.alloc_hash_upload(hash_bytes)?;
        // SAFETY: persistently mapped upload ring with bounds checked by `alloc_hash_upload`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                hash_table.as_ptr().cast::<u8>(),
                self.tlas_hash_upload_ptr.add(hash_off as usize),
                hash_bytes as usize,
            );
        }
        let hash_gpuva = self.tlas_hash_upload_gpuva + hash_off;

        // 2. Allocate patched PC instance desc slice in 32 MiB transient `unpack_ring`.
        let inst_bytes = u64::from(instance_count) * 64;
        let dst_inst_off = self.alloc_unpack(inst_bytes)?;
        let dst_inst_gpuva = self.unpack_ring_gpuva + dst_inst_off;

        // 3. Dispatch `TLAS_PATCH_HLSL` -> writes patched PC instances (`u0`) and `blas_geom_base[inst]` (`u1`).
        let params: [u32; 4] = [
            instance_count,
            (hash_table.len() - 1) as u32,
            hash_table.len().min(64) as u32,
            0,
        ];
        // SAFETY: open command list, valid PSO/RS, live GPUVAs.
        unsafe {
            Self::buffer_barrier(
                list,
                &self.geom_table,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COMMON,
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
            // unpack_ring: COMPUTE_SHADING/UAV -> BUILD_RTAS/SRV
            // geom_table:  COMPUTE_SHADING/UAV -> ALL_SHADING/SRV
            Self::buffer_barrier(
                list,
                &self.unpack_ring,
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

        // 4. Query TLAS prebuild info (`PREFER_FAST_BUILD`) & build native PC TLAS.
        let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: instance_count,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: dst_inst_gpuva,
            },
        };
        let mut prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: live device5 and valid TLAS inputs.
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut prebuild);
        }
        if prebuild.ResultDataMaxSizeInBytes == 0 {
            let entry = reg.insert(title_tlas_va, 0, 0, false, 0, true);
            let slot = bank.assign(title_tlas_va, 0);
            return Some((entry, slot));
        }

        let slice = reg.allocate_as_for_mode(mode, &self.device, prebuild.ResultDataMaxSizeInBytes)?;
        let Some(scratch_gpuva) = self.alloc_scratch(prebuild.ScratchDataSizeInBytes) else {
            reg.free_slice(slice);
            return None;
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

        let entry = reg.insert(title_tlas_va, slice.pc_gpuva, 0, false, slice.size, true);
        if let Some(old_slice) = reg.replace_slice(title_tlas_va, slice) {
            self.uncommitted_free_slices.push(old_slice);
        }
        let bank_slot = bank.assign(title_tlas_va, slice.pc_gpuva);
        HOOK_COUNTS[9].fetch_add(1, Ordering::Relaxed);
        Some((entry, bank_slot))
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
            list4.CopyRaytracingAccelerationStructure(dst_slice.pc_gpuva, src_entry.pc_gpuva, d3d_mode);
            Self::as_global_barrier(
                list,
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_ALL_SHADING,
            );
        }
        reg.insert(
            dest_va,
            dst_slice.pc_gpuva,
            src_entry.geom_base,
            copy_mode == 1 || src_entry.compacted,
            dst_slice.size,
            src_entry.is_tlas,
        );
        if let Some(old_slice) = reg.replace_slice(dest_va, dst_slice) {
            self.uncommitted_free_slices.push(old_slice);
        }
        HOOK_COUNTS[10].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Associates all uncommitted compaction readbacks and retiring slices with `fence_value`.
    pub fn commit_flight(&mut self, fence_value: u64) {
        for mut pc in self.uncommitted_compacts.drain(..) {
            pc.fence_value = fence_value;
            self.in_flight_compacts.push_back(pc);
        }
        for slice in self.uncommitted_free_slices.drain(..) {
            self.in_flight_free_slices.push_back((fence_value, slice));
        }
        for buf in self.uncommitted_temp_bufs.drain(..) {
            self.in_flight_temp_bufs.push_back((fence_value, buf));
        }
    }

    /// Harvests completed compaction readbacks and frees retired AS slices whose GPU fence landed.
    pub fn reclaim(&mut self, reg: &mut RtasRegistry, completed_fence: u64) -> (usize, usize) {
        let mut ready_added = 0usize;
        while let Some(front) = self.in_flight_compacts.front() {
            if front.fence_value <= completed_fence {
                let pc = self.in_flight_compacts.pop_front().unwrap();
                // SAFETY: GPU fence landed and `rb_slot < COMPACT_RING_SLOTS`.
                let compacted_size = unsafe { *self.postbuild_rb_ptr.add(pc.rb_slot) };
                if compacted_size > 0 && compacted_size < pc.uncompacted_slice.size {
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
        let mut freed_slices = 0usize;
        while let Some(&(fence, _)) = self.in_flight_free_slices.front() {
            if fence <= completed_fence {
                let (_, slice) = self.in_flight_free_slices.pop_front().unwrap();
                reg.free_slice(slice);
                freed_slices += 1;
            } else {
                break;
            }
        }
        while let Some(&(fence, _)) = self.in_flight_temp_bufs.front() {
            if fence <= completed_fence {
                let _ = self.in_flight_temp_bufs.pop_front();
            } else {
                break;
            }
        }
        (ready_added, freed_slices)
    }

    pub fn ready_compactions_len(&self) -> usize {
        self.ready_compacts.len()
    }

    pub fn in_flight_free_slices_len(&self) -> usize {
        self.in_flight_free_slices.len() + self.uncommitted_free_slices.len()
    }
}

/// Global lazy [`DxrRuntime`] (`None` until first DXR execution when `RtMode::Shadow | RtMode::Hw`).
#[cfg(windows)]
static DXR_RUNTIME: Mutex<Option<DxrRuntime>> = Mutex::new(None);
#[cfg(windows)]
static DXR_RUNTIME_TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Cache of permanent `HostHeap` raw SRV slots per resident `(heap_id, shadow_id)` for `RtGeomRecord`.
#[cfg(windows)]
static SHADOW_SRV_SLOTS: OnceLock<Mutex<HashMap<(u64, u64), u32>>> = OnceLock::new();

#[cfg(windows)]
fn ensure_shadow_srv_slot(shadow: &std::sync::Arc<crate::shadow::Shadow>) -> u32 {
    let cache = SHADOW_SRV_SLOTS.get_or_init(|| Mutex::new(HashMap::new()));
    let shadow_id = shadow.id();
    let heap_id = match crate::descriptor::with_view_heap(|h| h.id()) {
        Some(id) => id,
        None => return 0,
    };
    if let Some(&slot) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(heap_id, shadow_id))
    {
        return slot;
    }
    let allocated = crate::descriptor::with_view_heap(|h| {
        if h.id() != heap_id {
            return None;
        }
        let slot = h.dynamic(1)?;
        h.raw_at(slot, &shadow.buffer, 0, shadow.width());
        Some(slot)
    })
    .flatten();
    if let Some(slot) = allocated {
        cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((heap_id, shadow_id), slot);
        slot
    } else {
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
                && let Some(rt) = DxrRuntime::new(&host.device)
            {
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
        crate::descriptor::host::update_rtas_bank_slot(0, newly_built_null_tlas);
        crate::descriptor::host::refresh_rtas_views(0, 0);
    }
    out
}

#[cfg(windows)]
fn resolve_geom_for_host(hl: &crate::host::HostList, raw: &RawGeometryDesc) -> ResolvedGeomInput {
    if raw.geom_type != 0 {
        return ResolvedGeomInput {
            raw: *raw,
            vb_buf_gpuva: 0,
            vb_byte_off: 0,
            vb_host_slot: 0,
            ib_buf_gpuva: 0,
            ib_byte_off: 0,
            ib_host_slot: 0,
            transform_gpuva: 0,
        };
    }
    let canon = canonicalize_geometry_desc(raw);
    let (vb_buf_gpuva, vb_byte_off, vb_host_slot) = if raw.vertex_buffer != 0 && raw.vertex_count() > 0 {
        let vb_bytes = u64::from(raw.vertex_count())
            .saturating_mul(canon.clean_vertex_stride.max(12))
            .max(64);
        let query_va = if canon.orig_vertex_format == dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED {
            raw.vertex_buffer.saturating_sub(32)
        } else {
            raw.vertex_buffer
        };
        let query_len = if query_va < raw.vertex_buffer {
            vb_bytes.saturating_add(32)
        } else {
            vb_bytes
        };
        if let Some(sh) = crate::shadow::find(query_va, query_len)
            .or_else(|| crate::shadow::find(raw.vertex_buffer, vb_bytes))
        {
            sh.refresh(hl, query_va.max(sh.span().0), query_len);
            let slot = ensure_shadow_srv_slot(&sh);
            (sh.buffer_gpu(), sh.offset(raw.vertex_buffer) as u32, slot)
        } else {
            (0, 0, 0)
        }
    } else {
        (0, 0, 0)
    };

    let (ib_buf_gpuva, ib_byte_off, ib_host_slot) = if raw.index_buffer != 0 && raw.index_count() > 0 {
        let ib_bytes = if canon.orig_index_format == dxgi_fmt::R16_TYPELESS_MESHLET {
            meshlet_ib_byte_span(raw.index_count(), |off| {
                // SAFETY: title memory VA read only if page is mapped; guard via shadow range if present.
                let addr = raw.index_buffer.checked_add(off)?;
                crate::shadow::find(addr, 4).and_then(|_| {
                    Some(unsafe { (addr as *const u32).read_unaligned() })
                })
            })
        } else {
            let elem = if canon.orig_index_format == dxgi_fmt::R32_UINT { 4u64 } else { 2u64 };
            u64::from(raw.index_count()).saturating_mul(elem)
        };
        if let Some(sh) = crate::shadow::find(raw.index_buffer, ib_bytes.max(16)) {
            sh.refresh(hl, raw.index_buffer, ib_bytes.max(16));
            let slot = ensure_shadow_srv_slot(&sh);
            (sh.buffer_gpu(), sh.offset(raw.index_buffer) as u32, slot)
        } else {
            (0, 0, 0)
        }
    } else {
        (0, 0, 0)
    };

    let transform_gpuva = if raw.f0 != 0 {
        if let Some(sh) = crate::shadow::find(raw.f0, 48) {
            sh.refresh(hl, raw.f0, 48);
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
        vb_host_slot,
        ib_buf_gpuva,
        ib_byte_off,
        ib_host_slot,
        transform_gpuva,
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
        // Empty BLAS -> immediate null PC GPUVA (`0`).
        if hdr.num_descs == 0 || geoms.is_empty() {
            let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.insert(hdr.dest_va, 0, 0, true, 0, false);
            HOOK_COUNTS[6].fetch_add(1, Ordering::Relaxed);
            return;
        }

        // Resolve resident shadows BEFORE acquiring DXR runtime lock (avoids lock-order inversion).
        let resolved: Vec<ResolvedGeomInput> = geoms
            .iter()
            .map(|g| resolve_geom_for_host(hl, g))
            .collect();

        hl.list.flush_barriers();
        let raw_list = hl.list.raw();
        let cur_frame = crate::frame::current();
        let blas_cap = max_blas_per_frame();

        let clobbered = with_runtime(|rt| {
            let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
            // Reset burst governor on frame boundary.
            if rt.governor_frame != cur_frame {
                rt.governor_frame = cur_frame;
                rt.governor_blas_this_frame = 0;
            }
            // Drain any completed compaction readbacks first (bounded to 8/call).
            rt.drain_compactions_on_list(&mut reg, mode, raw_list, 8);

            // Burst Governor: cap heavy BLAS builds per frame (`VICTORY_RT_MAX_BLAS_PER_FRAME`, default 24).
            if rt.governor_blas_this_frame >= blas_cap {
                if rt.deferred_blas.len() < MAX_DEFERRED_BLAS {
                    rt.deferred_blas.push_back(DeferredBlas {
                        hdr: *hdr,
                        geoms: geoms.to_vec(),
                        rehydrate,
                    });
                }
                HOOK_COUNTS[7].fetch_add(1, Ordering::Relaxed);
                return false;
            }
            rt.governor_blas_this_frame += 1;
            let emit_compact = !rehydrate;
            let (_, did_dispatch) = rt.build_blas_resolved(
                &mut reg,
                mode,
                raw_list,
                hdr.dest_va,
                &resolved,
                emit_compact,
            );
            did_dispatch
        })
        .unwrap_or(false);

        if clobbered {
            hl.mark_clobbered();
        }
    } else if hdr.kind == 0 {
        // TLAS build: never throttled by BLAS burst governor; also drains deferred BLASes if budget remains.
        let src_inst_gpuva = if hdr.instance_descs_va != 0 && hdr.num_descs > 0 {
            let bytes = u64::from(hdr.num_descs).saturating_mul(64);
            if let Some(sh) = crate::shadow::find(hdr.instance_descs_va, bytes) {
                sh.refresh(hl, hdr.instance_descs_va, bytes);
                sh.gpu(hdr.instance_descs_va)
            } else {
                0
            }
        } else {
            0
        };

        // Drain up to 4 deferred BLAS builds before TLAS if frame governor has budget left.
        let cur_frame = crate::frame::current();
        let blas_cap = max_blas_per_frame();
        let deferred_batch: Vec<DeferredBlas> = with_runtime(|rt| {
            if rt.governor_frame != cur_frame {
                rt.governor_frame = cur_frame;
                rt.governor_blas_this_frame = 0;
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
            batch
        })
        .unwrap_or_default();

        for item in deferred_batch {
            execute_build_rtas(hl, &item.hdr, &item.geoms, item.rehydrate);
        }

        hl.list.flush_barriers();
        let raw_list = hl.list.raw();

        let tlas_update: Option<(u32, u64)> = with_runtime(|rt| {
            let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
            let mut bank = rtas_bank().write().unwrap_or_else(|e| e.into_inner());
            rt.drain_compactions_on_list(&mut reg, mode, raw_list, 8);
            rt.build_tlas_resolved(
                &mut reg,
                &mut bank,
                mode,
                raw_list,
                hdr.dest_va,
                src_inst_gpuva,
                hdr.num_descs,
            )
            .map(|(entry, slot)| (slot, entry.pc_gpuva))
        })
        .flatten();

        // Always mark clobbered because TLAS_PATCH_HLSL binds compute RS/PSO.
        if hdr.num_descs > 0 && src_inst_gpuva != 0 {
            hl.mark_clobbered();
        }

        // Notify `descriptor/host.rs` OUTSIDE `DXR_RUNTIME`, `RtasRegistry`, and `RtasBank` locks!
        if let Some((bank_slot, pc_tlas_gpuva)) = tlas_update {
            if bank_slot != 0 {
                crate::descriptor::host::update_rtas_bank_slot(bank_slot, pc_tlas_gpuva);
            }
            crate::descriptor::host::refresh_rtas_views(hdr.dest_va, pc_tlas_gpuva);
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
    let raw_list = hl.list.raw();
    let _ = with_runtime(|rt| {
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        rt.copy_as_on_list(&mut reg, mode, raw_list, dest_va, src_va, copy_mode)
    });
}

/// Called from `host.rs::submit_with` after `queue.Signal(&fence, fence_value)`.
/// Strictly O(1) no-op when `RtMode::Off`.
#[cfg(windows)]
pub(crate) fn commit_flight(fence_value: u64) {
    if !rt_mode().uses_dxr() {
        return;
    }
    if let Ok(mut bank) = rtas_bank().write() {
        bank.commit_flight(fence_value);
    }
    if let Ok(mut guard) = DXR_RUNTIME.lock()
        && let Some(rt) = guard.as_mut()
    {
        rt.commit_flight(fence_value);
    }
}

/// Called from `host.rs::land()` once GPU submissions up to `completed_fence` have finished.
/// Strictly O(1) no-op when `RtMode::Off`.
#[cfg(windows)]
pub(crate) fn reclaim(completed_fence: u64) {
    if !rt_mode().uses_dxr() {
        return;
    }
    if let Ok(mut bank) = rtas_bank().write() {
        bank.reclaim(completed_fence);
    }
    if let Ok(mut guard) = DXR_RUNTIME.lock()
        && let Some(rt) = guard.as_mut()
    {
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        rt.reclaim(&mut reg, completed_fence);
    }
}

/// Synchronous submit completion hook called from `host.rs` when `VICTORY_LATE_WAIT=0`.
/// Strictly O(1) no-op when `RtMode::Off`.
#[cfg(windows)]
pub(crate) fn reclaim_sync(fence_value: u64) {
    if !rt_mode().uses_dxr() {
        return;
    }
    commit_flight(fence_value);
    reclaim(fence_value);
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
    uint count;         // vertex_count (unpack_vertices) or tri_count (unpack_indices)
    uint format_or_mode;// DXGI_FORMAT (unpack_vertices) or 0=meshlet53 / 1=u16 / 2=non-indexed
    uint stride_or_flags;// clean vertex stride (unpack_vertices) or flags bit0=bit15 winding swap
    uint src_offset;    // byte offset in src_buf (for vfmt=16, 32B quantizer header is at src_offset - 32)
    uint dst_offset;    // byte offset in dst_buf
    uint pad0;
    uint pad1;
    uint pad2;
};

ByteAddressBuffer src_buf : register(t0);
RWByteAddressBuffer dst_buf : register(u0);

float decode_snorm8(uint b) {
    int s = asint((b & 0xFFu) << 24u) >> 24;
    return max((float)s / 127.0f, -1.0f);
}

uint load_u16(uint byte_addr) {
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
    } else if (format_or_mode == 11u) {
        // DXGI_FORMAT_R16G16B16A16_UNORM
        uint2 w = src_buf.Load2(addr);
        pos = float3(
            (float)(w.x & 0xFFFFu) / 65535.0f,
            (float)((w.x >> 16u) & 0xFFFFu) / 65535.0f,
            (float)(w.y & 0xFFFFu) / 65535.0f
        );
    } else if (format_or_mode == 24u) {
        // DXGI_FORMAT_R10G10B10A2_UNORM
        uint w = src_buf.Load(addr);
        pos = float3(
            (float)(w & 0x3FFu) / 1023.0f,
            (float)((w >> 10u) & 0x3FFu) / 1023.0f,
            (float)((w >> 20u) & 0x3FFu) / 1023.0f
        );
    } else if (format_or_mode == 28u) {
        // DXGI_FORMAT_R8G8B8A8_UNORM
        uint w = src_buf.Load(addr);
        pos = float3(
            (float)(w & 0xFFu) / 255.0f,
            (float)((w >> 8u) & 0xFFu) / 255.0f,
            (float)((w >> 16u) & 0xFFu) / 255.0f
        );
    } else if (format_or_mode == 31u) {
        // DXGI_FORMAT_R8G8B8A8_SNORM
        uint w = src_buf.Load(addr);
        pos = float3(
            decode_snorm8(w),
            decode_snorm8(w >> 8u),
            decode_snorm8(w >> 16u)
        );
    } else if (format_or_mode == 35u) {
        // DXGI_FORMAT_R16G16_UNORM
        uint w = src_buf.Load(addr);
        pos = float3(
            (float)(w & 0xFFFFu) / 65535.0f,
            (float)((w >> 16u) & 0xFFFFu) / 65535.0f,
            0.0f
        );
    } else if (format_or_mode == 49u) {
        // DXGI_FORMAT_R8G8_UNORM (unaligned-safe for 2-byte stride)
        uint aligned = addr & ~3u;
        uint shift = (addr & 3u) * 8u;
        uint w = src_buf.Load(aligned);
        uint b0 = (w >> shift) & 0xFFu;
        uint b1 = (shift == 24u) ? (src_buf.Load(aligned + 4u) & 0xFFu) : ((w >> (shift + 8u)) & 0xFFu);
        pos = float3((float)b0 / 255.0f, (float)b1 / 255.0f, 0.0f);
    } else if (format_or_mode == 51u) {
        // DXGI_FORMAT_R8G8_SNORM (unaligned-safe for 2-byte stride)
        uint aligned = addr & ~3u;
        uint shift = (addr & 3u) * 8u;
        uint w = src_buf.Load(aligned);
        uint b0 = (w >> shift) & 0xFFu;
        uint b1 = (shift == 24u) ? (src_buf.Load(aligned + 4u) & 0xFFu) : ((w >> (shift + 8u)) & 0xFFu);
        pos = float3(decode_snorm8(b0), decode_snorm8(b1), 0.0f);
    } else {
        // R32G32B32_FLOAT passthrough
        pos = asfloat(src_buf.Load3(addr));
    }

    dst_buf.Store3(dst_offset + vid * 12u, asuint(pos));
}

uint3 decode_triangle(uint tri) {
    uint i0 = 0u;
    uint i1 = 0u;
    uint i2 = 0u;

    if (format_or_mode == 0u) {
        // Rockstar meshlet-compressed IB (IndexFormat == 53, DXGI_FORMAT_R16_TYPELESS).
        uint2 hdr = src_buf.Load2(src_offset);
        uint num_clusters = hdr.x & 0x1FFFFu;
        uint num_tri_dwords = hdr.y;
        uint prim_base = 12u + (num_clusters << 4u);
        uint vert_table_base = prim_base + (num_tri_dwords << 2u);

        uint tri_word = src_buf.Load(src_offset + prim_base + (tri << 2u));
        uint cluster_id = tri_word >> 21u;
        uint2 ch = src_buf.Load2(src_offset + 12u + (cluster_id << 4u));
        uint vert_off = ((ch.x << 2u) & 0x10000u) | (ch.y & 0xFFFFu);

        uint base_bytes = src_offset + vert_table_base + (vert_off << 1u);
        i0 = load_u16(base_bytes + ((tri_word << 1u) & 0xFEu));
        i1 = load_u16(base_bytes + ((tri_word >> 6u) & 0xFEu));
        i2 = load_u16(base_bytes + ((tri_word >> 13u) & 0xFEu));
    } else if (format_or_mode == 1u) {
        // Flat R16_UINT input (for bit15 winding swap).
        uint base_bytes = src_offset + tri * 6u;
        i0 = load_u16(base_bytes);
        i1 = load_u16(base_bytes + 2u);
        i2 = load_u16(base_bytes + 4u);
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

[RootSignature(TLAS_PATCH_RS)]
[numthreads(64, 1, 1)]
void patch_instances(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= instance_count) {
        return;
    }

    uint base = idx * 64u;
    // Preserve bytes 0x00..0x38 bit-for-bit (Transform3x4, InstanceID|Mask, InstanceContributionToHitGroupIndex|Flags).
    uint4 r0 = src_instances.Load4(base);
    uint4 r1 = src_instances.Load4(base + 16u);
    uint4 r2 = src_instances.Load4(base + 32u);
    uint2 r3 = src_instances.Load2(base + 48u);
    uint2 xbox_va = src_instances.Load2(base + 56u);

    dst_instances.Store4(base, r0);
    dst_instances.Store4(base + 16u, r1);
    dst_instances.Store4(base + 32u, r2);
    dst_instances.Store2(base + 48u, r3);

    uint2 pc_va = uint2(0u, 0u);
    uint geom_base = 0u;

    if (xbox_va.x != 0u || xbox_va.y != 0u) {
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

        assert_eq!(parse_rt_tier(None, RtPreset::Rt30), 1);
        assert_eq!(parse_rt_tier(None, RtPreset::Full), 2);
        assert_eq!(parse_rt_tier(Some("0"), RtPreset::Full), 0);
        assert_eq!(parse_rt_tier(Some("2"), RtPreset::Rt30), 2);
        assert_eq!(parse_rt_tier(Some("99"), RtPreset::Rt30), 2);

        assert_eq!(parse_max_blas_per_frame(None), DEFAULT_MAX_BLAS_PER_FRAME);
        assert_eq!(DEFAULT_MAX_BLAS_PER_FRAME, 24);
        assert_eq!(parse_max_blas_per_frame(Some("0")), 1);
        assert_eq!(parse_max_blas_per_frame(Some("48")), 48);
        assert_eq!(parse_max_blas_per_frame(Some("99999")), 4096);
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
                commit_flight(1);
                reclaim(1);
                reclaim_sync(1);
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

            // 4 instances: mapped A, unmapped, null (0), mapped B.
            // Each carries distinct InstanceContributionToHitGroupIndex at +0x34!
            let cases: [(u64, u32, u64, u32); 4] = [
                (va_a, 0x0500_1234, 0x0000_7000_0010_0100, 17),
                (va_unmapped, 0x0300_5678, 0, 0),
                (0, 0x0100_9ABC, 0, 0),
                (va_b, 0x0700_DEF0, 0x0000_7000_0020_0300, 42),
            ];
            let mut src_inst_bytes = vec![0u8; cases.len() * 64];
            for (i, &(va, hit_group_and_flags, _, _)) in cases.iter().enumerate() {
                let base = i * 64;
                // Identity 3x4 with unique translation per instance.
                let xform: [f32; 12] = [
                    1.0, 0.0, 0.0, (i as f32) * 10.0,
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
            for (i, &(_, _, want_pc_va, want_geom)) in cases.iter().enumerate() {
                let base = i * 64;
                // First 56 bytes (incl. +0x34 InstanceContributionToHitGroupIndex) MUST be bit-identical!
                assert_eq!(
                    &out_inst[base..base + 56],
                    &src_inst_bytes[base..base + 56],
                    "{label}: instance {i} bytes 0x00..0x38 mutated!"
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
                vb_host_slot: 777,
                ib_buf_gpuva: unsafe { ib_buf.GetGPUVirtualAddress() },
                ib_byte_off: 0,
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
            rt.commit_flight(1);
            let (ready_added, _) = rt.reclaim(&mut reg, 1);
            eprintln!("end-to-end DXR 1.1: ready_compacts={ready_added}");
            let compacted_count = rt.drain_compactions_on_list(&mut reg, RtMode::Hw, &rig.list, 8);
            if compacted_count > 0 {
                rig.execute_and_wait();
                rig.assert_no_debug_errors("end-to-end CopyRaytracingAccelerationStructure(COMPACT)");
                rt.commit_flight(2);
                let (_, freed_slices) = rt.reclaim(&mut reg, 2);
                assert_eq!(freed_slices, 1, "uncompacted BLAS slice must retire after fence lands");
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
            }
            rig.execute_and_wait();
            rig.assert_no_debug_errors("end-to-end TLAS_PATCH + TLAS + geom_table readback");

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
            rt.commit_flight(3);
            bank.commit_flight(3);
            assert_eq!(bank.reclaim(3), 1);
            let (_, freed_tlas) = rt.reclaim(&mut reg, 3);
            assert_eq!(freed_tlas, 1);

            eprintln!(
                "DXR 1.1 end-to-end PASS on RX 6800: BLAS={:#x} (compacted={}), TLAS={:#x}, bank_slot={}, subheap={:.1} MiB",
                reg.get(title_blas_va).unwrap().pc_gpuva,
                reg.get(title_blas_va).unwrap().compacted,
                tlas_entry2.pc_gpuva,
                bank_slot2,
                reg.subheap_committed_bytes() as f64 / (1024.0 * 1024.0),
            );
        }
    }
}
