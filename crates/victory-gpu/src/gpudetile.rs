//! GPU compute detiler for console-tiled (RDNA2 / GFX10.3) texture uploads.
//!
//! Instead of detiling console-swizzled textures on the CPU into 256-byte
//! row-pitched staging buffers (`Layout::detile`), eligible textures (`>= 16 KiB`,
//! non-XOR single-sampled `MICRO[0..2]` x `{1,2,4,8,16}B` x `{256B,4K,64K}`)
//! copy raw tiled console bytes straight into `STAGING` (eliminating 256B
//! row-pitch staging bloat) and dispatch a batched `cs_5_1` bit-scatter compute
//! pass into a 32 MiB device-local `DEFAULT` UAV scratch ring, followed by an
//! RX 6800-compliant Enhanced Buffer Barrier (`COMPUTE_SHADING/UAV -> COPY/COPY_SOURCE`)
//! and `CopyTextureRegion` into each destination `HostTexture`.
//!
//! Rollback switch: `VICTORY_GPU_DETILE=0` (default ON).
//! Tiny (`< 16 KiB`), linear, XOR, MSAA, oversized, or scratch-ring-overflow
//! uploads fall back cleanly to CPU `Layout::detile`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_formats::texture::{Layout, Swizzle};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::{Interface, s};

use crate::host::{Host, HostList, enhanced_barriers, transition};
use crate::texture::PreludeUpload;

/// Minimum raw tiled size (16 KiB) to offload to GPU compute detiling;
/// smaller textures stay on CPU `Layout::detile` to avoid dispatch overhead.
const MIN_TILED_BYTES: usize = 16 << 10;

/// Maximum raw tiled size for a single GPU-detiled texture (32 MiB).
const MAX_SINGLE_TILED_BYTES: usize = 32 << 20;

/// Default device-local `DEFAULT` UAV scratch ring capacity (32 MiB).
const DEFAULT_RING_BYTES: u64 = 32 << 20;

/// Persistent `D3D12_HEAP_TYPE_GPU_UPLOAD` ReBAR source ring capacity (32 MiB)
/// for opt-in `VICTORY_REBAR_DETILE=1` (`498 GB/s` CS read vs `14.26 GB/s` L0 staging).
const REBAR_SRC_RING_BYTES: u64 = 32 << 20;

/// Maximum linear footprint size for a single GPU-detiled texture (24 MiB,
/// covering 4096x4096 BC7 + full mip chain = 21.33 MiB inside the 32 MiB ring).
const MAX_SINGLE_LINEAR_BYTES: u64 = 24 << 20;

/// D3D12 `CopyTextureRegion` placed-footprint placement alignment (512 bytes).
const FOOTPRINT_ALIGN: u64 = 512;

/// Counters since last periodic frame-rate line:
/// `[0]` GPU-detiled uploads, `[1]` GPU-detiled dispatches (subresources),
/// `[2]` raw tiled staging bytes uploaded, `[3]` host linear bytes saved from staging,
/// `[4]` ring-full CPU fallbacks, `[5]` CPU-staged uploads passed through,
/// `[6]` ReBAR `GPU_UPLOAD` source-ring hits, `[7]` ReBAR source-ring fallbacks to L0 `STAGING`.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Whether the `32 MiB` `GPU_UPLOAD` detile source ring is opted in (`VICTORY_REBAR_DETILE=1`, default `0`).
pub(crate) fn rebar_src_on() -> bool {
    crate::rebar_arena::detile_ring_enabled()
}

/// Whether GPU compute detiling is enabled (`VICTORY_GPU_DETILE=0` disables it).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_DETILE").is_none_or(|v| v != "0"))
}

fn ring_capacity_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_GPU_DETILE_RING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| (16..=64).contains(&mb))
            .map_or(DEFAULT_RING_BYTES, |mb| mb << 20)
    })
}

/// Micro tile (256-byte) bit patterns by `(kind, element_log2)`, matching
/// `victory_formats::texture::MICRO` (AMD GFX10 RB+ swizzle tables: thin `S`,
/// thin `D`, thick `S`/`D` 3D).
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// Packs the per-axis coordinate-bit-to-byte-offset bit indices (4 bits per
/// coordinate bit, up to 8 X bits, 8 Y bits, 5 Z bits) for `(kind, element_log2, block_log2)`.
fn pack_pattern_bits(kind: usize, element_log2: u32, block_log2: u32) -> [u32; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, &axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[axis].push(bit);
    }
    let pack = |bits: &[u32]| -> u32 {
        debug_assert!(bits.len() <= 8);
        let mut out = 0u32;
        for (i, &b) in bits.iter().enumerate() {
            debug_assert!(b < 16);
            out |= (b & 0xF) << (i * 4);
        }
        out
    };
    [pack(&axes[0]), pack(&axes[1]), pack(&axes[2])]
}

/// Returns the cached packed bit-scatter tables `[x_bits, y_bits, z_bits]`
/// for `(kind, element_log2, block_log2)`.
fn cached_pattern_bits(kind: usize, element_log2: u32, block_log2: u32) -> [u32; 3] {
    static TABLES: OnceLock<[[[[u32; 3]; 5]; 3]; 3]> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        let mut t = [[[[0u32; 3]; 5]; 3]; 3];
        for (k, by_block) in t.iter_mut().enumerate() {
            for (bi, by_elem) in by_block.iter_mut().enumerate() {
                let b_log2 = 8 + (bi as u32) * 4;
                for (el, slot) in by_elem.iter_mut().enumerate() {
                    *slot = pack_pattern_bits(k, el as u32, b_log2);
                }
            }
        }
        t
    });
    let block_index = ((block_log2 - 8) / 4) as usize;
    tables[kind][block_index][element_log2 as usize]
}

/// Universal `cs_5_1` bit-scatter detile kernel covering all `MICRO[0..2]` x
/// `{1,2,4,8,16}B` x `{256B,4K,64K}` swizzle modes, mip tails, odd/NPOT extents,
/// 2D arrays, 3D thick slabs, and optional zero-fill for unheld mips.
///
/// Strictly ZERO `groupshared` and ZERO `GroupMemoryBarrierWithGroupSync()` so
/// FXC `cs_5_1` compiles deterministically across WARP and RX 6800.
const DETILE_CS_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint mip_width;
    uint mip_height;
    uint mip_depth;
    uint dst_base;
    uint dst_row_pitch;
    uint dst_depth_pitch;
    uint src_mip_offset;
    uint src_slice_size;
    uint first_slice;
    uint blocks_per_row;
    uint tail_xy;
    uint x_bits;
    uint y_bits;
    uint z_bits;
    uint shifts;
    uint x_units;
};

ByteAddressBuffer src_tiled : register(t0);
RWByteAddressBuffer dst_linear : register(u0);

uint scatter8(uint coord, uint bits) {
    uint off = 0u;
    off |= ((coord >> 0u) & 1u) << ((bits >>  0u) & 0xFu);
    off |= ((coord >> 1u) & 1u) << ((bits >>  4u) & 0xFu);
    off |= ((coord >> 2u) & 1u) << ((bits >>  8u) & 0xFu);
    off |= ((coord >> 3u) & 1u) << ((bits >> 12u) & 0xFu);
    off |= ((coord >> 4u) & 1u) << ((bits >> 16u) & 0xFu);
    off |= ((coord >> 5u) & 1u) << ((bits >> 20u) & 0xFu);
    off |= ((coord >> 6u) & 1u) << ((bits >> 24u) & 0xFu);
    off |= ((coord >> 7u) & 1u) << ((bits >> 28u) & 0xFu);
    return off;
}

uint scatter5(uint coord, uint bits) {
    uint off = 0u;
    off |= ((coord >> 0u) & 1u) << ((bits >>  0u) & 0xFu);
    off |= ((coord >> 1u) & 1u) << ((bits >>  4u) & 0xFu);
    off |= ((coord >> 2u) & 1u) << ((bits >>  8u) & 0xFu);
    off |= ((coord >> 3u) & 1u) << ((bits >> 12u) & 0xFu);
    off |= ((coord >> 4u) & 1u) << ((bits >> 16u) & 0xFu);
    return off;
}

uint load_byte(uint byte_off) {
    uint w = src_tiled.Load(byte_off & ~3u);
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

uint load_u16(uint byte_off) {
    uint w = src_tiled.Load(byte_off & ~3u);
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFFFu;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint xu = id.x;
    uint y = id.y;
    uint z = id.z;
    if (xu >= x_units || y >= mip_height || z >= mip_depth) {
        return;
    }

    uint elem_log2 = (shifts >> 17u) & 0x7u;
    uint zero_fill = (shifts >> 20u) & 1u;

    uint dst_row = dst_base + z * dst_depth_pitch + y * dst_row_pitch;

    if (zero_fill != 0u) {
        if (elem_log2 == 4u) {
            dst_linear.Store4(dst_row + (xu << 4u), uint4(0u, 0u, 0u, 0u));
        } else if (elem_log2 == 3u) {
            dst_linear.Store2(dst_row + (xu << 3u), uint2(0u, 0u));
        } else {
            dst_linear.Store(dst_row + (xu << 2u), 0u);
        }
        return;
    }

    uint bw_log2 = shifts & 0xFu;
    uint bh_log2 = (shifts >> 4u) & 0xFu;
    uint bd_log2 = (shifts >> 8u) & 0xFu;
    uint block_log2 = (shifts >> 12u) & 0x1Fu;

    uint bw_mask = (1u << bw_log2) - 1u;
    uint bh_mask = (1u << bh_log2) - 1u;
    uint bd_mask = (1u << bd_log2) - 1u;

    uint tail_x = tail_xy & 0xFFFFu;
    uint tail_y = tail_xy >> 16u;

    uint z_global = first_slice + z;
    uint s = z_global >> bd_log2;
    uint z_in = z_global & bd_mask;

    uint ty = y + tail_y;
    uint row_block = (ty >> bh_log2) * blocks_per_row;
    uint row_base = s * src_slice_size
                  + src_mip_offset
                  + (row_block << block_log2)
                  + (scatter8(ty & bh_mask, y_bits) | scatter5(z_in, z_bits));

    if (elem_log2 == 4u) {
        uint tx = xu + tail_x;
        uint src_off = row_base + ((tx >> bw_log2) << block_log2) + scatter8(tx & bw_mask, x_bits);
        dst_linear.Store4(dst_row + (xu << 4u), src_tiled.Load4(src_off));
    } else if (elem_log2 == 3u) {
        uint tx = xu + tail_x;
        uint src_off = row_base + ((tx >> bw_log2) << block_log2) + scatter8(tx & bw_mask, x_bits);
        dst_linear.Store2(dst_row + (xu << 3u), src_tiled.Load2(src_off));
    } else if (elem_log2 == 2u) {
        uint tx = xu + tail_x;
        uint src_off = row_base + ((tx >> bw_log2) << block_log2) + scatter8(tx & bw_mask, x_bits);
        dst_linear.Store(dst_row + (xu << 2u), src_tiled.Load(src_off));
    } else if (elem_log2 == 1u) {
        uint x0 = xu << 1u;
        uint tx0 = x0 + tail_x;
        uint off0 = row_base + ((tx0 >> bw_log2) << block_log2) + scatter8(tx0 & bw_mask, x_bits);
        uint v = load_u16(off0);
        uint x1 = x0 + 1u;
        if (x1 < mip_width) {
            uint tx1 = x1 + tail_x;
            uint off1 = row_base + ((tx1 >> bw_log2) << block_log2) + scatter8(tx1 & bw_mask, x_bits);
            v |= load_u16(off1) << 16u;
        }
        dst_linear.Store(dst_row + (xu << 2u), v);
    } else {
        uint x0 = xu << 2u;
        uint v = 0u;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint xk = x0 + k;
            if (xk < mip_width) {
                uint txk = xk + tail_x;
                uint offk = row_base + ((txk >> bw_log2) << block_log2) + scatter8(txk & bw_mask, x_bits);
                v |= load_byte(offk) << (k * 8u);
            }
        }
        dst_linear.Store(dst_row + (xu << 2u), v);
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DispatchConsts {
    mip_width: u32,
    mip_height: u32,
    mip_depth: u32,
    dst_base: u32,
    dst_row_pitch: u32,
    dst_depth_pitch: u32,
    src_mip_offset: u32,
    src_slice_size: u32,
    first_slice: u32,
    blocks_per_row: u32,
    tail_xy: u32,
    x_bits: u32,
    y_bits: u32,
    z_bits: u32,
    shifts: u32,
    x_units: u32,
}

impl DispatchConsts {
    fn from_layout(
        layout: &Layout,
        mip: u32,
        slice: u32,
        dst_base: u32,
        dst_row_pitch: u32,
        dst_depth_pitch: u32,
        zero_fill: bool,
    ) -> Option<Self> {
        let m = layout.mips.get(mip as usize)?;
        let block_log2 = layout.desc.swizzle.block_log2()?;
        if !matches!(block_log2, 8 | 12 | 16) || !layout.addressable() {
            return None;
        }
        let elem_log2 = layout.desc.element_bytes.trailing_zeros();
        let kind = if layout.thick {
            2
        } else {
            usize::from(matches!(layout.desc.swizzle.0, 2 | 6 | 10))
        };
        let [x_bits, y_bits, z_bits] = cached_pattern_bits(kind, elem_log2, block_log2);
        let [bw, bh, bd] = layout.block;
        let bw_log2 = bw.trailing_zeros();
        let bh_log2 = bh.trailing_zeros();
        let bd_log2 = bd.trailing_zeros();
        let (tail_x, tail_y) = m.tail.map_or((0u32, 0u32), |t| (t.x, t.y));
        let x_units = match elem_log2 {
            0 => m.width.div_ceil(4),
            1 => m.width.div_ceil(2),
            _ => m.width,
        };
        let shifts = (bw_log2 & 0xF)
            | ((bh_log2 & 0xF) << 4)
            | ((bd_log2 & 0xF) << 8)
            | ((block_log2 & 0x1F) << 12)
            | ((elem_log2 & 0x7) << 17)
            | (u32::from(zero_fill) << 20);
        Some(Self {
            mip_width: m.width,
            mip_height: m.height,
            mip_depth: m.depth,
            dst_base,
            dst_row_pitch,
            dst_depth_pitch,
            src_mip_offset: u32::try_from(m.offset).ok()?,
            src_slice_size: u32::try_from(layout.slice_size).ok()?,
            first_slice: slice,
            blocks_per_row: m.pitch >> bw_log2,
            tail_xy: (tail_x & 0xFFFF) | ((tail_y & 0xFFFF) << 16),
            x_bits,
            y_bits,
            z_bits,
            shifts,
            x_units,
        })
    }

    #[inline]
    fn groups(&self) -> (u32, u32, u32) {
        (self.x_units.div_ceil(8), self.mip_height.div_ceil(8), self.mip_depth)
    }
}

/// One GPU-detile upload job borrowed from a `texture::PreludeUpload`.
pub(crate) struct UploadJob<'a> {
    pub(crate) src_buffer: &'a ID3D12Resource,
    pub(crate) src_base: u64,
    pub(crate) src_data: *const u8,
    pub(crate) src_bytes: usize,
    pub(crate) dst_texture: &'a ID3D12Resource,
    pub(crate) footprints: &'a [D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    pub(crate) rows: &'a [u32],
    pub(crate) linear_bytes: u64,
    pub(crate) layout: &'a Layout,
    pub(crate) mips: u32,
    pub(crate) first: u32,
    pub(crate) level0: u32,
    pub(crate) held: u32,
}

struct DetilerPipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl DetilerPipeline {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let bytes = crate::host::compile(DETILE_CS_HLSL, s!("main"), s!("cs_5_1"))?;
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
}

/// Monotonic fence-tracked circular allocator inside the device-local scratch UAV buffer.
struct RingTracker {
    size: u64,
    head: u64,
    tail: u64,
    committed_head: u64,
    in_flight: VecDeque<(u64, u64)>,
}

impl RingTracker {
    fn new(size: u64) -> Self {
        Self {
            size,
            head: 0,
            tail: 0,
            committed_head: 0,
            in_flight: VecDeque::new(),
        }
    }

    fn reclaim(&mut self, completed_fence: u64) {
        while let Some(&(fence, end_head)) = self.in_flight.front() {
            if fence <= completed_fence {
                self.in_flight.pop_front();
                self.tail = self.tail.max(end_head);
            } else {
                break;
            }
        }
    }

    fn commit(&mut self, fence: u64) {
        if self.head > self.committed_head {
            self.committed_head = self.head;
            self.in_flight.push_back((fence, self.head));
        }
    }

    fn reclaim_all_sync(&mut self, fence: u64) {
        self.commit(fence);
        self.reclaim(fence);
    }

    /// Allocates a contiguous `bytes`-byte slice aligned to [`FOOTPRINT_ALIGN`] (512 B).
    /// Returns the offset inside `[0..size)` or `None` when the ring has insufficient room.
    fn try_alloc(&mut self, bytes: u64) -> Option<u64> {
        let aligned = bytes.next_multiple_of(FOOTPRINT_ALIGN).max(FOOTPRINT_ALIGN);
        if aligned > self.size {
            return None;
        }
        let used = self.head.saturating_sub(self.tail);
        let offset = self.head % self.size;
        if offset + aligned <= self.size {
            if used + aligned <= self.size {
                self.head += aligned;
                return Some(offset);
            }
            return None;
        }
        // Wrap around to offset 0; charge the unused tail pad until retired.
        let pad = self.size - offset;
        if used + pad + aligned <= self.size {
            self.head += pad + aligned;
            return Some(0);
        }
        None
    }
}

struct ScratchRing {
    buffer: ID3D12Resource,
    gpu_va: u64,
    tracker: RingTracker,
}

impl ScratchRing {
    fn new(device: &ID3D12Device, size: u64) -> windows::core::Result<Self> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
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
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: valid default-heap UAV buffer creation.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )?;
        }
        let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: live D3D12 buffer.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        crate::host::name(&buffer, || format!("gpudetile scratch UAV ring ({} MiB)", size >> 20));
        Ok(Self {
            buffer,
            gpu_va,
            tracker: RingTracker::new(size),
        })
    }
}

/// WC-safe copy from L0 `UPLOAD` staging (`src`) into L1 `GPU_UPLOAD` ReBAR (`dst`).
///
/// Uses AVX2 `vmovntdqa` (`_mm256_stream_load_si256`) so reads from L0 WC staging
/// sustain `13.29 GB/s` instead of `86-324 MB/s` scalar/regular loads, while stores
/// into L1 ReBAR sustain `11.29 GB/s` through CPU write-combining buffers.
///
/// # Safety
/// `src` and `dst` must be valid, non-overlapping regions of at least `len` bytes.
unsafe fn copy_wc_to_rebar(dst: *mut u8, src: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        static HAS_AVX2: OnceLock<bool> = OnceLock::new();
        if *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2")) {
            // SAFETY: runtime check confirmed AVX2 support; caller upholds valid `src`/`dst`/`len`.
            unsafe { copy_wc_to_rebar_avx2(dst, src, len) };
            return;
        }
    }
    // SAFETY: caller upholds non-overlapping valid pointers for `len` bytes.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_wc_to_rebar_avx2(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256, _mm256_stream_load_si256};

    // Align `src` up to 32 bytes (`vmovntdqa` requires 32-byte alignment).
    let misalign = (src as usize) & 31;
    if misalign != 0 {
        let head = (32 - misalign).min(len);
        // SAFETY: `head <= len`, non-overlapping.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        // SAFETY: advancing by `head <= len`.
        unsafe {
            src = src.add(head);
            dst = dst.add(head);
        }
        len -= head;
    }

    while len >= 64 {
        // SAFETY: `src` is 32-byte aligned and `len >= 64`.
        unsafe {
            let v0 = _mm256_stream_load_si256(src.cast::<__m256i>());
            let v1 = _mm256_stream_load_si256(src.add(32).cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), v1);
            src = src.add(64);
            dst = dst.add(64);
        }
        len -= 64;
    }

    if len >= 32 {
        // SAFETY: `src` is 32-byte aligned and `len >= 32`.
        unsafe {
            let v0 = _mm256_stream_load_si256(src.cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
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

/// Persistent `32 MiB` `D3D12_HEAP_TYPE_GPU_UPLOAD` ReBAR source ring feeding
/// `gpudetile`'s compute shader at `498 GB/s` GDDR6 VRAM speed (`VICTORY_REBAR_DETILE=1`).
struct RebarSrcRing {
    buffer: ID3D12Resource,
    cpu_ptr: *mut u8,
    gpu_va: u64,
    tracker: RingTracker,
}

// SAFETY: D3D12 buffers are free-threaded; ring state and persistent mapping writes
// are serialized by `GpuDetiler::rebar_ring`'s `Mutex`.
unsafe impl Send for RebarSrcRing {}

impl Drop for RebarSrcRing {
    fn drop(&mut self) {
        // SAFETY: paired with persistent `Map` in `RebarSrcRing::new`.
        unsafe { self.buffer.Unmap(0, None) };
    }
}

impl RebarSrcRing {
    fn new(device: &ID3D12Device, local_mem: Option<(u64, u64)>, size: u64) -> Option<Self> {
        if crate::rebar_arena::check_single_rebar_alloc_size(size).is_err()
            || !crate::rebar_arena::gpu_upload_heap_supported(device)
        {
            return None;
        }
        if let Some((budget, used)) = local_mem
            && !crate::rebar_arena::local_vram_fits(budget, used, size)
        {
            tracing::info!(
                ring_mb = size >> 20,
                local_used_mb = used >> 20,
                local_budget_mb = budget >> 20,
                "gpudetile ReBAR source ring skipped (DXGI LOCAL > 86%)"
            );
            return None;
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: valid `GPU_UPLOAD` buffer creation (`<= 2048 MiB`).
        if let Err(e) = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        } {
            tracing::warn!(error = %e, size_mb = size >> 20, "gpudetile ReBAR GPU_UPLOAD source ring creation failed");
            return None;
        }
        let buffer = buffer?;
        let mut cpu_ptr = std::ptr::null_mut();
        // SAFETY: persistently mapped until `Drop`.
        if let Err(e) = unsafe { buffer.Map(0, None, Some(&mut cpu_ptr)) } {
            tracing::warn!(error = %e, size_mb = size >> 20, "gpudetile ReBAR GPU_UPLOAD source ring Map failed");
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
        crate::host::name(&buffer, || format!("gpudetile ReBAR GPU_UPLOAD source ring ({} MiB)", size >> 20));
        Some(Self {
            buffer,
            cpu_ptr: cpu_ptr.cast::<u8>(),
            gpu_va,
            tracker: RingTracker::new(size),
        })
    }
}

struct GpuDetiler {
    pipeline: DetilerPipeline,
    ring: Mutex<ScratchRing>,
    rebar_ring: Option<Mutex<RebarSrcRing>>,
}

// SAFETY: D3D12 pipelines, root signatures, and buffers are free-threaded;
// ring allocation state is serialized by `ring` and `rebar_ring`'s `Mutex`es.
unsafe impl Send for GpuDetiler {}
// SAFETY: as above.
unsafe impl Sync for GpuDetiler {}

static DETILER: OnceLock<Option<GpuDetiler>> = OnceLock::new();

fn detiler(host: &Host) -> Option<&'static GpuDetiler> {
    DETILER
        .get_or_init(|| {
            let size = ring_capacity_bytes();
            let pipeline = match DetilerPipeline::new(&host.device) {
                Ok(p) => p,
                Err(e) => {
                    tracing::warn!(error = %e, "gpudetile cs_5_1 shader failed to compile; falling back to CPU detile");
                    return None;
                }
            };
            let ring = match ScratchRing::new(&host.device, size) {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!(error = %e, size_mb = size >> 20, "gpudetile scratch UAV ring allocation failed; falling back to CPU detile");
                    return None;
                }
            };
            let rebar_ring = if rebar_src_on() {
                let local_mem = host.video_memory().map(|[budget, used, ..]| (budget, used));
                RebarSrcRing::new(&host.device, local_mem, REBAR_SRC_RING_BYTES).map(Mutex::new)
            } else {
                None
            };
            tracing::info!(
                ring_mb = size >> 20,
                rebar_src_ring_mb = if rebar_ring.is_some() { REBAR_SRC_RING_BYTES >> 20 } else { 0 },
                min_kib = MIN_TILED_BYTES >> 10,
                enhanced_barriers = enhanced_barriers(),
                "GPU compute detiler initialized (VICTORY_GPU_DETILE=1)"
            );
            Some(GpuDetiler {
                pipeline,
                ring: Mutex::new(ring),
                rebar_ring,
            })
        })
        .as_ref()
}

/// Pure layout/size eligibility check (separated from D3D12 device init for unit tests).
fn layout_eligible(layout: &Layout, read_bytes: usize, linear_bytes: u64, first: u32, mips: u32) -> bool {
    let cap = ring_capacity_bytes().min(MAX_SINGLE_LINEAR_BYTES);
    read_bytes >= MIN_TILED_BYTES
        && read_bytes <= MAX_SINGLE_TILED_BYTES
        && linear_bytes > 0
        && linear_bytes <= cap
        && first < mips
        && (mips as usize) <= layout.mips.len()
        && layout.desc.samples == 1
        && layout.desc.swizzle != Swizzle::LINEAR
        && !layout.desc.swizzle.xor()
        && layout.addressable()
        && layout
            .desc
            .swizzle
            .block_log2()
            .is_some_and(|b| matches!(b, 8 | 12 | 16))
        && layout.slice_size <= u32::MAX as u64
        && layout.bytes_from(first) <= read_bytes as u64
}

/// Returns whether a texture upload with the given layout and byte sizes should
/// bypass CPU `Layout::detile` and stage raw tiled bytes for GPU compute detiling.
pub(crate) fn eligible(
    host: &Host,
    layout: &Layout,
    read_bytes: usize,
    linear_bytes: u64,
    first: u32,
    mips: u32,
) -> bool {
    if !on() {
        return false;
    }
    if !layout_eligible(layout, read_bytes, linear_bytes, first, mips) {
        return false;
    }
    detiler(host).is_some()
}

/// Associates all scratch-ring (and optional ReBAR source-ring) allocations
/// recorded during the current submission with `fence` (signalled right after `ExecuteCommandLists`).
pub(crate) fn commit_flight(fence: u64) {
    if let Some(Some(d)) = DETILER.get() {
        d.ring.lock().unwrap_or_else(|e| e.into_inner()).tracker.commit(fence);
        if let Some(rebar) = &d.rebar_ring {
            rebar.lock().unwrap_or_else(|e| e.into_inner()).tracker.commit(fence);
        }
    }
}

/// Reclaims scratch-ring (and optional ReBAR source-ring) allocations whose GPU fence has completed (non-blocking).
pub(crate) fn reclaim(completed_fence: u64) {
    if let Some(Some(d)) = DETILER.get() {
        d.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tracker
            .reclaim(completed_fence);
        if let Some(rebar) = &d.rebar_ring {
            rebar
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tracker
                .reclaim(completed_fence);
        }
    }
}

/// Reclaims all scratch-ring (and optional ReBAR source-ring) allocations after a synchronous GPU submission wait.
pub(crate) fn reclaim_sync(fence: u64) {
    if let Some(Some(d)) = DETILER.get() {
        d.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tracker
            .reclaim_all_sync(fence);
        if let Some(rebar) = &d.rebar_ring {
            rebar
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tracker
                .reclaim_all_sync(fence);
        }
    }
}

/// Emits a single RX 6800-compliant Enhanced Buffer Barrier on `buffer` (never
/// ORs `D3D12_BARRIER_SYNC_ALL`, never uses `D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE`).
///
/// # Safety
/// `l7` must be an open command list and `buffer` must stay alive until GPU completion.
unsafe fn emit_buffer_barrier(
    l7: &ID3D12GraphicsCommandList7,
    buffer: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) {
    let barrier = [D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        // SAFETY: borrowed pointer never released by the barrier struct.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Offset: 0,
        Size: u64::MAX,
    }];
    let group = [D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: barrier.as_ptr(),
        },
    }];
    // SAFETY: caller upholds open list and live buffer.
    unsafe { l7.Barrier(&group) };
}

/// Records all texture uploads for a prelude command list:
/// - runs any `texstore` prefills first,
/// - passes CPU-staged uploads directly through `PreludeUpload::record_copy`,
/// - batches all GPU-detile uploads into ONE `cs_5_1` compute pass -> ONE
///   RX 6800-compliant Enhanced Buffer Barrier (`UAV -> COPY_SOURCE`) ->
///   `CopyTextureRegion`s,
/// - cleanly falls back to CPU `Layout::detile` if the scratch ring is full.
pub(crate) fn record_uploads(
    host: &Host,
    completed_fence: u64,
    host_list: &HostList,
    cmd_list: &ID3D12GraphicsCommandList,
    uploads: &[(PreludeUpload, bool)],
) {
    // Run prefills and classify uploads.
    let mut pending_gpu: Vec<UploadJob<'_>> = Vec::new();
    for (upload, _) in uploads {
        upload.record_prefill(host_list, cmd_list);
        if let Some(job) = upload.gpu_detile_job() {
            pending_gpu.push(job);
        } else {
            STATS[5].fetch_add(1, Ordering::Relaxed);
            upload.record_copy(cmd_list);
        }
    }
    if pending_gpu.is_empty() {
        return;
    }

    let Some(detiler) = detiler(host) else {
        for job in &pending_gpu {
            cpu_fallback_upload(host, host_list, cmd_list, job);
        }
        return;
    };

    // Allocate contiguous 512B-aligned slices from the 32 MiB scratch UAV ring.
    let mut batched: Vec<(UploadJob<'_>, u64)> = Vec::with_capacity(pending_gpu.len());
    let mut fallbacks: Vec<UploadJob<'_>> = Vec::new();
    let (ring_buffer, ring_gpu_va) = {
        let mut ring = detiler.ring.lock().unwrap_or_else(|e| e.into_inner());
        ring.tracker.reclaim(completed_fence);
        for job in pending_gpu {
            if let Some(offset) = ring.tracker.try_alloc(job.linear_bytes) {
                batched.push((job, offset));
            } else {
                fallbacks.push(job);
            }
        }
        (ring.buffer.clone(), ring.gpu_va)
    };

    // Execute the single batched compute detile pass -> Enhanced Buffer Barrier -> CopyTextureRegion.
    if !batched.is_empty() {
        // Opt-in `VICTORY_REBAR_DETILE=1`: stage raw tiled bytes into the 32 MiB
        // `GPU_UPLOAD` ReBAR source ring (498 GB/s CS read) via AVX2 `vmovntdqa`,
        // falling back seamlessly to L0 `STAGING` if oversized or ring-busy.
        let rebar_src_vas: Option<Vec<u64>> = detiler.rebar_ring.as_ref().map(|rebar_mutex| {
            let mut rebar = rebar_mutex.lock().unwrap_or_else(|e| e.into_inner());
            rebar.tracker.reclaim(completed_fence);
            let mut vas = Vec::with_capacity(batched.len());
            let mut hits = 0u64;
            let mut rb_fallbacks = 0u64;
            for (job, _) in &batched {
                let copy_len = job.src_bytes;
                let alloc_len = (copy_len as u64).next_multiple_of(4);
                if !job.src_data.is_null()
                    && copy_len > 0
                    && let Some(rebar_off) = rebar.tracker.try_alloc(alloc_len)
                {
                    // SAFETY: `rebar_off + copy_len <= REBAR_SRC_RING_BYTES` inside persistent mapping;
                    // `job.src_data` points to `copy_len` bytes kept alive by `Staging`.
                    unsafe {
                        copy_wc_to_rebar(rebar.cpu_ptr.add(rebar_off as usize), job.src_data, copy_len);
                    }
                    hits += 1;
                    vas.push(rebar.gpu_va + rebar_off);
                } else {
                    rb_fallbacks += 1;
                    // SAFETY: live L0 `STAGING` buffer.
                    vas.push(unsafe { job.src_buffer.GetGPUVirtualAddress() } + job.src_base);
                }
            }
            if hits > 0 {
                crate::rebar_arena::sfence();
            }
            if hits > 0 {
                STATS[6].fetch_add(hits, Ordering::Relaxed);
            }
            if rb_fallbacks > 0 {
                STATS[7].fetch_add(rb_fallbacks, Ordering::Relaxed);
            }
            vas
        });

        let list7 = enhanced_barriers()
            .then(|| cmd_list.cast::<ID3D12GraphicsCommandList7>().ok())
            .flatten();

        // SAFETY: `cmd_list` is an open DIRECT prelude list; `ring_buffer` is a
        // process-lifetime `DEFAULT` UAV buffer; every `job.src_buffer` and
        // `job.dst_texture` is kept alive by `host_list` until the flight lands.
        unsafe {
            // 1. Pre-dispatch barrier: ensure any prior `CopyTextureRegion` reads
            //    from the scratch ring complete before compute overwrites it.
            if let Some(l7) = list7.as_ref() {
                emit_buffer_barrier(
                    l7,
                    &ring_buffer,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                );
            } else {
                cmd_list.ResourceBarrier(&[transition(
                    &ring_buffer,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }

            // 2. Bind root signature, PSO, and destination UAV ring ONCE for the batch.
            cmd_list.SetComputeRootSignature(&detiler.pipeline.root);
            cmd_list.SetPipelineState(&detiler.pipeline.pso);
            cmd_list.SetComputeRootUnorderedAccessView(2, ring_gpu_va);

            let mut total_dispatches = 0u64;
            let mut total_tiled = 0u64;
            let mut total_saved = 0u64;
            let mut valid_batch: Vec<(usize, u64)> = Vec::with_capacity(batched.len());

            for (job_idx, (job, ring_offset)) in batched.iter().enumerate() {
                let mips_count = job.mips.saturating_sub(job.first);
                if mips_count == 0 || job.footprints.len() != job.rows.len() {
                    fallbacks.push(UploadJob {
                        src_buffer: job.src_buffer,
                        src_base: job.src_base,
                        src_data: job.src_data,
                        src_bytes: job.src_bytes,
                        dst_texture: job.dst_texture,
                        footprints: job.footprints,
                        rows: job.rows,
                        linear_bytes: job.linear_bytes,
                        layout: job.layout,
                        mips: job.mips,
                        first: job.first,
                        level0: job.level0,
                        held: job.held,
                    });
                    continue;
                }
                let src_gpu_va = rebar_src_vas
                    .as_ref()
                    .map_or_else(|| job.src_buffer.GetGPUVirtualAddress() + job.src_base, |vas| vas[job_idx]);
                cmd_list.SetComputeRootShaderResourceView(1, src_gpu_va);

                let mut job_ok = true;
                let mut dispatches = 0u64;
                for (i, (footprint, &rows)) in job.footprints.iter().zip(job.rows).enumerate() {
                    let mip = job.first + (i as u32 % mips_count);
                    let slice = i as u32 / mips_count;
                    let zero_fill = job.held != u32::MAX && mip < 32 && (job.held & (1u32 << mip)) == 0;
                    let dst_base = match u32::try_from(*ring_offset + footprint.Offset) {
                        Ok(v) => v,
                        Err(_) => {
                            job_ok = false;
                            break;
                        }
                    };
                    let row_pitch = footprint.Footprint.RowPitch;
                    let depth_pitch = row_pitch.saturating_mul(rows);
                    let Some(consts) = DispatchConsts::from_layout(
                        job.layout,
                        mip,
                        slice,
                        dst_base,
                        row_pitch,
                        depth_pitch,
                        zero_fill,
                    ) else {
                        job_ok = false;
                        break;
                    };
                    let (gx, gy, gz) = consts.groups();
                    if gx > 0 && gy > 0 && gz > 0 {
                        cmd_list.SetComputeRoot32BitConstants(
                            0,
                            16,
                            std::ptr::from_ref(&consts).cast(),
                            0,
                        );
                        cmd_list.Dispatch(gx, gy, gz);
                        dispatches += 1;
                    }
                }
                if job_ok {
                    valid_batch.push((job_idx, *ring_offset));
                    total_dispatches += dispatches;
                    total_tiled += job.src_bytes as u64;
                    total_saved += job.linear_bytes.saturating_sub(job.src_bytes as u64);
                } else {
                    fallbacks.push(UploadJob {
                        src_buffer: job.src_buffer,
                        src_base: job.src_base,
                        src_data: job.src_data,
                        src_bytes: job.src_bytes,
                        dst_texture: job.dst_texture,
                        footprints: job.footprints,
                        rows: job.rows,
                        linear_bytes: job.linear_bytes,
                        layout: job.layout,
                        mips: job.mips,
                        first: job.first,
                        level0: job.level0,
                        held: job.held,
                    });
                }
            }

            // 3. Post-dispatch barrier: flush compute UAV writes to COPY_SOURCE.
            if let Some(l7) = list7.as_ref() {
                emit_buffer_barrier(
                    l7,
                    &ring_buffer,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                );
            } else {
                cmd_list.ResourceBarrier(&[transition(
                    &ring_buffer,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }

            let gpu_done = valid_batch.len() as u64;

            // 4. Copy every detiled subresource from the scratch ring into its `HostTexture`.
            for (job_idx, ring_offset) in valid_batch {
                let (job, _) = &batched[job_idx];
                for (i, footprint) in job.footprints.iter().enumerate() {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(job.dst_texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: job.first - job.level0 + i as u32,
                        },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&ring_buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: ring_offset + footprint.Offset,
                                ..*footprint
                            },
                        },
                    };
                    cmd_list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
            }

            // 5. Legacy path only: return `ring_buffer` to `COMMON` before any next prelude CL.
            if list7.is_none() {
                cmd_list.ResourceBarrier(&[transition(
                    &ring_buffer,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }

            STATS[0].fetch_add(gpu_done, Ordering::Relaxed);
            STATS[1].fetch_add(total_dispatches, Ordering::Relaxed);
            STATS[2].fetch_add(total_tiled, Ordering::Relaxed);
            STATS[3].fetch_add(total_saved, Ordering::Relaxed);
        }
    }

    // Ring-full (or rare fallback) jobs detile cleanly on CPU into a pooled upload buffer.
    for job in &fallbacks {
        cpu_fallback_upload(host, host_list, cmd_list, job);
    }
}

/// Clean CPU `Layout::detile` fallback when the 32 MiB scratch UAV ring is full.
fn cpu_fallback_upload(
    host: &Host,
    host_list: &HostList,
    cmd_list: &ID3D12GraphicsCommandList,
    job: &UploadJob<'_>,
) {
    STATS[4].fetch_add(1, Ordering::Relaxed);
    if job.src_data.is_null() || job.src_bytes == 0 || job.linear_bytes == 0 {
        return;
    }
    let mips_count = job.mips.saturating_sub(job.first);
    if mips_count == 0 || job.footprints.len() != job.rows.len() {
        return;
    }
    // Copy raw tiled snapshot out of upload memory once into cached CPU RAM
    // before running `Layout::detile` so we avoid random reads from WC pages.
    let mut tiled = vec![0u8; job.src_bytes];
    // SAFETY: `job.src_data` points to `job.src_bytes` mapped bytes kept alive by `Staging`.
    unsafe { std::ptr::copy_nonoverlapping(job.src_data, tiled.as_mut_ptr(), job.src_bytes) };

    let Some((upload_buf, upload_ptr)) = host_list.upload(host, job.linear_bytes) else {
        return;
    };
    // SAFETY: `upload_ptr` holds `job.linear_bytes` writable bytes owned exclusively by this list.
    let linear_all = unsafe { std::slice::from_raw_parts_mut(upload_ptr, job.linear_bytes as usize) };
    for (i, (footprint, &rows)) in job.footprints.iter().zip(job.rows).enumerate() {
        let mip = job.first + (i as u32 % mips_count);
        let slice = i as u32 / mips_count;
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let depth_pitch = pitch * rows as usize;
        let start = footprint.Offset as usize;
        let end = start
            .saturating_add(depth_pitch.saturating_mul(f.Depth as usize))
            .min(linear_all.len());
        let Some(linear) = linear_all.get_mut(start..end) else {
            return;
        };
        if job.held != u32::MAX && mip < 32 && (job.held & (1u32 << mip)) == 0 {
            linear.fill(0);
            continue;
        }
        if let Err(e) = job.layout.detile(&tiled, mip, slice, linear, pitch, depth_pitch) {
            tracing::warn!(?e, mip, slice, "gpudetile CPU fallback failed to detile subresource");
            return;
        }
    }
    for (i, footprint) in job.footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer never released by the location.
            pResource: unsafe { std::mem::transmute_copy(job.dst_texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: job.first - job.level0 + i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer; `upload_buf` is held by `host_list` until reset.
            pResource: unsafe { std::mem::transmute_copy(&upload_buf) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // SAFETY: open prelude list, destination texture is in `COPY_DEST`.
        unsafe { cmd_list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

/// Logs periodic GPU compute detiler telemetry on the frame-rate summary cadence.
pub(crate) fn line(frames: f64) {
    let gpu = STATS[0].swap(0, Ordering::Relaxed);
    let dispatches = STATS[1].swap(0, Ordering::Relaxed);
    let tiled_bytes = STATS[2].swap(0, Ordering::Relaxed);
    let saved_bytes = STATS[3].swap(0, Ordering::Relaxed);
    let fallbacks = STATS[4].swap(0, Ordering::Relaxed);
    let cpu_pass = STATS[5].swap(0, Ordering::Relaxed);
    let rebar_hits = STATS[6].swap(0, Ordering::Relaxed);
    let rebar_fallbacks = STATS[7].swap(0, Ordering::Relaxed);
    if gpu == 0 && fallbacks == 0 {
        return;
    }
    tracing::info!(
        rebar_detile_hits = rebar_hits,
        rebar_detile_fallbacks = rebar_fallbacks,
        "gpu compute detile per frame (VICTORY_GPU_DETILE={}, VICTORY_REBAR_DETILE={}): {:.1} gpu uploads ({:.1} dispatches, {:.2} MiB tiled, {:.2} MiB staging saved), {:.1} ring fallbacks, {:.1} cpu-staged, rebar_hits={rebar_hits} rebar_fallbacks={rebar_fallbacks}",
        if on() { "1" } else { "0" },
        if rebar_src_on() { "1" } else { "0" },
        gpu as f64 / frames,
        dispatches as f64 / frames,
        tiled_bytes as f64 / (1024.0 * 1024.0) / frames,
        saved_bytes as f64 / (1024.0 * 1024.0) / frames,
        fallbacks as f64 / frames,
        cpu_pass as f64 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16_UINT,
    };
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

    struct TestGpu {
        name: String,
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        pipeline: DetilerPipeline,
        enhanced: bool,
        _turn: Option<std::sync::MutexGuard<'static, ()>>,
    }

    impl TestGpu {
        fn open(software: bool) -> Option<Self> {
            let turn = software.then(crate::indirect::tests::warp_turn);
            // SAFETY: standard DXGI + D3D12 test harness setup.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = if software {
                    factory.EnumWarpAdapter().ok()?
                } else {
                    factory.EnumAdapters(0).ok()?
                };
                let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
                let is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
                if software != is_sw {
                    return None;
                }
                let name_end = desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..name_end]);

                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let mut opts12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
                let enhanced = device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut opts12).cast(),
                        size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                    )
                    .is_ok()
                    && opts12.EnhancedBarriersSupported.as_bool();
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
                let pipeline = DetilerPipeline::new(&device)
                    .expect("gpudetile cs_5_1 shader must compile cleanly");
                Some(Self {
                    name,
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    pipeline,
                    enhanced,
                    _turn: turn,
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
            // SAFETY: valid test buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
                    .expect("test buffer creation failed");
            }
            res.expect("test buffer missing")
        }

        fn run_and_wait(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
            // SAFETY: allocator/list are idle between synchronous test runs.
            unsafe {
                self.allocator.Reset().expect("allocator reset");
                self.list.Reset(&self.allocator, None).expect("list reset");
                record(&self.list);
                self.list.Close().expect("list close");
                let cmd: ID3D12CommandList = self.list.cast().expect("cast list");
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.submitted += 1;
                self.queue.Signal(&self.fence, self.submitted).expect("signal");
                self.fence
                    .SetEventOnCompletion(self.submitted, self.event)
                    .expect("event");
                WaitForSingleObject(self.event, INFINITE);
                self.device
                    .GetDeviceRemovedReason()
                    .expect("device must not be removed after gpudetile execution");
            }
        }

        /// Runs `gpudetile` on mips `[first_mip..layout.desc.mips)` of `layout`
        /// (using only `layout.bytes_from(first_mip)` raw tiled bytes, optional
        /// non-zero `src_base`, and `held` mask) and asserts 0 differing bytes
        /// vs CPU `Layout::detile`.
        fn verify_layout_from(
            &mut self,
            layout: &Layout,
            first_mip: u32,
            src_base: u64,
            held: u32,
            label: &str,
        ) {
            let tiled_len = layout.bytes_from(first_mip) as usize;
            let mut tiled = vec![0u8; tiled_len];
            // Deterministic non-repeating pattern so every wrong bit scatter is caught.
            let mut state = 0x9E37_79B9_7F4A_7C15u64
                ^ (u64::from(layout.desc.swizzle.0) << 40)
                ^ (u64::from(layout.desc.element_bytes) << 32)
                ^ (u64::from(layout.desc.width) << 16)
                ^ u64::from(layout.desc.height)
                ^ (u64::from(layout.desc.depth) << 48);
            for chunk in tiled.chunks_mut(8) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let bytes = state.to_le_bytes();
                chunk.copy_from_slice(&bytes[..chunk.len()]);
            }

            let elem_bytes = layout.desc.element_bytes as usize;
            let num_slices = if layout.desc.dimension == Dimension::Tex3d {
                1u32
            } else {
                layout.slices
            };

            struct SubPlan {
                mip: u32,
                slice: u32,
                dst_off: u64,
                row_pitch: usize,
                depth_pitch: usize,
                len: usize,
                zero_fill: bool,
                consts: DispatchConsts,
            }

            let mut plans = Vec::new();
            let mut cursor = 0u64;
            for slice in 0..num_slices {
                for mip in first_mip..layout.desc.mips {
                    let m = &layout.mips[mip as usize];
                    let row_bytes = m.width as usize * elem_bytes;
                    let row_pitch = row_bytes.next_multiple_of(256);
                    let depth_pitch = row_pitch * m.height as usize;
                    let len = depth_pitch * m.depth as usize;
                    let dst_off = cursor;
                    cursor = (cursor + len as u64).next_multiple_of(FOOTPRINT_ALIGN);
                    let zero_fill = held != u32::MAX && mip < 32 && (held & (1u32 << mip)) == 0;
                    let consts = DispatchConsts::from_layout(
                        layout,
                        mip,
                        slice,
                        dst_off as u32,
                        row_pitch as u32,
                        depth_pitch as u32,
                        zero_fill,
                    )
                    .expect("DispatchConsts must build for every addressable tiled layout");
                    plans.push(SubPlan {
                        mip,
                        slice,
                        dst_off,
                        row_pitch,
                        depth_pitch,
                        len,
                        zero_fill,
                        consts,
                    });
                }
            }
            let total_linear = cursor.max(FOOTPRINT_ALIGN);

            let upload = self.make_buffer(
                D3D12_HEAP_TYPE_UPLOAD,
                src_base + (tiled_len as u64).next_multiple_of(4),
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            // SAFETY: newly allocated upload buffer.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut ptr)).expect("map upload");
                std::ptr::write_bytes(ptr.cast::<u8>(), 0xCC, src_base as usize);
                std::ptr::copy_nonoverlapping(
                    tiled.as_ptr(),
                    ptr.cast::<u8>().add(src_base as usize),
                    tiled_len,
                );
                upload.Unmap(0, None);
            }

            let scratch = self.make_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                total_linear,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let readback = self.make_buffer(
                D3D12_HEAP_TYPE_READBACK,
                total_linear,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );

            // SAFETY: live GPU resources.
            let src_va = unsafe { upload.GetGPUVirtualAddress() } + src_base;
            let dst_va = unsafe { scratch.GetGPUVirtualAddress() };
            let enhanced = self.enhanced;
            let root = self.pipeline.root.clone();
            let pso = self.pipeline.pso.clone();

            self.run_and_wait(|list| unsafe {
                let list7 = enhanced
                    .then(|| list.cast::<ID3D12GraphicsCommandList7>().ok())
                    .flatten();
                if let Some(l7) = list7.as_ref() {
                    emit_buffer_barrier(
                        l7,
                        &scratch,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    );
                } else {
                    list.ResourceBarrier(&[transition(
                        &scratch,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }

                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                list.SetComputeRootShaderResourceView(1, src_va);
                list.SetComputeRootUnorderedAccessView(2, dst_va);

                for p in &plans {
                    let (gx, gy, gz) = p.consts.groups();
                    list.SetComputeRoot32BitConstants(
                        0,
                        16,
                        std::ptr::from_ref(&p.consts).cast(),
                        0,
                    );
                    list.Dispatch(gx, gy, gz);
                }

                if let Some(l7) = list7.as_ref() {
                    emit_buffer_barrier(
                        l7,
                        &scratch,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    );
                } else {
                    list.ResourceBarrier(&[transition(
                        &scratch,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                }
                list.CopyBufferRegion(&readback, 0, &scratch, 0, total_linear);
            });

            // Map GPU output and diff every single byte against `Layout::detile`.
            let gpu_bytes = unsafe {
                let mut ptr = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut ptr)).expect("map readback");
                let out =
                    std::slice::from_raw_parts(ptr.cast::<u8>().cast_const(), total_linear as usize)
                        .to_vec();
                readback.Unmap(0, None);
                out
            };

            for p in &plans {
                let m = &layout.mips[p.mip as usize];
                let row_bytes = m.width as usize * elem_bytes;
                let mut cpu = vec![0u8; p.len];
                if !p.zero_fill {
                    layout
                        .detile(&tiled, p.mip, p.slice, &mut cpu, p.row_pitch, p.depth_pitch)
                        .expect("CPU Layout::detile must succeed");
                }
                let gpu = &gpu_bytes[p.dst_off as usize..p.dst_off as usize + p.len];
                for z in 0..m.depth as usize {
                    for y in 0..m.height as usize {
                        let off = z * p.depth_pitch + y * p.row_pitch;
                        let gpu_row = &gpu[off..off + row_bytes];
                        let cpu_row = &cpu[off..off + row_bytes];
                        if gpu_row != cpu_row {
                            let bx = gpu_row
                                .iter()
                                .zip(cpu_row)
                                .position(|(a, b)| a != b)
                                .unwrap_or(0);
                            panic!(
                                "[{}] BYTE MISMATCH ({label}): swizzle={:?} elem={}B dim={:?} {}x{}x{} mip={} slice={} (tail={:?}) at z={z} y={y} byte_x={bx}: gpu={:#04x} cpu={:#04x}",
                                self.name,
                                layout.desc.swizzle,
                                elem_bytes,
                                layout.desc.dimension,
                                layout.desc.width,
                                layout.desc.height,
                                layout.desc.depth,
                                p.mip,
                                p.slice,
                                m.tail,
                                gpu_row[bx],
                                cpu_row[bx],
                            );
                        }
                    }
                }
            }
        }

        fn verify_layout(&mut self, layout: &Layout, src_base: u64, held: u32, label: &str) {
            self.verify_layout_from(layout, 0, src_base, held, label);
        }

        /// End-to-end `CopyTextureRegion` verification: tiled upload -> `cs_5_1`
        /// detile -> Enhanced Buffer Barrier -> `CopyTextureRegion` into a real
        /// `TEXTURE2D` -> `CopyTextureRegion` readback -> byte-exact diff vs CPU.
        fn verify_copy_texture_region_end_to_end(&mut self) {
            let cases: &[(DXGI_FORMAT, u32, u32, u32, u32, u32, Swizzle)] = &[
                (DXGI_FORMAT_BC7_UNORM, 16, 4, 136, 80, 7, Swizzle::SW_64KB_S),
                (DXGI_FORMAT_R8G8B8A8_UNORM, 4, 1, 137, 89, 8, Swizzle::SW_64KB_D),
                (DXGI_FORMAT_R16_UINT, 2, 1, 75, 51, 7, Swizzle::SW_4KB_S),
                (DXGI_FORMAT_R8_UNORM, 1, 1, 67, 43, 7, Swizzle::SW_256B_D),
            ];
            for &(format, elem_bytes, block, width, height, mips, swizzle) in cases {
                let layout = Layout::new(&Desc {
                    dimension: Dimension::Tex2d,
                    width,
                    height,
                    depth: 1,
                    mips,
                    element_bytes: elem_bytes,
                    block,
                    samples: 1,
                    swizzle,
                })
                .expect("valid layout");

                let tex_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Alignment: 0,
                    Width: u64::from(width),
                    Height: height,
                    DepthOrArraySize: 1,
                    MipLevels: mips as u16,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                };
                let mut tex: Option<ID3D12Resource> = None;
                let default_heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                };
                let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); mips as usize];
                let mut rows = vec![0u32; mips as usize];
                let mut total = 0u64;
                // SAFETY: valid test texture + footprint query.
                unsafe {
                    self.device
                        .CreateCommittedResource(
                            &default_heap,
                            D3D12_HEAP_FLAG_NONE,
                            &tex_desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut tex,
                        )
                        .expect("create test texture");
                    self.device.GetCopyableFootprints(
                        &tex_desc,
                        0,
                        mips,
                        0,
                        Some(footprints.as_mut_ptr()),
                        Some(rows.as_mut_ptr()),
                        None,
                        Some(&mut total),
                    );
                }
                let tex = tex.expect("texture missing");
                let total_aligned = total.next_multiple_of(FOOTPRINT_ALIGN);

                let tiled_len = layout.size as usize;
                let mut tiled = vec![0u8; tiled_len];
                for (i, b) in tiled.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(131) ^ (i >> 7) ^ (swizzle.0 as usize * 17)) & 0xFF) as u8;
                }
                let upload = self.make_buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    tiled_len as u64,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                unsafe {
                    let mut ptr = std::ptr::null_mut();
                    upload.Map(0, None, Some(&mut ptr)).expect("map upload");
                    std::ptr::copy_nonoverlapping(tiled.as_ptr(), ptr.cast::<u8>(), tiled_len);
                    upload.Unmap(0, None);
                }

                // Use a non-zero 512B-aligned ring offset to verify footprint base offsetting.
                let ring_offset = 1024u64;
                let scratch = self.make_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    ring_offset + total_aligned,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                );
                let readback = self.make_buffer(
                    D3D12_HEAP_TYPE_READBACK,
                    total_aligned,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );

                let src_va = unsafe { upload.GetGPUVirtualAddress() };
                let dst_va = unsafe { scratch.GetGPUVirtualAddress() };
                let enhanced = self.enhanced;
                let root = self.pipeline.root.clone();
                let pso = self.pipeline.pso.clone();

                self.run_and_wait(|list| unsafe {
                    let list7 = enhanced
                        .then(|| list.cast::<ID3D12GraphicsCommandList7>().ok())
                        .flatten();
                    if let Some(l7) = list7.as_ref() {
                        emit_buffer_barrier(
                            l7,
                            &scratch,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        );
                    } else {
                        list.ResourceBarrier(&[transition(
                            &scratch,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )]);
                    }

                    list.SetComputeRootSignature(&root);
                    list.SetPipelineState(&pso);
                    list.SetComputeRootShaderResourceView(1, src_va);
                    list.SetComputeRootUnorderedAccessView(2, dst_va);

                    for (mip, (fp, &r)) in footprints.iter().zip(&rows).enumerate() {
                        let c = DispatchConsts::from_layout(
                            &layout,
                            mip as u32,
                            0,
                            (ring_offset + fp.Offset) as u32,
                            fp.Footprint.RowPitch,
                            fp.Footprint.RowPitch * r,
                            false,
                        )
                        .expect("consts");
                        let (gx, gy, gz) = c.groups();
                        list.SetComputeRoot32BitConstants(0, 16, std::ptr::from_ref(&c).cast(), 0);
                        list.Dispatch(gx, gy, gz);
                    }

                    if let Some(l7) = list7.as_ref() {
                        emit_buffer_barrier(
                            l7,
                            &scratch,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        );
                    } else {
                        list.ResourceBarrier(&[transition(
                            &scratch,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                    }

                    for (mip, fp) in footprints.iter().enumerate() {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&tex),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                SubresourceIndex: mip as u32,
                            },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&scratch),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                    Offset: ring_offset + fp.Offset,
                                    ..*fp
                                },
                            },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }

                    list.ResourceBarrier(&[transition(
                        &tex,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);

                    for (mip, fp) in footprints.iter().enumerate() {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&readback),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&tex),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                SubresourceIndex: mip as u32,
                            },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                });

                let gpu_bytes = unsafe {
                    let mut ptr = std::ptr::null_mut();
                    readback.Map(0, None, Some(&mut ptr)).expect("map readback");
                    let out = std::slice::from_raw_parts(
                        ptr.cast::<u8>().cast_const(),
                        total_aligned as usize,
                    )
                    .to_vec();
                    readback.Unmap(0, None);
                    out
                };

                for (mip, (fp, &r)) in footprints.iter().zip(&rows).enumerate() {
                    let m = &layout.mips[mip];
                    let pitch = fp.Footprint.RowPitch as usize;
                    let depth_pitch = pitch * r as usize;
                    let start = fp.Offset as usize;
                    let end = (start + depth_pitch).min(total as usize);
                    let mut cpu = vec![0u8; end - start];
                    layout
                        .detile(&tiled, mip as u32, 0, &mut cpu, pitch, depth_pitch)
                        .expect("CPU detile");
                    let row_bytes = m.width as usize * elem_bytes as usize;
                    for y in 0..m.height as usize {
                        let row_off = y * pitch;
                        assert_eq!(
                            &gpu_bytes[start + row_off..start + row_off + row_bytes],
                            &cpu[row_off..row_off + row_bytes],
                            "[{}] CopyTextureRegion mismatch format={format:?} swizzle={swizzle:?} mip={mip} y={y}",
                            self.name,
                        );
                    }
                }
            }
        }
    }

    fn run_exhaustive_matrix(gpu: &mut TestGpu) {
        let thin_swizzles = [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ];
        let elem_sizes = [1u32, 2, 4, 8, 16];

        // 1. ALL MICRO[0..1] (thin S & D) x {1,2,4,8,16}B x {256B,4K,64K}
        //    covering full mip chains + mip tails + odd/NPOT extents + 2D arrays + tiny odd rows.
        for &swizzle in &thin_swizzles {
            for &element_bytes in &elem_sizes {
                // Power-of-2 with full mip chain + mip tail (non-zero src_base=512).
                let pow2 = Layout::new(&Desc {
                    dimension: Dimension::Tex2d,
                    width: 256,
                    height: 128,
                    depth: 1,
                    mips: 9,
                    element_bytes,
                    block: 1,
                    samples: 1,
                    swizzle,
                })
                .expect("pow2 layout");
                gpu.verify_layout(&pow2, 512, u32::MAX, "2d_pow2_tail");

                // Odd/NPOT with mip tail + 2D array slices (`depth = 3`).
                let npot_arr = Layout::new(&Desc {
                    dimension: Dimension::Tex2d,
                    width: 137,
                    height: 89,
                    depth: 3,
                    mips: 8,
                    element_bytes,
                    block: 1,
                    samples: 1,
                    swizzle,
                })
                .expect("npot array layout");
                gpu.verify_layout(&npot_arr, 0, u32::MAX, "2d_npot_array_tail");

                // Tiny odd extents (hits width % 4 != 0 and width % 2 != 0 edge cases).
                for &(w, h, m) in &[(1u32, 1u32, 1u32), (3, 5, 3), (7, 1, 3), (5, 13, 4)] {
                    let tiny = Layout::new(&Desc {
                        dimension: Dimension::Tex2d,
                        width: w,
                        height: h,
                        depth: 2,
                        mips: m,
                        element_bytes,
                        block: 1,
                        samples: 1,
                        swizzle,
                    })
                    .expect("tiny odd layout");
                    gpu.verify_layout(&tiny, 0, u32::MAX, "2d_tiny_odd");
                }

                // Block-compressed (4x4 blocks) odd/NPOT + mip tail for 8B (BC1/BC4) & 16B (BC3/BC7).
                if element_bytes >= 8 {
                    let bc = Layout::new(&Desc {
                        dimension: Dimension::Tex2d,
                        width: 133,
                        height: 77,
                        depth: 2,
                        mips: 8,
                        element_bytes,
                        block: 4,
                        samples: 1,
                        swizzle,
                    })
                    .expect("bc layout");
                    gpu.verify_layout(&bc, 512, u32::MAX, "2d_bc_npot_tail");
                }
            }
        }

        // 2. ALL MICRO[2] (thick 3D) x {1,2,4,8,16}B x {4K,64K} + odd/NPOT + multiple slabs + mip tails.
        let thick_swizzles = [Swizzle::SW_4KB_S, Swizzle::SW_64KB_S];
        for &swizzle in &thick_swizzles {
            for &element_bytes in &elem_sizes {
                let vol = Layout::new(&Desc {
                    dimension: Dimension::Tex3d,
                    width: 37,
                    height: 29,
                    depth: 19,
                    mips: 6,
                    element_bytes,
                    block: 1,
                    samples: 1,
                    swizzle,
                })
                .expect("3d thick layout");
                gpu.verify_layout(&vol, 512, u32::MAX, "3d_thick_npot_tail");
            }
        }

        // 3. Partial `held` bitmask (zero-fill unheld mips) + partial `first_mip > 0`
        //    (`bytes_from(first_mip)` held-only streaming slice, matching `texture.rs`).
        let held_layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth: 1,
            mips: 10,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .expect("held layout");
        // Mips 0 and 1 unheld (zero-filled), mips 2..10 held (detiled).
        gpu.verify_layout(&held_layout, 0, !0b11u32, "2d_held_zero_fill");
        // Held-only streaming from mip 3 (`bytes_from(3)` << `layout.size`).
        gpu.verify_layout_from(&held_layout, 3, 512, u32::MAX, "2d_held_first_mip3");

        // 4. End-to-end Enhanced Buffer Barrier + `CopyTextureRegion` into real `TEXTURE2D`.
        gpu.verify_copy_texture_region_end_to_end();
    }

    #[test]
    fn gpudetile_exhaustive_byte_exact_warp_and_hardware() {
        let mut ran = 0usize;
        if let Some(mut warp) = TestGpu::open(true) {
            run_exhaustive_matrix(&mut warp);
            ran += 1;
        }
        if let Some(mut hw) = TestGpu::open(false) {
            run_exhaustive_matrix(&mut hw);
            ran += 1;
        }
        assert!(ran > 0, "expected at least WARP or hardware D3D12 adapter");
    }

    #[test]
    fn gpudetile_ring_tracker_wrap_reclaim_and_full_fallback() {
        let mut ring = RingTracker::new(4096);
        assert_eq!(ring.try_alloc(1500), Some(0)); // aligns to 1536, head=1536
        assert_eq!(ring.try_alloc(1500), Some(1536)); // aligns to 1536, head=3072
        ring.commit(1);
        // Only 1024 bytes left at end; 1536 needs wrap, which requires tail to advance.
        assert_eq!(ring.try_alloc(1500), None);
        // A 1024-byte allocation still fits at the end before wrapping.
        assert_eq!(ring.try_alloc(1000), Some(3072));
        ring.commit(2);
        assert_eq!(ring.try_alloc(512), None);
        // Retiring fence 1 frees bytes 0..3072 -> offset wraps cleanly to 0.
        ring.reclaim(1);
        assert_eq!(ring.try_alloc(2048), Some(0));
        ring.commit(3);
        // Fence 2 retires 3072..4096; fence 3 retires 0..2048.
        ring.reclaim(2);
        assert_eq!(ring.try_alloc(2048), Some(2048));
        ring.reclaim_all_sync(4);
        assert_eq!(ring.head, ring.tail);
    }

    #[test]
    fn gpudetile_eligibility_and_pattern_packing() {
        // Verify all 45 MICRO[0..2] x {1,2,4,8,16}B x {256B,4K,64K} pack without panicking.
        for kind in 0..3usize {
            for block_log2 in [8u32, 12, 16] {
                for elem_log2 in 0..5u32 {
                    let [x, y, z] = cached_pattern_bits(kind, elem_log2, block_log2);
                    assert_ne!(x | y | z, 0);
                }
            }
        }

        // Tiny (<16 KiB) rejected; >=16 KiB tiled accepted; LINEAR and XOR rejected.
        let tiny = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 32,
            height: 32,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap();
        assert!(!layout_eligible(&tiny, tiny.size as usize, 8192, 0, 1));

        let big = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 1,
            mips: 9,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        assert!(layout_eligible(&big, big.size as usize, big.size, 0, 9));

        let linear = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        assert!(!layout_eligible(&linear, linear.size as usize, linear.size, 0, 1));

        let xor = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S_X,
        })
        .unwrap();
        assert!(!layout_eligible(&xor, xor.size as usize, xor.size, 0, 1));
    }

    #[test]
    fn gpudetile_rebar_src_ring_copy_and_hardware_detile() {
        // 1. Verify `copy_wc_to_rebar` handles every unaligned head/tail size cleanly.
        for &(misalign, len) in &[(0usize, 13usize), (1, 31), (7, 65), (15, 257), (31, 4099)] {
            let mut src = vec![0u8; misalign + len + 32];
            for (i, b) in src.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(73) ^ (i >> 3)) & 0xFF) as u8;
            }
            let mut dst = vec![0xAAu8; len + 16];
            // SAFETY: non-overlapping slices of valid lengths.
            unsafe { copy_wc_to_rebar(dst.as_mut_ptr().add(3), src.as_ptr().add(misalign), len) };
            assert_eq!(&dst[3..3 + len], &src[misalign..misalign + len]);
        }

        // 2. Live hardware `RebarSrcRing` detile verification (0 byte mismatches vs CPU).
        let Some(mut hw) = TestGpu::open(false) else {
            return;
        };
        if !crate::rebar_arena::gpu_upload_heap_supported(&hw.device) {
            return;
        }
        let mut ring = RebarSrcRing::new(&hw.device, None, 4 << 20).expect("RebarSrcRing 4 MiB");
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 1,
            mips: 9,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .expect("layout");
        let tiled_len = layout.size as usize;
        let mut tiled = vec![0u8; tiled_len];
        for (i, b) in tiled.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(167) ^ (i >> 5)) & 0xFF) as u8;
        }

        let src_off = ring
            .tracker
            .try_alloc((tiled_len as u64).next_multiple_of(4))
            .expect("ring alloc");
        // SAFETY: valid slice inside mapped ReBAR ring.
        unsafe {
            copy_wc_to_rebar(ring.cpu_ptr.add(src_off as usize), tiled.as_ptr(), tiled_len);
        }
        crate::rebar_arena::sfence();

        let m0 = &layout.mips[0];
        let row_bytes = m0.width as usize * 16;
        let row_pitch = row_bytes.next_multiple_of(256);
        let depth_pitch = row_pitch * m0.height as usize;
        let consts = DispatchConsts::from_layout(
            &layout,
            0,
            0,
            0,
            row_pitch as u32,
            depth_pitch as u32,
            false,
        )
        .expect("consts");

        let scratch = hw.make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            depth_pitch as u64,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let readback = hw.make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            depth_pitch as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let src_va = ring.gpu_va + src_off;
        // SAFETY: live GPU buffer.
        let dst_va = unsafe { scratch.GetGPUVirtualAddress() };
        let root = hw.pipeline.root.clone();
        let pso = hw.pipeline.pso.clone();
        let enhanced = hw.enhanced;

        hw.run_and_wait(|list| unsafe {
            let list7 = enhanced
                .then(|| list.cast::<ID3D12GraphicsCommandList7>().ok())
                .flatten();
            if let Some(l7) = list7.as_ref() {
                emit_buffer_barrier(
                    l7,
                    &scratch,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                );
            } else {
                list.ResourceBarrier(&[transition(
                    &scratch,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootShaderResourceView(1, src_va);
            list.SetComputeRootUnorderedAccessView(2, dst_va);
            let (gx, gy, gz) = consts.groups();
            list.SetComputeRoot32BitConstants(0, 16, std::ptr::from_ref(&consts).cast(), 0);
            list.Dispatch(gx, gy, gz);
            if let Some(l7) = list7.as_ref() {
                emit_buffer_barrier(
                    l7,
                    &scratch,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                );
            } else {
                list.ResourceBarrier(&[transition(
                    &scratch,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            list.CopyBufferRegion(&readback, 0, &scratch, 0, depth_pitch as u64);
        });
        ring.tracker.reclaim_all_sync(1);
        assert_eq!(ring.tracker.head, ring.tracker.tail);

        let mut cpu = vec![0u8; depth_pitch];
        layout
            .detile(&tiled, 0, 0, &mut cpu, row_pitch, depth_pitch)
            .expect("CPU detile");
        let gpu_bytes = unsafe {
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).expect("map readback");
            let out = std::slice::from_raw_parts(ptr.cast::<u8>().cast_const(), depth_pitch).to_vec();
            readback.Unmap(0, None);
            out
        };
        for y in 0..m0.height as usize {
            let off = y * row_pitch;
            assert_eq!(
                &gpu_bytes[off..off + row_bytes],
                &cpu[off..off + row_bytes],
                "ReBAR GPU_UPLOAD detile mismatch at y={y}"
            );
        }
    }
}
