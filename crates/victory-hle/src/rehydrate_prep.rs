//! `VICTORY_REHYDRATE_PREP=1` (off by default): the executable's calls to
//! unpack packed ray-tracing structures (`XboxBvhBuilder.dll`'s batched
//! rehydrate) go through a wrapper here first, which makes the title memory
//! the unpacking reads ready before the builder records its stages: each
//! structure's geometry (vertex buffer, index buffer, transform, boxes), named
//! by pointers in its build description, which the by-address memory does not
//! see otherwise. A page without a copy reads 0 at a stage that runs once: a
//! static structure unpacked with zero or stale floats for the rest of the
//! run, whose instances get boxes of ~1e34 that every ray walks into.
//!
//! `VICTORY_REHYDRATE_PREP=log` only logs what would be made ready (in
//! builds with diagnostics) and changes nothing.
//!
//! The build descriptions are the standard D3D12 ones
//! (`D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` with its inputs and
//! `D3D12_RAYTRACING_GEOMETRY_DESC`s). The only addition to them is a bit 15
//! flag in a triangle geometry's vertex stride, which is masked off.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use victory_gpu::rtas::{RtMode, dxgi_fmt, meshlet_ib_byte_span, rt_mode};

/// The builder's DLL as the executable imports it.
pub const DLL: &str = "XboxBvhBuilder.dll";

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    Log,
    On,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_REHYDRATE_PREP")
            .as_deref()
            .map(str::trim)
        {
            Ok("1") => Mode::On,
            Ok("log") => Mode::Log,
            _ => Mode::Off,
        }
    })
}

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`: type, flags,
/// count, layout, then the descriptions (an array or an array of pointers).
const INPUTS_SIZE: usize = 24;
/// `D3D12_RAYTRACING_GEOMETRY_DESC`.
const GEOMETRY_SIZE: usize = 56;
/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`: destination,
/// inputs, source, scratch.
const BUILD_DESC_SIZE: usize = 8 + INPUTS_SIZE + 8 + 8;

fn bvh_builder_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

fn bvh_stub_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_STUB").is_none_or(|v| v != "0"))
}

static BVH_STUB_CALLS: AtomicU64 = AtomicU64::new(0);

/// ABI-safe no-op for `XboxBvhBuilder.dll` command-list recording methods
/// (`Build*`/`Rehydrate*`/`Copy*`) when ray tracing is off (`VICTORY_BVH_BUILDER != 1`).
/// On x64 Windows the caller cleans the stack and returning `0` satisfies both
/// `void` and `HRESULT` (`S_OK`) callers without recording dead compute dispatches.
extern "system" fn bvh_noop() -> i32 {
    let n = BVH_STUB_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || (n <= 1024 && n.is_power_of_two()) || n.is_multiple_of(10_000) {
        tracing::debug!(calls = n, "XboxBvhBuilder recording stubbed (VICTORY_BVH_BUILDER!=1)");
    }
    0
}

/// For [`DLL`]'s import `name` bound to `original`: returns a lightweight no-op
/// for `Build*`/`Rehydrate*`/`Copy*` recording methods when `VICTORY_BVH_BUILDER != 1`
/// (preventing hundreds/thousands of dead BVH compute dispatches from entering `thin`),
/// or the rehydrate-prep wrapper when `VICTORY_REHYDRATE_PREP` is active.
pub fn wrap(name: &str, original: usize) -> Option<usize> {
    if original == 0 {
        return None;
    }
    let stripped = name.strip_prefix('?')?;
    let rt = rt_mode();
    // In Shadow/Hw modes, `modules::dxr_bvh` serves all 7 `XboxBvhBuilder.dll` IAT imports directly.
    if rt.uses_dxr() {
        return None;
    }
    if rt == RtMode::Off && !bvh_builder_on() && bvh_stub_on() {
        let is_record_op = stripped.starts_with("BuildRaytracingAccelerationStructure")
            || stripped.starts_with("RehydrateRaytracingAccelerationStructure")
            || stripped.starts_with("CopyRaytracingAccelerationStructure");
        if is_record_op {
            tracing::info!(name, "XboxBvhBuilder recording method stubbed (RT off)");
            return Some(bvh_noop as *const () as usize);
        }
    }
    if rt == RtMode::Off && mode() == Mode::Off {
        return None;
    }
    if !stripped.starts_with("RehydrateRaytracingAccelerationStructureBatched2X@") {
        return None;
    }
    ORIGINAL.store(original, Ordering::Relaxed);
    tracing::info!(name, ?rt, "rehydrate prep: wrapped");
    Some(rehydrate as *const () as usize)
}

/// Safely reads a little-endian `u32` from title memory at `addr` if its page is committed and readable.
fn read_title_u32(addr: u64) -> Option<u32> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        PAGE_WRITECOPY, VirtualQuery,
    };
    if addr < 0x1_0000 {
        return None;
    }
    let mut mbi = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::zeroed();
    // SAFETY: VirtualQuery writes a valid MEMORY_BASIC_INFORMATION struct.
    let queried = unsafe {
        VirtualQuery(
            addr as *const std::ffi::c_void,
            mbi.as_mut_ptr(),
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if queried == 0 {
        return None;
    }
    // SAFETY: VirtualQuery succeeded.
    let mbi = unsafe { mbi.assume_init() };
    let readable = mbi.State == MEM_COMMIT
        && (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0
        && (mbi.Protect
            & (PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY))
            != 0;
    let region_end = (mbi.BaseAddress as u64).saturating_add(mbi.RegionSize as u64);
    if !readable || addr.saturating_add(4) > region_end {
        return None;
    }
    // SAFETY: verified committed & readable for 4 bytes.
    Some(unsafe { (addr as *const u32).read_unaligned() })
}

/// Lightweight format histogram recorded when `VICTORY_RT_MODE != off`.
#[derive(Default, Debug)]
struct FormatHistogram {
    vfmt: BTreeMap<u32, u64>,
    ifmt: BTreeMap<u32, u64>,
    bit15: u64,
    aabb: u64,
    num_descs_zero: u64,
    bit24_zero: u64,
    total_geoms: u64,
}

impl FormatHistogram {
    fn record_triangle(&mut self, vfmt: u32, ifmt: u32, bit15: bool) {
        *self.vfmt.entry(vfmt).or_insert(0) += 1;
        *self.ifmt.entry(ifmt).or_insert(0) += 1;
        if bit15 {
            self.bit15 += 1;
        }
        self.total_geoms += 1;
    }

    fn record_aabb(&mut self) {
        self.aabb += 1;
        self.total_geoms += 1;
    }

    fn record_num_descs_zero(&mut self) {
        self.num_descs_zero += 1;
    }

    fn record_bit24_zero(&mut self) {
        self.bit24_zero += 1;
    }
}

static HISTOGRAM: Mutex<Option<FormatHistogram>> = Mutex::new(None);

fn with_histogram(f: impl FnOnce(&mut FormatHistogram)) {
    let mut guard = HISTOGRAM.lock().unwrap_or_else(|e| e.into_inner());
    let h = guard.get_or_insert_with(FormatHistogram::default);
    f(h);
}

/// A field of type `T` at byte `offset` of `p`.
///
/// # Safety
/// `p + offset` must be readable for `T`.
unsafe fn field<T: Copy>(p: *const u8, offset: usize) -> T {
    // SAFETY: by the caller.
    unsafe { p.add(offset).cast::<T>().read_unaligned() }
}

/// Bytes of an index of DXGI format `format` (0: no index buffer).
fn index_size(format: u32) -> u64 {
    match format {
        // R16_UINT, R16_TYPELESS.
        57 | 53 => 2,
        // R32_UINT, R32_TYPELESS.
        42 | 39 => 4,
        _ => 0,
    }
}

/// The title ranges a structure's unpacking reads, from the inputs at
/// `inputs`, optionally updating `hist` when `VICTORY_RT_MODE != off`.
///
/// # Safety
/// `inputs` points to the title's inputs structure.
unsafe fn ranges_with(
    inputs: *const u8,
    out: &mut Vec<(u64, u64)>,
    mut hist: Option<&mut FormatHistogram>,
    mut read_u32: impl FnMut(u64) -> Option<u32>,
) {
    // SAFETY: the inputs structure (24 bytes).
    let (kind, n, layout, descs) = unsafe {
        (
            field::<u32>(inputs, 0),
            field::<u32>(inputs, 8),
            field::<u32>(inputs, 12),
            field::<u64>(inputs, 16) as *const u8,
        )
    };
    if kind == 1 && n == 0 {
        if let Some(h) = hist.as_deref_mut() {
            h.record_num_descs_zero();
        }
        return;
    }
    // Bottom levels only, laid out as an array or an array of pointers.
    if kind != 1 || layout > 1 || descs.is_null() || n > 4096 {
        return;
    }
    for i in 0..n as usize {
        // SAFETY: the array (or array of pointers) of `n` geometry descriptions.
        let g = unsafe {
            if layout == 0 {
                descs.add(i * GEOMETRY_SIZE)
            } else {
                field::<u64>(descs, i * 8) as *const u8
            }
        };
        if g.is_null() {
            continue;
        }
        // SAFETY: one geometry description.
        match unsafe { field::<u32>(g, 0) } {
            0 => {
                // SAFETY: its triangles part (Transform3x4 @ 8, IndexFormat @ 16, VertexFormat @ 20,
                // IndexCount @ 24, VertexCount @ 28, IndexBuffer @ 32, VertexBuffer @ 40, Stride @ 48).
                let (transform, ifmt, vfmt, icount, vcount, ib, vb, raw_stride) = unsafe {
                    (
                        field::<u64>(g, 8),
                        field::<u32>(g, 16),
                        field::<u32>(g, 20),
                        field::<u32>(g, 24),
                        field::<u32>(g, 28),
                        field::<u64>(g, 32),
                        field::<u64>(g, 40),
                        field::<u64>(g, 48),
                    )
                };
                // Bit 15 of the stride is Rockstar's winding-swap flag (`i0 <-> i2`); mask it off.
                let bit15 = (raw_stride & 0x8000) != 0;
                let stride = raw_stride & 0x7FFF;
                if let Some(h) = hist.as_deref_mut() {
                    h.record_triangle(vfmt, ifmt, bit15);
                }
                if vb != 0 && vcount != 0 {
                    if vfmt == dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED && vb >= 0x20 {
                        // Bug 1 fix (#164): Rockstar's vfmt=16 reads a 32-byte quantizer header at `VB - 0x20`.
                        let span = 0x20u64.saturating_add(stride.max(8).saturating_mul(u64::from(vcount)));
                        out.push((vb - 0x20, span));
                    } else {
                        out.push((vb, stride.max(4).saturating_mul(u64::from(vcount))));
                    }
                }
                if ib != 0 && icount != 0 {
                    let ib_span = if ifmt == dxgi_fmt::R16_TYPELESS_MESHLET {
                        // Bug 2 fix (#164): exact meshlet-compressed IB byte span from header + cluster headers.
                        meshlet_ib_byte_span(icount, |off| read_u32(ib.saturating_add(off)))
                    } else {
                        index_size(ifmt).max(2).saturating_mul(u64::from(icount))
                    };
                    out.push((ib, ib_span));
                }
                if transform != 0 {
                    out.push((transform, 48));
                }
            }
            1 => {
                if let Some(h) = hist.as_deref_mut() {
                    h.record_aabb();
                }
                // SAFETY: its boxes part: count, start, stride.
                let (count, start, stride) =
                    unsafe { (field::<u64>(g, 8), field::<u64>(g, 16), field::<u64>(g, 24)) };
                if start != 0 && count != 0 {
                    out.push((start, stride.max(24).saturating_mul(count)));
                }
            }
            _ => {}
        }
    }
}

/// The title ranges a structure's unpacking reads, from the inputs at `inputs`.
///
/// # Safety
/// `inputs` points to the title's inputs structure.
unsafe fn ranges(inputs: *const u8, out: &mut Vec<(u64, u64)>, record_hist: bool) {
    if record_hist {
        with_histogram(|h| {
            // SAFETY: by the caller.
            unsafe { ranges_with(inputs, out, Some(h), read_title_u32) };
        });
    } else {
        // SAFETY: by the caller.
        unsafe { ranges_with(inputs, out, None, read_title_u32) };
    }
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static ITEMS: AtomicU64 = AtomicU64::new(0);
static MISSING_BEFORE: AtomicU64 = AtomicU64::new(0);
static MISSING_AFTER: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static SAID: AtomicU64 = AtomicU64::new(0);

type Rehydrate = extern "C" fn(*mut u8, *mut u8, u32, *const u8, *const u64) -> i32;

extern "C" fn rehydrate(
    this: *mut u8,
    list: *mut u8,
    count: u32,
    descs: *const u8,
    extra: *const u64,
) -> i32 {
    if !descs.is_null() && count < 1 << 16 {
        let rt_active = rt_mode().is_active();
        let apply = mode() == Mode::On || rt_mode() == RtMode::Sw;
        let mut wanted = Vec::new();
        for i in 0..count as usize {
            wanted.clear();
            // SAFETY: `count` build descriptions; the inputs at byte 8.
            let (dest, inputs) = unsafe {
                let d = descs.add(i * BUILD_DESC_SIZE);
                (field::<u64>(d, 0), d.add(8))
            };
            if rt_active {
                // Check packed CPU header bit 24 (`DEHYDRATED = 0x0100_0000`) when available.
                let hdr_addr = if !extra.is_null() {
                    // SAFETY: `extra` holds `count` CPU-readable header pointers.
                    unsafe { *extra.add(i) }
                } else {
                    dest
                };
                if let Some(hdr0) = read_title_u32(hdr_addr)
                    && (hdr0 & 0x0100_0000) == 0
                {
                    with_histogram(FormatHistogram::record_bit24_zero);
                }
            }
            // SAFETY: as above.
            unsafe { ranges(inputs, &mut wanted, rt_active) };
            let (before, after, frame) = victory_gpu::prepare_inputs(&wanted, apply);
            MISSING_BEFORE.fetch_add(u64::from(before), Ordering::Relaxed);
            MISSING_AFTER.fetch_add(u64::from(after), Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if before > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 400 {
                let mut header = [0u8; 8];
                // SAFETY: a title address the title passed as the destination.
                unsafe { std::ptr::copy_nonoverlapping(dest as *const u8, header.as_mut_ptr(), 8) };
                let list: Vec<String> = wanted
                    .iter()
                    .map(|(a, l)| format!("{a:#x}+{l:#x}"))
                    .collect();
                tracing::info!(
                    "rehydrate prep: frame {} dest {dest:#x} header {:#018x}: pages without a copy {before} -> {after}; reads {}",
                    frame,
                    u64::from_le_bytes(header),
                    list.join(" ")
                );
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (dest, frame);
        }
        ITEMS.fetch_add(u64::from(count), Ordering::Relaxed);
    }
    let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if calls.is_power_of_two() || calls.is_multiple_of(500) {
        tracing::info!(
            calls,
            items = ITEMS.load(Ordering::Relaxed),
            pages_missing_before = MISSING_BEFORE.load(Ordering::Relaxed),
            pages_missing_after = MISSING_AFTER.load(Ordering::Relaxed),
            "rehydrate prep: unpack calls so far, and the pages their inputs had no copy of"
        );
        if rt_mode().is_active() {
            with_histogram(|h| {
                tracing::info!(
                    total_geoms = h.total_geoms,
                    vfmt = ?h.vfmt,
                    ifmt = ?h.ifmt,
                    bit15 = h.bit15,
                    aabb = h.aabb,
                    num_descs_zero = h.num_descs_zero,
                    bit24_zero = h.bit24_zero,
                    "rehydrate prep: RT geometry format histogram"
                );
            });
        }
    }
    // SAFETY: the builder's own function of this signature, bound before.
    let original: Rehydrate =
        unsafe { std::mem::transmute::<usize, Rehydrate>(ORIGINAL.load(Ordering::Relaxed)) };
    original(this, list, count, descs, extra)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_gpu::rtas::RawGeometryDesc;

    #[test]
    fn ranges_fixes_vfmt16_header_and_meshlet_ib53_and_records_histogram() {
        // Mock meshlet IB at fake address `ib_addr`:
        // 1 cluster, 4 tri dwords -> prim_base = 12 + 16 = 28, vert_table_base = 28 + 16 = 44
        // cluster 0 vertOff = 10 -> span = 44 + (10 + 128) * 2 = 320 bytes (vs naive 2*12 = 24 bytes!).
        let ib_addr = 0x2_0000_1000u64;
        let vb_addr = 0x2_0001_0000u64; // page boundary: VB-0x20 lies in previous 64 KiB page!
        let mut meshlet_words = vec![0u32; 16];
        meshlet_words[0] = 1; // numClusters
        meshlet_words[1] = 4; // numTriDwords
        meshlet_words[3] = 0; // cluster 0 c0
        meshlet_words[4] = 10; // cluster 0 c1 (vertOff=10)

        let geoms = [
            RawGeometryDesc::triangles(
                1,
                0x2_0002_0000,
                dxgi_fmt::R16_TYPELESS_MESHLET,
                dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED,
                12, // 4 tris * 3
                8,  // 8 verts
                ib_addr,
                vb_addr,
                0x8000 | 8, // bit15 winding swap + 8B stride
            ),
            RawGeometryDesc::aabbs(1, 3, 0x2_0003_0000, 24),
        ];

        let mut inputs = [0u8; INPUTS_SIZE];
        inputs[0..4].copy_from_slice(&1u32.to_le_bytes()); // BLAS
        inputs[8..12].copy_from_slice(&(geoms.len() as u32).to_le_bytes());
        inputs[12..16].copy_from_slice(&0u32.to_le_bytes()); // ARRAY layout
        inputs[16..24].copy_from_slice(&(geoms.as_ptr() as u64).to_le_bytes());

        let mut out = Vec::new();
        let mut hist = FormatHistogram::default();
        // SAFETY: `inputs` points to valid stack inputs and `geoms` slice.
        unsafe {
            ranges_with(&inputs[0], &mut out, Some(&mut hist), |addr| {
                let off = addr.checked_sub(ib_addr)?;
                meshlet_words.get((off / 4) as usize).copied()
            });
        }

        // Bug 1 check: VB range MUST begin at `vb_addr - 0x20` and span `0x20 + 8 * 8 = 96` bytes.
        assert_eq!(out[0], (vb_addr - 0x20, 0x20 + 64));
        // Bug 2 check: IB range MUST use exact meshlet span (320 bytes), NOT 2 * 12 = 24 bytes!
        assert_eq!(out[1], (ib_addr, 320));
        // Transform + AABB ranges intact.
        assert_eq!(out[2], (0x2_0002_0000, 48));
        assert_eq!(out[3], (0x2_0003_0000, 72));

        // Histogram check.
        assert_eq!(hist.vfmt.get(&16), Some(&1));
        assert_eq!(hist.ifmt.get(&53), Some(&1));
        assert_eq!(hist.bit15, 1);
        assert_eq!(hist.aabb, 1);
        assert_eq!(hist.num_descs_zero, 0);
        assert_eq!(hist.total_geoms, 2);

        // NumDescs == 0 check.
        let mut empty_inputs = [0u8; INPUTS_SIZE];
        empty_inputs[0..4].copy_from_slice(&1u32.to_le_bytes());
        out.clear();
        // SAFETY: valid stack inputs.
        unsafe {
            ranges_with(&empty_inputs[0], &mut out, Some(&mut hist), |_| None);
        }
        assert!(out.is_empty());
        assert_eq!(hist.num_descs_zero, 1);
    }
}
