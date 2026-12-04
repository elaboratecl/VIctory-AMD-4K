//! `XboxBvhBuilder.dll` 7-import IAT HLE for native PC DXR 1.1 HWRT.
//!
//! Strictly inactive when `VICTORY_RT_MODE=off` (default) or `sw` so RT-OFF
//! has zero behavior change and `XboxBvhBuilder.dll` remains completely
//! untouched. When `VICTORY_RT_MODE=shadow|hw`, serves all 7 GTA VI IAT
//! imports (`game_scarlett_master.exe` IAT `0x06793f78..0x06793fa8`),
//! canonicalizing `GetPrebuildInfo` via `ID3D12Device5` and enqueuing
//! `BUILD_RTAS` / `REHYDRATE_RTAS` / `COPY_RTAS` into `Front::words`
//! (`victory_gpu::list::thin`) so THIN replays them in exact submission order
//! onto the RX 6800 DXR 1.1 runtime (`victory_gpu::rtas`).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use victory_gpu::rtas::{PrebuildInfo, RtMode, rt_mode};

use crate::{HleExport, HleModule};

/// Exact 7 mangled MSVC x64 exports imported by `game_scarlett_master.exe`
/// (`IAT 0x06793f78..0x06793fa8`, verified directly from `XboxBvhBuilder.dll`
/// April 2025 GXDK Update 5).
pub const EXPORT_CTOR: &str = "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z";
pub const EXPORT_DTOR: &str = "??1XboxBvhBuilder@@QEAA@XZ";
pub const EXPORT_BUILD_BATCHED_2X: &str =
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
pub const EXPORT_COPY_AS: &str =
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
pub const EXPORT_GET_PREBUILD_INFO: &str =
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";
pub const EXPORT_REHYDRATE_BATCHED_2X: &str =
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
pub const EXPORT_SET_64BIT_MORTON_CODES: &str = "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z";

/// All 7 GTA VI IAT export names in IAT order (`0x06793f78..0x06793fa8`).
pub const ALL_EXPORTS: [&str; 7] = [
    EXPORT_CTOR,
    EXPORT_DTOR,
    EXPORT_BUILD_BATCHED_2X,
    EXPORT_COPY_AS,
    EXPORT_GET_PREBUILD_INFO,
    EXPORT_REHYDRATE_BATCHED_2X,
    EXPORT_SET_64BIT_MORTON_CODES,
];

/// Whether `dxr_bvh` should intercept `XboxBvhBuilder.dll` for `mode`.
/// Strictly active ONLY for `RtMode::Shadow | RtMode::Hw`.
#[inline]
pub const fn serving_for_mode(mode: RtMode) -> bool {
    mode.uses_dxr()
}

/// Whether `dxr_bvh` is active under the current `VICTORY_RT_MODE`.
pub fn serving() -> bool {
    serving_for_mode(rt_mode())
}

/// `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)` (RVA `0x21330`).
/// O(1) no-op returning `this` (eliminates loading all 52 spilled builder compute PSOs).
extern "system" fn ctor(this: *mut c_void, _device: *mut c_void, _flag: u8) -> *mut c_void {
    tracing::info!(
        this = ?this,
        mode = ?rt_mode(),
        "dxr_bvh: XboxBvhBuilder::ctor intercepted (HLE DXR 1.1)"
    );
    this
}

/// `XboxBvhBuilder::~XboxBvhBuilder()` (RVA `0x21590`).
extern "system" fn dtor(_this: *mut c_void) {}

/// `XboxBvhBuilder::Set64BitMortonCodes(bool)` (RVA `0x21bd0`).
extern "system" fn set_64bit_morton_codes(_this: *mut c_void, _enable: u8) {}

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(pInputs, pStreamDesc, pInfo)` (RVA `0x21880`).
///
/// Ignores Xbox `pStreamDesc` (`NULL` on PC), canonicalizes Rockstar geometry formats
/// (`vfmt ∈ {16,11,24,28,31,35,49,51} -> R32G32B32_FLOAT` stride 12, `ifmt 53 -> R16_UINT`,
/// `stride &= 0x7FFF`), and queries `ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo`.
extern "system" fn get_prebuild_info(
    _this: *mut c_void,
    inputs: *const u8,
    _stream_desc: *const u8,
    out_info: *mut PrebuildInfo,
) {
    if out_info.is_null() {
        return;
    }
    #[cfg(windows)]
    {
        // SAFETY: title pointers from XboxBvhBuilder IAT call.
        if unsafe { victory_gpu::rtas::get_prebuild_info(inputs, out_info) } {
            return;
        }
    }
    #[cfg(not(windows))]
    let _ = inputs;
    // Fallback when host device is not yet created or lacks DXR 1.1: zero-initialize cleanly.
    // SAFETY: `out_info` is non-null per check above.
    unsafe {
        out_info.write_unaligned(PrebuildInfo::default());
    }
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(list, count, pDescs)` (RVA `0x216a0`).
/// Clones geometry descriptors synchronously and enqueues `BUILD_RTAS` into `Front::words` (`list/thin.rs`).
extern "system" fn build_batched_2x(
    _this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const u8,
) {
    if count == 0 || descs.is_null() {
        return;
    }
    // SAFETY: title pointers from XboxBvhBuilder IAT call.
    unsafe {
        victory_gpu::rtas::record_build_batched(list as usize, count, descs);
    }
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(list, count, pDescs, pCpuHeaders)` (RVA `0x219d0`).
/// Clones geometry descriptors synchronously and enqueues `REHYDRATE_RTAS` into `Front::words` (`list/thin.rs`).
extern "system" fn rehydrate_batched_2x(
    _this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const u8,
    cpu_headers: *const u64,
) -> i32 {
    if count == 0 || descs.is_null() {
        return 0;
    }
    // SAFETY: title pointers from XboxBvhBuilder IAT call.
    unsafe {
        victory_gpu::rtas::record_rehydrate_batched(list as usize, count, descs, cpu_headers);
    }
    0 // S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure(list, dest, src, mode)` (RVA `0x21980`).
/// Enqueues `COPY_RTAS` into `Front::words` (`list/thin.rs`).
extern "system" fn copy_as(
    _this: *mut c_void,
    list: *mut c_void,
    dest: u64,
    src: u64,
    mode: u32,
) {
    if list.is_null() || dest == 0 {
        return;
    }
    victory_gpu::rtas::record_copy_as(list as usize, dest, src, mode);
}

pub fn module() -> HleModule {
    HleModule {
        name: "dxr_bvh",
        dlls: &["xboxbvhbuilder.dll"],
        exports: vec![
            HleExport {
                name: EXPORT_CTOR,
                address: ctor as *const () as usize,
            },
            HleExport {
                name: EXPORT_DTOR,
                address: dtor as *const () as usize,
            },
            HleExport {
                name: EXPORT_BUILD_BATCHED_2X,
                address: build_batched_2x as *const () as usize,
            },
            HleExport {
                name: EXPORT_COPY_AS,
                address: copy_as as *const () as usize,
            },
            HleExport {
                name: EXPORT_GET_PREBUILD_INFO,
                address: get_prebuild_info as *const () as usize,
            },
            HleExport {
                name: EXPORT_REHYDRATE_BATCHED_2X,
                address: rehydrate_batched_2x as *const () as usize,
            },
            HleExport {
                name: EXPORT_SET_64BIT_MORTON_CODES,
                address: set_64bit_morton_codes as *const () as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use victory_gpu::rtas::{RawGeometryDesc, canonicalize_geometry_desc, dxgi_fmt};
    use victory_pe::ImportSymbol;

    fn sym(name: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: name.into(),
        }
    }

    #[test]
    fn rt_mode_off_leaves_xbox_bvh_builder_untouched() {
        assert!(!serving_for_mode(RtMode::Off));
        assert!(!serving_for_mode(RtMode::Sw));
        assert!(serving_for_mode(RtMode::Shadow));
        assert!(serving_for_mode(RtMode::Hw));

        // Under default test environment (`VICTORY_RT_MODE` unset -> `Off`), the global HLE
        // resolver must not intercept any of the 7 `XboxBvhBuilder.dll` imports.
        if rt_mode() == RtMode::Off {
            let resolver = HleResolver::new(HostPolicy::none());
            for export in ALL_EXPORTS {
                assert_eq!(
                    resolver.classify("XboxBvhBuilder.dll", &sym(export)),
                    None,
                    "RtMode::Off must leave {export} untouched"
                );
            }
        }
    }

    #[test]
    fn module_exposes_all_seven_gta6_iat_exports() {
        let m = module();
        assert!(m.serves("XboxBvhBuilder.dll"));
        assert!(m.serves("xboxbvhbuilder.dll"));
        assert!(!m.serves("d3d12_xs.dll"));
        assert_eq!(m.exports.len(), 7);
        for expected in ALL_EXPORTS {
            let found = m.exports.iter().find(|e| e.name == expected);
            assert!(found.is_some(), "missing export {expected}");
            assert_ne!(found.unwrap().address, 0);
        }
        // Constructor must return `this` per MSVC x64 ABI.
        let mut dummy = 0u64;
        let ptr = (&raw mut dummy).cast::<c_void>();
        assert_eq!(ctor(ptr, std::ptr::null_mut(), 0), ptr);
    }

    #[test]
    fn canonicalize_geometry_desc_handles_all_rockstar_formats_ifmt53_and_bit15() {
        let rockstar_vfmts = [
            dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED, // 16
            dxgi_fmt::R16G16B16A16_UNORM,              // 11
            dxgi_fmt::R10G10B10A2_UNORM,               // 24
            dxgi_fmt::R8G8B8A8_UNORM,                  // 28
            dxgi_fmt::R8G8B8A8_SNORM,                  // 31
            dxgi_fmt::R16G16_UNORM,                    // 35
            dxgi_fmt::R8G8_UNORM,                      // 49
            dxgi_fmt::R8G8_SNORM,                      // 51
        ];
        for vfmt in rockstar_vfmts {
            let raw = RawGeometryDesc::triangles(
                1,
                0,
                dxgi_fmt::R16_TYPELESS_MESHLET,
                vfmt,
                18,
                9,
                0x1_0000_2000,
                0x1_0000_4000,
                0x8000 | 16,
            );
            let canon = canonicalize_geometry_desc(&raw);
            assert_eq!(canon.desc.vertex_format(), dxgi_fmt::R32G32B32_FLOAT);
            assert_eq!(canon.desc.vertex_stride, 12);
            assert_eq!(canon.desc.index_format(), dxgi_fmt::R16_UINT);
            assert!(canon.needs_vertex_unpack);
            assert!(canon.needs_index_unpack);
            assert!(canon.winding_swap);
            assert_eq!(canon.clean_vertex_stride, 16);
        }
    }

    #[test]
    fn hle_entrypoints_handle_null_and_rt_off_cleanly() {
        let mut dummy = 0u64;
        let this = (&raw mut dummy).cast::<c_void>();
        build_batched_2x(this, std::ptr::null_mut(), 0, std::ptr::null());
        assert_eq!(
            rehydrate_batched_2x(this, std::ptr::null_mut(), 0, std::ptr::null(), std::ptr::null()),
            0
        );
        copy_as(this, std::ptr::null_mut(), 0, 0, 1);
        set_64bit_morton_codes(this, 1);
        dtor(this);
    }
}
