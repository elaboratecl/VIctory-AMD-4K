//! A host list's D3D12 list, with barrier calls joined (`VICTORY_JOIN_BARRIERS`,
//! on unless `0`; A/B-able with `VICTORY_AB=<s>,VICTORY_JOIN_BARRIERS`) and
//! unified All-or-Nothing Enhanced Texture/Buffer/Global Barrier batching
//! (`VICTORY_ENHANCED_TEX_BARRIERS`, on unless `0` when the adapter supports
//! Enhanced Barriers).
//!
//! State changes (`crate::list::ensure_state`, `HostList::settle`, `texture::alias`),
//! `+0x490` global barriers, and `place.rs` buffer barriers wait here instead of
//! going to the list at once; they flush in order in a single `ID3D12GraphicsCommandList7::Barrier`
//! (or legacy `ResourceBarrier`) call at the next executing command via [`Rec`]'s
//! `Deref`. Mixing legacy `ResourceBarrier` and Enhanced `Barrier` on the same
//! texture within one command list is strictly avoided: when
//! [`enhanced_tex_barriers`] is active, 100% of a `HostList`'s texture transitions
//! go through [`Rec::texture_transition`] -> `D3D12_TEXTURE_BARRIER`.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// Whether barriers are held and batched (`VICTORY_JOIN_BARRIERS`, on unless
/// `0`, or its phase of `VICTORY_AB`).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_BARRIERS").is_none_or(|v| v != "0"))
}

/// Whether `HostList` texture transitions use All-or-Nothing Enhanced Texture
/// Barriers (`VICTORY_ENHANCED_TEX_BARRIERS=1`, opt-in; default OFF on
/// legacy-created textures to avoid RDNA2 `amdxc64.dll` DCC layout-transition
/// spikes until `CreateCommittedResource3`/`CreatePlacedResource2` migration).
pub(crate) fn enhanced_tex_barriers() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ENHANCED_TEX_BARRIERS") {
        return on && crate::host::enhanced_barriers();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_ENHANCED_TEX_BARRIERS").is_some_and(|v| v == "1")
            && crate::host::enhanced_barriers()
    })
}

/// Maps a legacy `D3D12_RESOURCE_STATES` texture bitmask to a strictly
/// RX 6800-legal Enhanced Texture Barrier `(Sync, Access, Layout)` triple.
///
/// Invariants enforced:
/// - `D3D12_BARRIER_SYNC_ALL` is NEVER OR'd with any other sync bit.
/// - Every sync bit in a non-`ALL` mask has >= 1 compatible access bit.
/// - Combined read-only states (such as `DEPTH_READ | SHADER_RESOURCE`) map to
///   `D3D12_BARRIER_LAYOUT_GENERIC_READ` with stage-scoped sync/access bits.
pub(crate) fn legacy_state_to_enhanced(
    state: u32,
) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS, D3D12_BARRIER_LAYOUT) {
    const RENDER_TARGET: u32 = 0x4;
    const UNORDERED_ACCESS: u32 = 0x8;
    const DEPTH_WRITE: u32 = 0x10;
    const DEPTH_READ: u32 = 0x20;
    const NON_PIXEL_SRV: u32 = 0x40;
    const PIXEL_SRV: u32 = 0x80;
    const ALL_SRV: u32 = NON_PIXEL_SRV | PIXEL_SRV;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    const RESOLVE_DEST: u32 = 0x1000;
    const RESOLVE_SOURCE: u32 = 0x2000;
    const SHADING_RATE: u32 = 0x100_0000;
    const GENERIC_READ_MASK: u32 =
        DEPTH_READ | NON_PIXEL_SRV | PIXEL_SRV | COPY_SOURCE | SHADING_RATE;

    let s = crate::host::texture_state(state);
    match s {
        0 => (
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS_COMMON,
            D3D12_BARRIER_LAYOUT_COMMON,
        ),
        RENDER_TARGET => (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        ),
        UNORDERED_ACCESS => (
            D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        ),
        DEPTH_WRITE => (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        ),
        DEPTH_READ => (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        ),
        NON_PIXEL_SRV => (
            D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        ),
        PIXEL_SRV => (
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        ),
        ALL_SRV => (
            D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        ),
        COPY_DEST => (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_LAYOUT_COPY_DEST,
        ),
        COPY_SOURCE => (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
            D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        ),
        RESOLVE_DEST => (
            D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_BARRIER_ACCESS_RESOLVE_DEST,
            D3D12_BARRIER_LAYOUT_RESOLVE_DEST,
        ),
        RESOLVE_SOURCE => (
            D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
            D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
        ),
        SHADING_RATE => (
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
        ),
        _ if (s & !GENERIC_READ_MASK) == 0 => {
            let mut sync = D3D12_BARRIER_SYNC_NONE;
            let mut acc = D3D12_BARRIER_ACCESS_COMMON;
            if (s & DEPTH_READ) != 0 {
                sync |= D3D12_BARRIER_SYNC_DEPTH_STENCIL;
                acc |= D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ;
            }
            match s & ALL_SRV {
                ALL_SRV => {
                    sync |= D3D12_BARRIER_SYNC_ALL_SHADING;
                    acc |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
                }
                NON_PIXEL_SRV => {
                    sync |= D3D12_BARRIER_SYNC_NON_PIXEL_SHADING;
                    acc |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
                }
                PIXEL_SRV => {
                    sync |= D3D12_BARRIER_SYNC_PIXEL_SHADING;
                    acc |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
                }
                _ => {}
            }
            if (s & COPY_SOURCE) != 0 {
                sync |= D3D12_BARRIER_SYNC_COPY;
                acc |= D3D12_BARRIER_ACCESS_COPY_SOURCE;
            }
            if (s & SHADING_RATE) != 0 {
                sync |= D3D12_BARRIER_SYNC_PIXEL_SHADING;
                acc |= D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE;
            }
            if sync == D3D12_BARRIER_SYNC_NONE {
                (
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_LAYOUT_COMMON,
                )
            } else if (s & DEPTH_READ) != 0 {
                // D3D12 Enhanced Barriers: `LAYOUT_GENERIC_READ` forbids `DEPTH_STENCIL_READ`;
                // `LAYOUT_DIRECT_QUEUE_GENERIC_READ` supports `DEPTH_STENCIL_READ | SHADER_RESOURCE | COPY_SOURCE`.
                (sync, acc, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ)
            } else {
                (sync, acc, D3D12_BARRIER_LAYOUT_GENERIC_READ)
            }
        }
        _ => (
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS_COMMON,
            D3D12_BARRIER_LAYOUT_COMMON,
        ),
    }
}

/// Maps an Enhanced Barrier `(LayoutAfter, AccessAfter)` pair to the closest
/// legacy `D3D12_RESOURCE_STATES` texture bitmask so `HostList::transition`
/// and `pool2_enhanced_discard_barrier` stay state-consistent with `+0x490`.
pub(crate) fn enhanced_layout_to_legacy_state(layout_after: u32, access_after: u32) -> u32 {
    const RENDER_TARGET: u32 = 0x4;
    const UNORDERED_ACCESS: u32 = 0x8;
    const DEPTH_WRITE: u32 = 0x10;
    const DEPTH_READ: u32 = 0x20;
    const ALL_SRV: u32 = 0x40 | 0x80;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    const RESOLVE_DEST: u32 = 0x1000;
    const RESOLVE_SOURCE: u32 = 0x2000;
    const SHADING_RATE: u32 = 0x100_0000;

    const ACCESS_RT: u32 = D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32;
    const ACCESS_UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    const ACCESS_DSW: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
    const ACCESS_DSR: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32;
    const ACCESS_SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const ACCESS_COPY_DEST: u32 = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
    const ACCESS_COPY_SOURCE: u32 = D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
    const ACCESS_RES_DEST: u32 = D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32;
    const ACCESS_RES_SOURCE: u32 = D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32;
    const ACCESS_VRS: u32 = D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32;
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;

    let from_access = |aa: u32| -> u32 {
        let a = aa & !ACCESS_NO_ACCESS;
        if (a & ACCESS_RT) != 0 {
            RENDER_TARGET
        } else if (a & ACCESS_DSW) != 0 {
            DEPTH_WRITE
        } else if (a & ACCESS_UAV) != 0 {
            UNORDERED_ACCESS
        } else if (a & ACCESS_COPY_DEST) != 0 {
            COPY_DEST
        } else if (a & ACCESS_RES_DEST) != 0 {
            RESOLVE_DEST
        } else if (a & ACCESS_RES_SOURCE) != 0 {
            RESOLVE_SOURCE
        } else {
            let mut ro = 0u32;
            if (a & ACCESS_DSR) != 0 {
                ro |= DEPTH_READ;
            }
            if (a & ACCESS_SRV) != 0 {
                ro |= ALL_SRV;
            }
            if (a & ACCESS_COPY_SOURCE) != 0 {
                ro |= COPY_SOURCE;
            }
            if (a & ACCESS_VRS) != 0 {
                ro |= SHADING_RATE;
            }
            ro
        }
    };

    let layout = D3D12_BARRIER_LAYOUT(layout_after as i32);
    match layout {
        D3D12_BARRIER_LAYOUT_RENDER_TARGET => RENDER_TARGET,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS => UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE => DEPTH_WRITE,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ => DEPTH_READ,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE => ALL_SRV,
        D3D12_BARRIER_LAYOUT_COPY_DEST
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST => COPY_DEST,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE => COPY_SOURCE,
        D3D12_BARRIER_LAYOUT_RESOLVE_DEST => RESOLVE_DEST,
        D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE => RESOLVE_SOURCE,
        D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE => SHADING_RATE,
        D3D12_BARRIER_LAYOUT_GENERIC_READ
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ => {
            let ro = from_access(access_after);
            if ro != 0 { ro } else { ALL_SRV }
        }
        D3D12_BARRIER_LAYOUT_COMMON
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON => from_access(access_after),
        _ => from_access(access_after),
    }
}

/// Validates a `D3D12_TEXTURE_BARRIER` against all 4 RX 6800 Enhanced Barrier
/// invariants + D3D12 `DISCARD` rules:
/// 1. `SYNC_ALL` is never OR'd with any other sync bit.
/// 2. `A_DSW` is never present in `AccessBefore` on `UNDEFINED`/acquire barriers.
/// 3. `NO_ACCESS <-> SYNC_NONE` pairing holds (except `LayoutBefore == UNDEFINED`,
///    where AMD RDNA2 allows `SyncBefore = ALL` or `NONE` with `AccessBefore = NO_ACCESS`).
/// 4. Every non-`ALL`/non-`NONE` sync bit supports >= 1 paired access bit,
///    exclusive write accesses are never combined with other access bits,
///    `DISCARD` requires `LayoutBefore == UNDEFINED`, and `LayoutAfter != UNDEFINED`.
pub(crate) fn validate_rx6800_enhanced_texture_barrier(
    b: &D3D12_TEXTURE_BARRIER,
) -> Result<(), &'static str> {
    const S_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const S_DRAW: u32 = D3D12_BARRIER_SYNC_DRAW.0 as u32;
    const S_VS: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
    const S_PS: u32 = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    const S_DS: u32 = D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32;
    const S_RT: u32 = D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32;
    const S_CS: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    const S_COPY: u32 = D3D12_BARRIER_SYNC_COPY.0 as u32;
    const S_RES: u32 = D3D12_BARRIER_SYNC_RESOLVE.0 as u32;
    const S_ALL_SH: u32 = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    const S_NON_PS: u32 = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
    const S_CLR_UAV: u32 = D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32;

    const A_RT: u32 = D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32;
    const A_UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    const A_DSW: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
    const A_DSR: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32;
    const A_SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const A_CP_D: u32 = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
    const A_CP_S: u32 = D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
    const A_RES_D: u32 = D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32;
    const A_RES_S: u32 = D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32;
    const A_VRS: u32 = D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32;
    const A_NONE: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    const A_EXCL_WRITE: u32 = A_RT | A_DSW | A_CP_D | A_RES_D;

    let sync_supports = |bit: u32| -> u32 {
        match bit {
            S_DRAW => A_RT | A_UAV | A_DSW | A_DSR | A_SRV | A_VRS,
            S_VS | S_NON_PS | S_CS | S_ALL_SH => A_SRV | A_UAV,
            S_PS => A_SRV | A_UAV | A_VRS,
            S_DS => A_DSW | A_DSR,
            S_RT => A_RT,
            S_COPY => A_CP_D | A_CP_S,
            S_RES => A_RES_D | A_RES_S,
            S_CLR_UAV => A_UAV,
            _ => 0,
        }
    };

    let sb = b.SyncBefore.0 as u32;
    let sa = b.SyncAfter.0 as u32;
    let ab = b.AccessBefore.0 as u32;
    let aa = b.AccessAfter.0 as u32;
    let lb = b.LayoutBefore;
    let la = b.LayoutAfter;

    // Rule 1: `SYNC_ALL` is never OR'd with any other sync bit.
    if (sb & S_ALL) != 0 && sb != S_ALL {
        return Err("SyncBefore ORs SYNC_ALL with other bits");
    }
    if (sa & S_ALL) != 0 && sa != S_ALL {
        return Err("SyncAfter ORs SYNC_ALL with other bits");
    }

    // Rule 2 & DISCARD preconditions.
    if b.Flags == D3D12_TEXTURE_BARRIER_FLAG_DISCARD && lb != D3D12_BARRIER_LAYOUT_UNDEFINED {
        return Err("DISCARD flag requires LayoutBefore == UNDEFINED");
    }
    if la == D3D12_BARRIER_LAYOUT_UNDEFINED {
        return Err("LayoutAfter must not be UNDEFINED");
    }
    if lb == D3D12_BARRIER_LAYOUT_UNDEFINED {
        if ab != A_NONE {
            return Err("LayoutBefore == UNDEFINED requires AccessBefore == NO_ACCESS");
        }
        if (ab & A_DSW) != 0 {
            return Err("A_DSW must not appear in AccessBefore");
        }
        if sb != S_ALL && sb != 0 {
            return Err("LayoutBefore == UNDEFINED requires SyncBefore == ALL or NONE on RX 6800");
        }
    } else {
        // Rule 3: strict NO_ACCESS <-> SYNC_NONE pairing outside UNDEFINED.
        if (ab == A_NONE) != (sb == 0) {
            return Err("Before: NO_ACCESS must pair strictly with SYNC_NONE");
        }
    }
    if (aa == A_NONE) != (sa == 0) {
        return Err("After: NO_ACCESS must pair strictly with SYNC_NONE");
    }

    // Rule 4: Sync/Access compatibility and exclusive write isolation.
    let check_pair = |s: u32, a: u32| -> Result<(), &'static str> {
        if s == 0 && a == A_NONE {
            return Ok(());
        }
        if (a & A_NONE) != 0 && a != A_NONE {
            return Err("NO_ACCESS combined with other access bits");
        }
        if a == 0 {
            // ACCESS_COMMON (0) requires SYNC_ALL.
            return if s == S_ALL {
                Ok(())
            } else {
                Err("ACCESS_COMMON paired with non-ALL sync")
            };
        }
        if (a & A_EXCL_WRITE) != 0 && a.count_ones() > 1 {
            return Err("exclusive write access combined with other access bits");
        }
        if s != S_ALL {
            let mut rem = s;
            let mut supported_union = 0u32;
            while rem != 0 {
                let bit = rem & rem.wrapping_neg();
                let sup = sync_supports(bit);
                if (sup & a) == 0 {
                    return Err("sync bit has no compatible access bit");
                }
                supported_union |= sup;
                rem ^= bit;
            }
            if (a & !supported_union) != 0 {
                return Err("access bit unsupported by paired sync mask");
            }
        }
        Ok(())
    };
    if lb != D3D12_BARRIER_LAYOUT_UNDEFINED {
        check_pair(sb, ab)?;
    }
    check_pair(sa, aa)?;
    if la == D3D12_BARRIER_LAYOUT_GENERIC_READ && (aa & A_DSR) != 0 {
        return Err("LAYOUT_GENERIC_READ forbids DEPTH_STENCIL_READ");
    }
    Ok(())
}

/// Builds a strictly RX 6800-legal `D3D12_TEXTURE_BARRIER` for a legacy state
/// transition `before -> after` on `texture` (`subresource = 0xffff_ffff` for
/// all subresources). Returns `None` when the transition is a pure read-only
/// no-op within the same layout (e.g. `PIXEL_SHADER_RESOURCE -> ALL_SRV`).
pub(crate) fn enhanced_texture_barrier(
    texture: &ID3D12Resource,
    before: u32,
    after: u32,
    subresource: u32,
) -> Option<D3D12_TEXTURE_BARRIER> {
    const WRITE_OR_COMMON_MASK: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
    let b = crate::host::texture_state(before);
    let a = crate::host::texture_state(after);
    if b == a {
        return None;
    }
    let (sb, ab, lb) = legacy_state_to_enhanced(b);
    let (sa, aa, la) = legacy_state_to_enhanced(a);
    // Pure read-to-read transition within the exact same Enhanced layout
    // (e.g. PS_SRV -> NON_PS_SRV|PS_SRV, both `LAYOUT_SHADER_RESOURCE`) needs
    // neither a layout change nor a cache flush.
    if lb == la
        && b != 0
        && a != 0
        && (b & WRITE_OR_COMMON_MASK) == 0
        && (a & WRITE_OR_COMMON_MASK) == 0
    {
        return None;
    }
    Some(D3D12_TEXTURE_BARRIER {
        SyncBefore: sb,
        SyncAfter: sa,
        AccessBefore: ab,
        AccessAfter: aa,
        LayoutBefore: lb,
        LayoutAfter: la,
        // SAFETY: borrowed pointer matching `crate::host::transition`; never released by barrier.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: subresource,
            NumMipLevels: 0,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 0,
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    })
}

/// Emits non-empty Enhanced barrier slices together in a single
/// `ID3D12GraphicsCommandList7::Barrier` call.
///
/// # Safety
/// `l7` must be an open command list and all borrowed resource pointers live.
unsafe fn emit_enhanced_groups(
    l7: &ID3D12GraphicsCommandList7,
    globals: &[D3D12_GLOBAL_BARRIER],
    textures: &[D3D12_TEXTURE_BARRIER],
    buffers: &[D3D12_BUFFER_BARRIER],
) {
    let mut groups = [D3D12_BARRIER_GROUP::default(); 3];
    let mut n = 0usize;
    if !globals.is_empty() {
        groups[n] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: globals.as_ptr(),
            },
        };
        n += 1;
    }
    if !textures.is_empty() {
        groups[n] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: textures.as_ptr(),
            },
        };
        n += 1;
    }
    if !buffers.is_empty() {
        groups[n] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buffers.as_ptr(),
            },
        };
        n += 1;
    }
    if n > 0 {
        // SAFETY: caller upholds open list7 and live borrowed resources.
        unsafe { l7.Barrier(&groups[..n]) };
    }
}

/// Converts a slice of legacy texture `D3D12_RESOURCE_BARRIER_TYPE_TRANSITION`
/// barriers into Enhanced `D3D12_TEXTURE_BARRIER`s and records them in one
/// `Barrier` call (used by `prelude` / `flight_prelude` when no legacy
/// aliasing barriers are present on the prelude command list).
///
/// # Safety
/// `l7` must be an open command list and all resources in `barriers` must be
/// live textures (no aliasing barriers mixed on the same CL).
pub(crate) unsafe fn emit_legacy_transitions_enhanced(
    l7: &ID3D12GraphicsCommandList7,
    barriers: &[D3D12_RESOURCE_BARRIER],
) {
    if barriers.is_empty() {
        return;
    }
    let mut tex = Vec::with_capacity(barriers.len());
    for b in barriers {
        if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            continue;
        }
        // SAFETY: `Type == TRANSITION`, so `Transition` union field is active.
        let tr = unsafe { &*b.Anonymous.Transition };
        if let Some(res) = tr.pResource.as_ref()
            && let Some(tb) = enhanced_texture_barrier(
                res,
                tr.StateBefore.0 as u32,
                tr.StateAfter.0 as u32,
                tr.Subresource,
            )
        {
            tex.push(tb);
        }
    }
    if !tex.is_empty() {
        // SAFETY: caller upholds open list7 and live resources.
        unsafe { emit_enhanced_groups(l7, &[], &tex, &[]) };
    }
}

/// Barriers held. Their resources are borrowed: the list's states hold the
/// textures (`HostList::transition`), and the title's barriers name what
/// the title keeps alive until the list has run.
struct Held {
    legacy: Vec<D3D12_RESOURCE_BARRIER>,
    global: Vec<D3D12_GLOBAL_BARRIER>,
    tex: Vec<D3D12_TEXTURE_BARRIER>,
    buf: Vec<D3D12_BUFFER_BARRIER>,
}

impl Held {
    fn new() -> Self {
        Self {
            legacy: Vec::new(),
            global: Vec::new(),
            tex: Vec::new(),
            buf: Vec::new(),
        }
    }

    fn has_enhanced(&self) -> bool {
        !self.global.is_empty() || !self.tex.is_empty() || !self.buf.is_empty()
    }

    fn is_empty(&self) -> bool {
        self.legacy.is_empty() && !self.has_enhanced()
    }
}

// SAFETY: borrowed interface pointers of free-threaded objects.
unsafe impl Send for Held {}

/// Since the last frame-rate line: barrier calls asked for while held, and
/// calls made of them.
pub(crate) static STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    list1: OnceLock<Option<ID3D12GraphicsCommandList1>>,
    list6: OnceLock<Option<ID3D12GraphicsCommandList6>>,
    list7: OnceLock<Option<ID3D12GraphicsCommandList7>>,
    any: AtomicBool,
    held: Mutex<Held>,
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        Self {
            list,
            list1: OnceLock::new(),
            list6: OnceLock::new(),
            list7: OnceLock::new(),
            any: AtomicBool::new(false),
            held: Mutex::new(Held::new()),
        }
    }

    /// Direct reference to the underlying command list WITHOUT flushing held
    /// barriers. Safe ONLY for pure non-executing state-setters (`OMSet*`,
    /// `RSSet*`, `IASet*`, `Set*Root*`, `SetPipelineState`, `SetDescriptorHeaps`);
    /// draws, dispatches, copies and clears must go through `Deref` to flush.
    #[inline]
    pub(crate) fn raw(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// Cached `ID3D12GraphicsCommandList1` WITHOUT flushing held barriers.
    /// Safe ONLY for pure non-executing state-setters such as `OMSetDepthBounds`.
    #[inline]
    pub(crate) fn raw1(&self) -> Option<&ID3D12GraphicsCommandList1> {
        self.list1.get_or_init(|| self.list.cast().ok()).as_ref()
    }

    /// Cached `ID3D12GraphicsCommandList7` WITHOUT flushing held barriers.
    #[inline]
    pub(crate) fn raw7(&self) -> Option<&ID3D12GraphicsCommandList7> {
        self.list7.get_or_init(|| self.list.cast().ok()).as_ref()
    }

    /// Cached `ID3D12GraphicsCommandList6`, flushing any held barriers first
    /// (for executing commands such as `DispatchMesh`).
    #[inline]
    pub(crate) fn list6(&self) -> Option<&ID3D12GraphicsCommandList6> {
        self.flush_barriers();
        self.list6.get_or_init(|| self.list.cast().ok()).as_ref()
    }

    /// Flushes any held legacy or Enhanced barriers onto the underlying list.
    #[inline]
    pub(crate) fn flush_barriers(&self) {
        if self.any.load(Relaxed) {
            self.flush();
        }
    }

    /// Centralized All-or-Nothing texture transition emitter for a `HostList`.
    /// When [`enhanced_tex_barriers`] is active and `ID3D12GraphicsCommandList7`
    /// is available, emits a stage-scoped `D3D12_TEXTURE_BARRIER` (batched with
    /// adjacent Enhanced texture/buffer/global barriers in one `l7.Barrier`
    /// call). Otherwise falls back strictly to legacy `ResourceBarrier`.
    ///
    /// # Safety
    /// Open command list and live `texture`.
    pub(crate) unsafe fn texture_transition(
        &self,
        texture: &ID3D12Resource,
        before: u32,
        after: u32,
    ) {
        if enhanced_tex_barriers() && self.raw7().is_some() {
            if let Some(tb) = enhanced_texture_barrier(
                texture,
                before,
                after,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            ) {
                // SAFETY: caller upholds open list and live texture.
                unsafe { self.enhanced_barriers(&[], &[tb], &[]) };
            }
            return;
        }
        if before == after {
            return;
        }
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(after as i32),
        );
        // SAFETY: caller upholds open list and live texture.
        unsafe { self.barriers(&[barrier]) };
    }

    /// Records Enhanced global, texture, and/or buffer barriers now, or holds
    /// them to coalesce into a single `ID3D12GraphicsCommandList7::Barrier`
    /// call at the next executing command.
    ///
    /// # Safety
    /// Open command list, valid Enhanced barriers, and live borrowed resources.
    pub(crate) unsafe fn enhanced_barriers(
        &self,
        globals: &[D3D12_GLOBAL_BARRIER],
        textures: &[D3D12_TEXTURE_BARRIER],
        buffers: &[D3D12_BUFFER_BARRIER],
    ) {
        if globals.is_empty() && textures.is_empty() && buffers.is_empty() {
            return;
        }
        let Some(l7) = self.raw7() else {
            return;
        };
        if !on() {
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: caller upholds open list7 and live resources.
            unsafe { emit_enhanced_groups(l7, globals, textures, buffers) };
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        // Preserve exact ordering if legacy barriers were queued earlier.
        if !held.legacy.is_empty() {
            // SAFETY: held legacy barriers on this open list.
            unsafe { self.list.ResourceBarrier(&held.legacy) };
            held.legacy.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        // D3D12 forbids two texture barriers on the same resource (or two
        // conflicting buffer barriers on the same buffer) in one `Barrier` call:
        // flush the held Enhanced batch first on any resource collision.
        let tex_collision = !textures.is_empty()
            && !held.tex.is_empty()
            && textures
                .iter()
                .filter_map(tex_named)
                .any(|r| held.tex.iter().filter_map(tex_named).any(|h| h == r));
        let buf_collision = !buffers.is_empty()
            && !held.buf.is_empty()
            && buffers
                .iter()
                .filter_map(buf_named)
                .any(|r| held.buf.iter().filter_map(buf_named).any(|h| h == r));
        if tex_collision || buf_collision {
            // SAFETY: open list7 and live held resources.
            unsafe { emit_enhanced_groups(l7, &held.global, &held.tex, &held.buf) };
            held.global.clear();
            held.tex.clear();
            held.buf.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        for &gb in globals {
            if !held.global.iter().any(|h| {
                h.SyncBefore == gb.SyncBefore
                    && h.SyncAfter == gb.SyncAfter
                    && h.AccessBefore == gb.AccessBefore
                    && h.AccessAfter == gb.AccessAfter
            }) {
                held.global.push(gb);
            }
        }
        // SAFETY: plain bitwise copy of borrowed `ManuallyDrop` descriptions.
        for tb in textures {
            held.tex.push(unsafe { std::ptr::read(tb) });
        }
        for bb in buffers {
            held.buf.push(unsafe { std::ptr::read(bb) });
        }
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(true, Relaxed);
    }

    /// Convenience wrapper for queuing Enhanced global barriers.
    ///
    /// # Safety
    /// Open command list and strictly RX 6800-legal global barriers.
    pub(crate) unsafe fn enhanced_global_barriers(&self, globals: &[D3D12_GLOBAL_BARRIER]) {
        // SAFETY: forwarded to `enhanced_barriers`.
        unsafe { self.enhanced_barriers(globals, &[], &[]) };
    }

    /// Convenience wrapper for queuing Enhanced texture barriers.
    ///
    /// # Safety
    /// Open command list and live borrowed textures.
    pub(crate) unsafe fn enhanced_texture_barriers(&self, textures: &[D3D12_TEXTURE_BARRIER]) {
        // SAFETY: forwarded to `enhanced_barriers`.
        unsafe { self.enhanced_barriers(&[], textures, &[]) };
    }

    /// Records a spec-compliant RX 6800 Enhanced `DISCARD` texture barrier
    /// (`SyncBefore = ALL`, `AccessBefore = NO_ACCESS`, `LayoutBefore = UNDEFINED`,
    /// `Flags = D3D12_TEXTURE_BARRIER_FLAG_DISCARD`) for a Pool-2 aliased texture.
    ///
    /// Flushes any previously held barriers first so two overlapping Pool-2
    /// placed textures never share a single `ID3D12GraphicsCommandList7::Barrier`
    /// batch. Returns `true` iff `ID3D12GraphicsCommandList7` + Enhanced Barriers
    /// were available and the barrier was recorded/queued.
    ///
    /// # Safety
    /// Open command list and live `texture` held past execution (e.g. in `HostList::states`).
    pub(crate) unsafe fn pool2_enhanced_discard(
        &self,
        texture: &ID3D12Resource,
        after_state: u32,
    ) -> bool {
        if !crate::host::enhanced_barriers() || self.raw7().is_none() {
            return false;
        }
        // SAFETY: caller upholds live texture lifetime past execution.
        let tb = unsafe { crate::resource::pool2_enhanced_discard_barrier(texture, after_state) };
        debug_assert!(
            validate_rx6800_enhanced_texture_barrier(&tb).is_ok(),
            "pool2_enhanced_discard_barrier violated RX 6800 invariant: {:?}",
            validate_rx6800_enhanced_texture_barrier(&tb)
        );
        if self.any.load(Relaxed) {
            self.flush();
        }
        // SAFETY: open list7 and live borrowed texture.
        unsafe { self.enhanced_texture_barriers(&[tb]) };
        true
    }

    /// Convenience wrapper for queuing Enhanced buffer barriers.
    ///
    /// # Safety
    /// Open command list and live borrowed buffers.
    pub(crate) unsafe fn enhanced_buffer_barriers(&self, buffers: &[D3D12_BUFFER_BARRIER]) {
        // SAFETY: forwarded to `enhanced_barriers`.
        unsafe { self.enhanced_barriers(&[], &[], buffers) };
    }

    /// Records legacy `barriers` now, or holds them for the next use of the list.
    ///
    /// # Safety
    /// As `ResourceBarrier`'s: an open list, live resources.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        if !on() {
            // (What was held while it was on goes first.)
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: the caller's.
            unsafe { self.list.ResourceBarrier(barriers) };
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if held.has_enhanced() {
            if let Some(l7) = self.raw7() {
                // SAFETY: open list7 and live held resources.
                unsafe { emit_enhanced_groups(l7, &held.global, &held.tex, &held.buf) };
                STATS[1].fetch_add(1, Relaxed);
            }
            held.global.clear();
            held.tex.clear();
            held.buf.clear();
        }
        // A resource whose state changes again: what is held goes first, so
        // that no call holds two changes of one resource.
        if barriers.iter().filter_map(named).any(|r| held.legacy.iter().filter_map(named).any(|h| h == r)) {
            // SAFETY: as in `flush`.
            unsafe { self.list.ResourceBarrier(&held.legacy) };
            held.legacy.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        let mut has_global_uav = held.legacy.iter().any(is_global_uav);
        // SAFETY: a plain copy of the descriptions; nothing is released
        // through them (their pointers are borrowed, `ManuallyDrop`).
        for b in barriers {
            if is_global_uav(b) {
                if has_global_uav {
                    continue;
                }
                has_global_uav = true;
            }
            held.legacy.push(unsafe { std::ptr::read(b) });
        }
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(true, Relaxed);
    }

    /// What is held goes to the list, in one call per barrier API.
    fn flush(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        if held.is_empty() {
            return;
        }
        if !held.legacy.is_empty() {
            // SAFETY: the barriers were asked for on this open list, in order;
            // their resources are alive (`Held`).
            unsafe { self.list.ResourceBarrier(&held.legacy) };
            held.legacy.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        if held.has_enhanced() {
            if let Some(l7) = self.raw7() {
                // SAFETY: open list7 and live held resources.
                unsafe { emit_enhanced_groups(l7, &held.global, &held.tex, &held.buf) };
                STATS[1].fetch_add(1, Relaxed);
            }
            held.global.clear();
            held.tex.clear();
            held.buf.clear();
        }
    }
}

/// True when `b` is a global (NULL-resource) UAV barrier.
fn is_global_uav(b: &D3D12_RESOURCE_BARRIER) -> bool {
    // SAFETY: `UAV` union field is valid when `Type == UAV`.
    b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV
        && unsafe { b.Anonymous.UAV.pResource.is_none() }
}

/// The resource a legacy state change or aliasing names (its interface pointer).
fn named(b: &D3D12_RESOURCE_BARRIER) -> Option<usize> {
    // SAFETY: the union's member is the one `Type` says; a pointer read.
    unsafe {
        let p: Option<&ID3D12Resource> = match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => b.Anonymous.Transition.pResource.as_ref(),
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => b.Anonymous.Aliasing.pResourceAfter.as_ref(),
            _ => None,
        };
        p.map(|r| windows::core::Interface::as_raw(r) as usize)
    }
}

/// The texture named by an Enhanced texture barrier (its interface pointer).
fn tex_named(b: &D3D12_TEXTURE_BARRIER) -> Option<usize> {
    b.pResource.as_ref().map(|r| r.as_raw() as usize)
}

/// The buffer named by an Enhanced buffer barrier (its interface pointer).
fn buf_named(b: &D3D12_BUFFER_BARRIER) -> Option<usize> {
    b.pResource.as_ref().map(|r| r.as_raw() as usize)
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    /// The list, with what is held recorded first.
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        &self.list
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if asked > 0.0 {
        tracing::info!(
            "barrier calls per frame (VICTORY_JOIN_BARRIERS): {asked:.0} asked for, {made:.0} made of them"
        );
    }
}
