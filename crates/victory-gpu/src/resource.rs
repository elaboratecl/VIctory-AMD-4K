//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// Width, height, format and levels (`crate::texstore`).
    pub(crate) fn shape(&self) -> [u32; 4] {
        [self.width as u32, self.height, self.format, u32::from(self.mip_levels)]
    }

    /// The texture of this one's levels from `base` on.
    #[allow(clippy::wrong_self_convention)]
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        // D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE (verified via Scarlett xg_xs.dll: 0x10a)
        2 => Swizzle::SW_64KB_D,
        // D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE
        3 => Swizzle::SW_64KB_S,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether `this` is a non-buffer texture eligible for a colour twin.
#[cfg(windows)]
#[inline]
fn may_have_twin(this: This) -> bool {
    const DEPTH_AND_UNORDERED: u32 = 6;
    let r = resource(this);
    r.desc.dimension != BUFFER && r.desc.flags & DEPTH_AND_UNORDERED == DEPTH_AND_UNORDERED
}

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() || !may_have_twin(this) {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() || !may_have_twin(this) {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() || !may_have_twin(this) {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// Shared scratch buffers for depth-stencil twin copies, one per power-of-two
/// size class (upstream #2162): avoids allocating a dedicated VRAM copy buffer
/// for each of the 35+ depth twins. Safe because every twin copy starts in
/// `COMMON` and returns the buffer to `COMMON` on the single direct queue.
#[cfg(windows)]
fn shared_twin_scratch(
    host: &crate::host::Host,
    size: u64,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    struct Pool(Vec<(u64, ID3D12Resource)>);
    // SAFETY: D3D12 resources are free-threaded.
    unsafe impl Send for Pool {}
    static SCRATCH: std::sync::Mutex<Pool> = std::sync::Mutex::new(Pool(Vec::new()));
    let class = size.max(1 << 16).next_power_of_two();
    let mut pool = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, buffer)) = pool.0.iter().find(|(c, _)| *c == class) {
        return Some(buffer.clone());
    }
    let buffer = host.uav_buffer(class)?;
    crate::host::name(&buffer, || format!("depth twin shared scratch {class:#x}"));
    pool.0.push((class, buffer.clone()));
    Some(buffer)
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    if let Err(e) =
        crate::host::resident(&host.device, &texture).and_then(|()| crate::host::mapped(&host.device))
    {
        tracing::warn!(error = %e, desc = ?d, "depth twin not resident");
    }
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = shared_twin_scratch(host, bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            if let Err(e) = crate::host::resident(&host.device, &texture)
                .and_then(|()| crate::host::mapped(&host.device))
            {
                tracing::warn!(error = %e, desc = ?d, "depth plane twin not resident");
            }
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed unless `ALLOW_DISPLAY`
    /// (swapchain back buffers stay demand-zero until GPU/CPU touched).
    fn for_resource(
        info: AllocationInfo,
        heap_kind: u32,
        heap_flags: u32,
        resource_flags: u32,
    ) -> Result<Memory, HRESULT> {
        const HEAP_ALLOW_DISPLAY: u32 = 0x8;
        const RESOURCE_ALLOW_DISPLAY: u32 = 0x20;
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        let allow_display = (heap_flags & HEAP_ALLOW_DISPLAY) != 0
            || (resource_flags & RESOURCE_ALLOW_DISPLAY) != 0;
        if !allow_display {
            // SAFETY: the allocator handed out `size` bytes.
            unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// Made whole from the store (`crate::texstore`): its levels below the
    /// first one title memory holds, until a list copies them; then how
    /// many levels the copy put in (its views show them).
    pub(crate) prefill: std::sync::Mutex<Option<(u32, std::sync::Arc<Vec<u8>>)>>,
    pub(crate) prefilled: std::sync::atomic::AtomicU32,
    /// The texture's flags, format, and mip count (asked once: the runtime takes
    /// ~100 ns per `GetDesc()` COM call, and every texture of every draw asks).
    flags: u32,
    desc_format: i32,
    desc_mips: u16,
    /// Whether this resource was placed from a `crate::pool` heap block
    /// (aliasing barriers are only legal on placed resources, never committed/reserved).
    pub(crate) pooled: bool,
    /// Whether this resource was placed inside the Pool-2 (`GpuTransientPool`)
    /// aliased `DEFAULT` heap (`CreatePlacedResource` at its physical section offset).
    pub(crate) pool2_aliased: bool,
    /// Logical PC allocation size (`GetResourceAllocationInfo`) for a Pool-2
    /// aliased texture; `bytes` stays 0 so `HOST_TEXTURES[1]` never double-counts
    /// overlapping aliased textures while `POOL2_LIVE_LOGICAL_BYTES` tracks savings.
    pool2_logical_bytes: u64,
    /// Physical byte offset inside `pool2_heap` for a Pool-2 aliased texture.
    pool2_phys_offset: u64,
    /// Pending `DiscardResource` flag when a Pool-2 aliased texture was acquired
    /// in a read-only/`COMMON` state and has not yet entered a writable state.
    pool2_needs_discard: std::sync::atomic::AtomicBool,
    /// Parent Pool-2 `ID3D12Heap` kept alive past `self.texture` (Rust drops fields
    /// in declaration order, so `ID3D12Resource` always drops before its `ID3D12Heap`).
    pool2_heap: Option<std::sync::Arc<Pool2Heap>>,
    /// Timestamp (`crate::host::now_ms`) and submission count (`submissions().0`)
    /// when this host copy was created (used by `ahead.rs` freshness & fence checks
    /// for reserved Tier-2 tiled textures that do not live in `pool.rs`).
    made_at: u64,
    made_sub: u64,
}

/// What a host copy was filled with last: the first level of it and the
/// hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    /// `RwLock` so concurrent `victory-list` threads reading shared G-buffer,
    /// shadow, and LUT textures never serialize on an exclusive mutex.
    made: std::sync::RwLock<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// How many largest levels its host copy is made without, for want of
    /// room ([`reduce_levels`]; 0: all of them).
    reduced: std::sync::atomic::AtomicU32,
    /// Texture pool 64 MiB block index holding this resource's current host
    /// copy (`u32::MAX` when unpooled or evicted). Lock-free mirror for
    /// sparse-block eviction prioritization in [`let_go_idle`].
    pool_block: std::sync::atomic::AtomicU32,
    /// Lock-free mirror of Pool-2 aliasing status for O(1) acquire-barrier
    /// checks in `list/thin.rs`: `0` = not yet realized (candidate in
    /// `GpuTransientPool`), `1` = not Pool-2 aliased, `2` = live Pool-2 aliased.
    pool2_state: std::sync::atomic::AtomicU8,
    /// Last `now_ms()` when `texture::content_stale` confirmed this texture's
    /// title bytes were still intact, so sweeps skip re-hashing live permanent
    /// textures for 25 s instead of starving newer streaming textures.
    checked_at: std::sync::atomic::AtomicU64,
}

#[cfg(windows)]
const POOL2_STATE_UNKNOWN: u8 = 0;
#[cfg(windows)]
const POOL2_STATE_NOT_ALIASED: u8 = 1;
#[cfg(windows)]
const POOL2_STATE_ALIASED: u8 = 2;

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0"))
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The share of the card's local VRAM budget in use, in percent (cached for
/// a tenth of a second via [`crate::host::now_ms`]).
#[cfg(windows)]
fn video_memory_percent() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 8 == tenth {
        return last & 0xff;
    }
    let pct = crate::host::host()
        .and_then(|h| h.video_memory())
        .and_then(|[budget, used, ..]| (budget > 0).then(|| ((u128::from(used) * 100) / u128::from(budget)).min(255) as u64))
        .unwrap_or(0);
    LAST.store((tenth << 8) | pct, Relaxed);
    pct
}

/// How many of a streamed placed 2D texture's largest mips to skip so no side
/// passes `VICTORY_TEXTURE_MAX` (0: uncapped; unset: 1024, then 512 from 95 %
/// of the VRAM budget and 256 from 98 %, after `VIctory-vitesse` 7ada43b6).
/// Keeps cards from overshooting 100 % VRAM without downscaling textures in
/// the 90-94 % operating range.
#[cfg(windows)]
fn over_cap_for(desc: &ResourceDesc, max: u64) -> u32 {
    if max == 0 {
        return 0;
    }
    let mut skip = 0u32;
    while (desc.width >> skip) > max || (u64::from(desc.height) >> skip) > max {
        if skip + 1 >= u32::from(desc.mip_levels) {
            break;
        }
        skip += 1;
    }
    skip
}

#[cfg(windows)]
fn over_cap(desc: &ResourceDesc) -> u32 {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let set = *SET.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    if set == Some(0) {
        return 0;
    }
    let max = set.unwrap_or_else(|| match video_memory_percent() {
        0..95 => 1024,
        95..98 => 512,
        _ => 256,
    });
    over_cap_for(desc, max)
}

/// Effective minimum mip level for placed 2D texture `this` requested from
/// `first`, preserving `VICTORY_TEXTURE_MAX` (`over_cap`) and
/// `VICTORY_PRESSURE_LEVELS` (`r.host.reduced`) cleanly for both `held_only()`
/// and Tier-2 tiled textures.
#[cfg(windows)]
pub(crate) fn effective_min_mip(this: This, first: u32) -> u32 {
    if this.is_null() {
        return first;
    }
    let r = resource(this);
    let max_mip = u32::from(r.desc.mip_levels).saturating_sub(1);
    let reduced = r.host.reduced.load(std::sync::atomic::Ordering::Relaxed);
    first.saturating_add(reduced).max(over_cap(&r.desc)).min(max_mip)
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`], [`over_cap`];
/// block-compressed formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    let first = first.max(over_cap(desc));
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

#[cfg(windows)]
thread_local! {
    /// [`placed_bytes_from`]'s answers, by description without its filler
    /// and first level. Never trimmed: bounded by the distinct descriptions
    /// without filler a thread asks about (a title has a few thousand), times
    /// the first levels its callers pass (`first_mip`: at most 16).
    static PLACED_SIZES: std::cell::RefCell<std::collections::HashMap<([u32; 14], u32), Option<u64>>> =
        std::cell::RefCell::default();
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // The size is a function of the description's fields alone, never of
    // its filler words, so they are left out of the key.
    let desc = &without_filler(desc);
    let first = if held_only() { first } else { 0 };
    PLACED_SIZES.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            if first == 0 {
                return Some(whole);
            }
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// The larger levels of placed texture `r`, first viewed from level
/// `first`, if the store has them (`crate::texstore`): the level the title's
/// memory is read from, and the levels below it as the host lays them out.
#[cfg(windows)]
fn stored_levels(r: &Resource, first: u32) -> Option<(u32, std::sync::Arc<Vec<u8>>)> {
    if !crate::texstore::on() || r.desc.depth_or_array_size != 1 || r.desc.sample_count > 1 {
        return None;
    }
    let t = texture_layout(&r.desc).filter(|t| t.planes.len() == 1)?;
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return None;
    }
    let level = read_from(layout, first);
    let len = crate::texstore::key_levels(layout, u32::from(r.desc.mip_levels))
        .into_iter()
        .find(|&(k, _)| k == level)?
        .1 as usize;
    let mut smaller = vec![0u8; len];
    if crate::host::read_there(r.data().cast_const(), &mut smaller) != len {
        return None;
    }
    crate::texstore::find(r.desc.shape(), level, &smaller).map(|bytes| (level, bytes))
}

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    if r.desc.mip_levels > 1 {
        crate::texlate::viewed(this as usize, first);
    }
    let mut made = r.host.made.write().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    // Tier-2 tiled textures promote and demote mips in place without
    // reallocating the reserved resource: update `wanted` and lift any
    // `VICTORY_PRESSURE_LEVELS` reduction once VRAM room returns.
    if host.tiled.is_some() {
        r.host.wanted.fetch_min(first, Relaxed);
        if r.host.reduced.load(Relaxed) > 0 {
            if LAST_ROOM.load(Relaxed) {
                r.host.reduced.store(0, Relaxed);
                REDUCED_COUNTS[1].fetch_add(1, Relaxed);
            } else {
                REDUCED_COUNTS[2].fetch_add(1, Relaxed);
            }
        }
        return;
    }
    if host.base == 0 || host.base <= base_level(&r.desc, first) {
        return;
    }
    // A copy made without its largest levels for want of room
    // ([`reduce_levels`]) gets them back only once the card has room: until
    // then it stays blurry rather than going back to waiting (black).
    if r.host.reduced.load(Relaxed) > 0 {
        if !LAST_ROOM.load(Relaxed) {
            REDUCED_COUNTS[2].fetch_add(1, Relaxed);
            return;
        }
        r.host.reduced.store(0, Relaxed);
        REDUCED_COUNTS[1].fetch_add(1, Relaxed);
    } else if !LAST_ROOM.load(Relaxed) {
        // Never tear down an already-uploaded mip copy when the card has no
        // room for the larger replacement (avoids `refused_no_room` / black
        // slot cascades and orphaned `REPLACED` copies).
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        r.host.used.store(0, Relaxed);
        r.host.pool_block.store(u32::MAX, Relaxed);
        if r.host.pool2_state.load(Relaxed) == POOL2_STATE_ALIASED {
            r.host.pool2_state.store(POOL2_STATE_UNKNOWN, Relaxed);
        }
        RESOURCE_EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        crate::descriptor::host::bump_texture_view_epoch();
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures indexed by their title virtual address so `note_unmapped_range`
/// can evict unmapped VRAM copies in O(log N + K) instead of polling 50k+ textures.
#[cfg(windows)]
static PLACED_BY_ADDR: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Bounded queue of `(start, end)` title address ranges recently unmapped,
/// remapped, freed, or overwritten by a newer texture upload, drained by
/// `let_go_idle` to immediately reclaim dead VRAM texture copies.
#[cfg(windows)]
static UNMAPPED_RANGES: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Placed `Resource` pointers whose descriptor slots were just unpinned in the
/// previous sweep `(resource_ptr, retry_count)` so the next sweep evicts them
/// immediately once the GPU fence drops `HostHeap::kept`'s retired COM ref
/// (retrying up to 3 sweeps if the fence is still in flight).
#[cfg(windows)]
static UNPINNED_PENDING: std::sync::Mutex<Vec<(usize, u8)>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
pub(crate) fn note_unmapped_range(at: usize, len: usize) {
    if at == 0 || len == 0 {
        return;
    }
    maybe_retire_pool2_heap(at, len);
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    let mut q = UNMAPPED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() < 4096 {
        q.push((start, end));
    }
}

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(windows)]
static TARGETS_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(windows)]
const ALIAS_CACHE_SLOTS: usize = 1024;

#[cfg(windows)]
thread_local! {
    /// Lock-free negative `alias_of` cache: `(placed_resource, targets_changed_gen)` -> known `None`.
    static ALIAS_NONE_CACHE: std::cell::RefCell<Vec<(usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(windows)]
#[inline]
fn alias_cached_none(this: usize) -> bool {
    let changed = TARGETS_CHANGED.load(std::sync::atomic::Ordering::SeqCst);
    ALIAS_NONE_CACHE.with(|c| {
        let c = c.borrow();
        c.get((this >> 4) & (ALIAS_CACHE_SLOTS - 1))
            .is_some_and(|&(t, g)| t == this && g == changed)
    })
}

#[cfg(windows)]
#[inline]
fn alias_cache_none(this: usize, changed: u64) {
    ALIAS_NONE_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.is_empty() {
            c.resize(ALIAS_CACHE_SLOTS, (0, 0));
        }
        c[(this >> 4) & (ALIAS_CACHE_SLOTS - 1)] = (this, changed);
    });
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    if alias_cached_none(this as usize) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let changed = TARGETS_CHANGED.load(std::sync::atomic::Ordering::SeqCst);
    let Some(&other_addr) = targets.get(&(r.data() as u64)) else {
        alias_cache_none(this as usize, changed);
        return None;
    };
    let other = other_addr as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    if !same {
        alias_cache_none(this as usize, changed);
    }
    same.then_some(other)
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.read().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
static RESOURCE_EVICT_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(windows)]
const HOSTED_TLS_SLOTS: usize = 256;

#[cfg(windows)]
struct HostedTlsCache {
    epoch: u64,
    entries: [(usize, Option<std::sync::Arc<HostTexture>>); HOSTED_TLS_SLOTS],
}

#[cfg(windows)]
impl HostedTlsCache {
    const fn new() -> Self {
        Self {
            epoch: 0,
            entries: [const { (0, None) }; HOSTED_TLS_SLOTS],
        }
    }

    #[inline]
    fn slot(addr: usize) -> usize {
        ((addr >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize
    }

    fn clear(&mut self, epoch: u64) {
        self.epoch = epoch;
        for entry in &mut self.entries {
            if entry.0 != 0 {
                entry.0 = 0;
                entry.1 = None;
            }
        }
    }
}

#[cfg(windows)]
thread_local! {
    static HOSTED_TLS: std::cell::RefCell<HostedTlsCache> = const { std::cell::RefCell::new(HostedTlsCache::new()) };
}

/// Drops strong TLS `Arc<HostTexture>` references held by a translating worker
/// thread before it parks so idle texture sweeps see accurate `strong_count`.
#[cfg(windows)]
pub(crate) fn let_go_hosted_tls() {
    let cur = RESOURCE_EVICT_GEN.load(std::sync::atomic::Ordering::Acquire);
    HOSTED_TLS.with(|c| c.borrow_mut().clear(cur));
}

#[cfg(windows)]
#[inline]
fn hosted_tls_put(this: This, copy: &std::sync::Arc<HostTexture>) {
    if !crate::list::thin::translating() {
        return;
    }
    let cur = RESOURCE_EVICT_GEN.load(std::sync::atomic::Ordering::Acquire);
    let addr = this as usize;
    let slot = HostedTlsCache::slot(addr);
    HOSTED_TLS.with(|c| {
        let mut c = c.borrow_mut();
        if c.epoch != cur {
            c.clear(cur);
        }
        c.entries[slot] = (addr, Some(copy.clone()));
    });
}

#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    // Lock-shared fast path: 99.9%+ of calls hit an already-made texture and
    // run concurrently across all 6-8 translating threads without contending on
    // an exclusive mutex.
    {
        let made = r.host.made.read().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = made.as_ref() {
            let now = crate::host::moment();
            if r.host.used.load(Relaxed) != now {
                r.host.used.store(now, Relaxed);
            }
            hosted_tls_put(this, &existing.0);
            return Some(existing.clone());
        }
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
    }
    let mut made = r.host.made.write().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Tier-2 tiled texture pool (`crate::tiles`): placed 2D non-RT/non-DS/
        // non-UAV single-layer read-only textures of `floor()` bytes or more
        // (default 256 KiB) are made reserved and backed in 64 KiB tiles,
        // eliminating `pool_tex` external fragmentation and mip-promotion
        // realloc churn. Smaller (`<256 KiB`), non-2D, array/3D, RT/DS/UAV,
        // aliased, or XOR textures stay on `held_only()` + `pool.rs`.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        let tiled_shape = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels >= 1
            && r.desc.mip_levels <= 16
            && r.desc.sample_count <= 1;
        if tiled_shape
            && r.host.placed.load(Relaxed)
            && alias_of(this).is_none()
            && crate::tiles::wanted()
        {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            // What the upload can read: a single-plane console layout, no XOR
            // mode (`crate::texture` `staging`).
            let readable = texture_layout(&r.desc)
                .is_some_and(|t| t.planes.len() == 1 && !t.planes[0].layout.desc.swizzle.xor());
            let reserved = if readable && bytes >= crate::tiles::floor() {
                host_texture_as(0, &r.desc, r.host.state, clear, true).map(|(t, _, _)| t)
            } else {
                None
            };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        let mut prefill = None;
        if texture.is_none() && shape_fits && r.host.placed.load(Relaxed) && held_only() && alias_of(this).is_none() {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            let first = if first == u32::MAX { 0 } else { first };
            base = base_level(&r.desc, first.saturating_add(r.host.reduced.load(Relaxed)));
            // The store has its larger levels: made whole at once.
            if over_cap(&r.desc) == 0
                && base > 0
                && tiled.is_none()
                && let Some(found) = stored_levels(r, first)
            {
                base = 0;
                prefill = Some(found);
            }
        }
        let (texture, pool_block, pool2_placed) = match texture {
            Some(texture) => (Some(texture), None, None),
            None => match host_texture_for(r.data() as usize, &r.desc.from_level(base), r.host.state, clear) {
                Some((texture, pool_block, pool2_placed)) => (Some(texture), pool_block, pool2_placed),
                None => (None, None, None),
            },
        };
        let Some(texture) = texture else {
            // Only permanently mark `refused` when the GPU genuinely rejected
            // the format/description under healthy VRAM/commit headroom; never
            // permanently kill a texture on a transient memory/OOM dip.
            let transient = crate::residency::upload_refused()
                || crate::host::emergency_pressure()
                || !room_lately()
                || crate::host::host()
                    .and_then(|h| h.video_memory())
                    .is_some_and(|[budget, used, ..]| budget > 0 && used >= budget / 100 * 90);
            if !transient {
                r.host.refused.store(true, Relaxed);
            }
            return None;
        };
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match (tiled, pool2_placed) {
            (Some(tiled), _) => HostTexture::new_tiled(texture, state, tiled),
            (None, Some((pool2_heap, phys_offset, logical_bytes))) => {
                HostTexture::new_pool2(texture, state, pool2_heap, phys_offset, logical_bytes)
            }
            (None, None) => HostTexture::new(texture, state),
        };
        host.pooled = pool_block.is_some() || host.pool2_aliased;
        host.base = base;
        *host.prefill.get_mut().unwrap_or_else(|e| e.into_inner()) = prefill;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        r.host.pool_block.store(pool_block.unwrap_or(u32::MAX), Relaxed);
        r.host.pool2_state.store(
            if host.pool2_aliased {
                POOL2_STATE_ALIASED
            } else {
                POOL2_STATE_NOT_ALIASED
            },
            Relaxed,
        );
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4Ã¢â‚¬â€œ6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    let room = room_now(memory);
    // (For copies made without their largest levels: `want_level`.)
    LAST_ROOM.store(room, std::sync::atomic::Ordering::Relaxed);
    room
}

/// How many of a texture's largest levels a first upload may leave out when
/// the card has no room for it whole (`VICTORY_PRESSURE_LEVELS`, 2 by
/// default, 0 to 4; 0: none, waits black as before). Blurry instead of
/// black; the levels come back once the card has room ([`want_level`]).
/// (Ported from VIctory-NVIDIA 873d00c, PR #1759.)
#[cfg(windows)]
pub(crate) fn pressure_levels() -> u32 {
    static LEVELS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEVELS.get_or_init(|| {
        std::env::var("VICTORY_PRESSURE_LEVELS").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(2).min(4)
    })
}

/// Whether the card had room for new textures when last asked.
#[cfg(windows)]
static LAST_ROOM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Since start: first uploads made without their largest levels, copies
/// given their levels back with room, asks for levels while still no room.
#[cfg(windows)]
pub(crate) static REDUCED_COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The texture placed at `address` with description `desc` is to be made
/// without its `levels` largest levels (the card has no room for it whole).
#[cfg(windows)]
pub(crate) fn reduce_levels(address: u64, desc: &[u32; 14], levels: u32) {
    let Some(this) = texture_at(address, desc) else { return };
    resource(this).host.reduced.store(levels, std::sync::atomic::Ordering::Relaxed);
    REDUCED_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(windows)]
fn room_now(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => {
            let pool_free = crate::pool::texture_room().saturating_add(crate::tiles::free_room());
            // Once VRAM crosses 93% of budget, `pool::texture` stops creating
            // new 64 MiB heaps (reuse-only mode) and `host_texture_as` refuses
            // committed fallbacks for filled textures. Allow admission whenever
            // the pool already holds >=128 MiB of pre-allocated free space so
            // bindless textures keep reusing existing blocks instead of
            // deadlocking into `null_no_room` / `refused_no_room` with 0 new VRAM.
            let reuse_only = budget > 0 && used >= budget / 100 * 93;
            if pool_free >= (128 << 20)
                && !crate::host::emergency_pressure()
                && (reuse_only || (pool_free >= (256 << 20) && targets_room_kept() == 0))
            {
                return true;
            }
            // While the PC's memory is short, windows of title memory come
            // first: textures stop three points earlier, so the card keeps
            // room for them (`crate::shadow::ram_tight`).
            let percent = if crate::shadow::ram_tight() { room_percent().saturating_sub(3) } else { room_percent() };
            used < budget / 100 * 93
                && used.saturating_sub(pool_free)
                    + crate::shadow::card_room_kept()
                    + targets_room_kept()
                    < budget / 100 * percent
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .unwrap_or_else(|| crate::residency::vram_policy().targets_room_mb)
            .min(8192)
            << 20
    });
    // Every host texture's bytes less those of the copies the title fills,
    // plus the single live Pool-2 aliased heap (whose placed textures have
    // `bytes == 0` so aliased RTs are never double-counted).
    let targets = HOST_TEXTURES[1]
        .load(Relaxed)
        .saturating_sub(KINDS[1].load(Relaxed))
        .saturating_add(POOL2_LIVE_HEAP_BYTES.load(Relaxed));
    most.saturating_sub(targets)
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
#[cfg(windows)]
fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_TEXTURE_ROOM_PERCENT")
            .map_or_else(|| crate::residency::vram_policy().texture_room_percent, |percent| percent.clamp(50, 97))
    })
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = placed_shard(address).read().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.read().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.live_bytes(), memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.read().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
/// For the card census: host copies of textures the title fills, bytes in
/// all, and bytes not used in 10 and 60 s.
pub(crate) fn idle_census() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    log_pool2_census();
    let mut out = [0u64; 3];
    for &at in textures().iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let used = r.host.used.load(Relaxed);
        let Ok(made) = r.host.made.try_read() else { continue };
        let Some((host, _)) = made.as_ref() else { continue };
        if !host.filled {
            continue;
        }
        let b = host.live_bytes();
        out[0] += b;
        if used == 0 || crate::host::long_ago(used, 10_000, 300) {
            out[1] += b;
        }
        if used == 0 || crate::host::long_ago(used, 60_000, 1800) {
            out[2] += b;
        }
    }
    out
}

/// How long a placed texture whose title memory is gone is kept unused.
const STALE_MS: u64 = 5_000;
/// The most such textures whose memory is asked about per sweep (one
/// `VirtualQuery` each); kept bounded so `victory-sweep` never stalls on VAD locks.
const STALE_CHECKS: usize = 256;
/// Since the start: placed textures let go because their title memory went,
/// and their bytes.
pub(crate) static STALE_GONE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    log_pool2_census();
    const IDLE_FRAMES: u64 = 4;
    const MAX_SWEEP_MS: u128 = 25;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    let began = std::time::Instant::now();
    let now_sweep = crate::host::now_ms();
    // Expire rested tile runs and return empty 64 MiB tile heaps to WDDM.
    crate::tiles::reclaim();
    let mut to_unpin: std::collections::HashSet<usize, std::hash::BuildHasherDefault<crate::host::AddressHash>> =
        Default::default();
    let mut next_pending: Vec<(usize, u8)> = Vec::new();
    // Fast follow-up: immediately evict ghost textures whose descriptor slots
    // were unpinned on the previous sweep once their retired COM refs drop.
    let prev_pending: Vec<(usize, u8)> = {
        let mut p = UNPINNED_PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if p.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut *p)
        }
    };
    if !prev_pending.is_empty() {
        let mut pend_retire = Vec::new();
        let mut pend_went = 0u64;
        let mut pend_bytes = 0u64;
        for batch in prev_pending.chunks(128) {
            if began.elapsed().as_millis() >= 6 {
                break;
            }
            let all = textures();
            for &(at, tries) in batch {
                if !all.contains(&at) {
                    continue;
                }
                // SAFETY: `at` is live while `all` (`textures()`) is locked.
                let r = unsafe { &*(at as *const Resource) };
                if !fills(&r.desc) || crate::texture::host_wrote(at) || r.host.used.load(Relaxed) == 0 {
                    continue;
                }
                let mut still_waiting = false;
                let gone = {
                    let Ok(mut made) = r.host.made.try_write() else {
                        if tries < 3 {
                            next_pending.push((at, tries + 1));
                        }
                        continue;
                    };
                    let can_evict = if let Some((host, _)) = made.as_ref() {
                        let ready =
                            std::sync::Arc::strong_count(host) == 1 && crate::host::references(&host.texture) == 1;
                        if !ready {
                            still_waiting = true;
                        }
                        ready
                    } else {
                        false
                    };
                    if can_evict && crate::texture::try_unstage(at as This) {
                        r.host.wanted.store(u32::MAX, Relaxed);
                        r.host.used.store(0, Relaxed);
                        r.host.pool_block.store(u32::MAX, Relaxed);
                        RESOURCE_EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                        made.take()
                    } else {
                        None
                    }
                };
                if still_waiting && tries < 3 {
                    next_pending.push((at, tries + 1));
                }
                if let Some((host, _)) = gone {
                    let freed = host.live_bytes();
                    r.host.gone.store(true, Relaxed);
                    STALE_GONE[0].fetch_add(1, Relaxed);
                    STALE_GONE[1].fetch_add(freed, Relaxed);
                    KINDS[2].fetch_add(1, Relaxed);
                    KINDS[3].fetch_add(freed, Relaxed);
                    pend_went += 1;
                    pend_bytes += freed;
                    pend_retire.push(host);
                }
            }
        }
        for host in pend_retire {
            crate::host::retire(host);
        }
        if pend_went > 0 {
            crate::descriptor::host::bump_texture_view_epoch();
            crate::host::trail(|| {
                format!(
                    "sweep: follow-up evicted {pend_went} unpinned ghost textures ({} KiB)",
                    pend_bytes >> 10
                )
            });
        }
    }
    // Copies replaced by ones with more levels (`want_level`), retired after a
    // 2.5 s / 10-frame grace window. Any replaced copy STILL pinned by an old
    // descriptor slot (`refs > 1`) is unpinned before retirement (or kept in
    // `REPLACED` if this sweep's unpin batch is full) so replaced mip copies
    // can never leak as invisible zombies inside `HostHeap::kept` / `pool_tex`.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, mut keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 2_500, 10));
        let mut to_retire_replaced = Vec::with_capacity(gone.len());
        for (at, made) in gone {
            if crate::host::references(&made.0.texture) > 1 {
                if to_unpin.len() < 1024 {
                    use windows::core::Interface;
                    to_unpin.insert(made.0.texture.as_raw() as usize);
                    to_retire_replaced.push(made);
                } else {
                    keep.push((at, made));
                }
            } else {
                to_retire_replaced.push(made);
            }
        }
        *replaced = keep;
        drop(replaced);
        for made in to_retire_replaced {
            crate::host::retire(made);
        }
    }
    // Event-driven eviction of placed textures whose title pages were unmapped,
    // remapped, or overwritten by a newer upload: runs unconditionally and
    // checks BOTH `!committed` and `content_stale` (AES-NI digest mismatch)
    // so textures overwritten in-place inside GTA VI's 4 GiB streaming pool
    // never linger as ghosts in `pool_tex`.
    let unmapped_ranges: Vec<(u64, u64)> = {
        let mut q = UNMAPPED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut *q)
        }
    };
    if !unmapped_ranges.is_empty() {
        crate::descriptor::host::request_list_views_drain_throttled(15_000);
        let mut candidates: Vec<usize> = Vec::new();
        {
            let by_addr = PLACED_BY_ADDR.lock().unwrap_or_else(|e| e.into_inner());
            for &(start, end) in &unmapped_ranges {
                for (_, list) in by_addr.range(start..end) {
                    candidates.extend_from_slice(list);
                    if candidates.len() >= 1536 {
                        break;
                    }
                }
                // Also inspect up to 8 preceding placed textures so large 2K/4K
                // textures whose middle/tail was overwritten by a smaller asset
                // are caught immediately.
                if candidates.len() < 1536 {
                    for (_, list) in by_addr.range(..start).rev().take(8) {
                        candidates.extend_from_slice(list);
                        if candidates.len() >= 1536 {
                            break;
                        }
                    }
                }
                if candidates.len() >= 1536 {
                    break;
                }
            }
        }
        if !candidates.is_empty() {
            candidates.sort_unstable();
            candidates.dedup();
            let mut stale_retire = Vec::new();
            let mut stale_went = 0u64;
            let mut stale_bytes = 0u64;
            let mut digest_checks = 0usize;
            let mut event_content_budget: usize = 20 << 20;
            for batch in candidates.chunks(128) {
                if began.elapsed().as_millis() >= 12 {
                    break;
                }
                let chunk_began = std::time::Instant::now();
                let all = textures();
                for &at in batch {
                    if chunk_began.elapsed().as_millis() >= 4 || began.elapsed().as_millis() >= 12 {
                        break;
                    }
                    if !all.contains(&at) {
                        continue;
                    }
                    // SAFETY: `at` is live while `all` (`textures()`) is locked.
                    let r = unsafe { &*(at as *const Resource) };
                    if !fills(&r.desc) || crate::texture::host_wrote(at) {
                        continue;
                    }
                    let used = r.host.used.load(Relaxed);
                    if used == 0 {
                        continue;
                    }
                    let unmapped = !crate::texture::committed(r.data().cast_const(), 1);
                    // Skip freshly uploaded textures (like the new texture that
                    // just triggered this range notification) unless unmapped.
                    if !unmapped && !crate::host::long_ago(used, 4_000, 12) {
                        continue;
                    }
                    let gone = {
                        let Ok(mut made) = r.host.made.try_write() else {
                            continue;
                        };
                        let mut evict_now = false;
                        if let Some((host, _)) = made.as_ref() {
                            let ghost = unmapped
                                || (digest_checks < 128
                                    && event_content_budget > 0
                                    && now_sweep.saturating_sub(r.host.checked_at.load(Relaxed)) >= 15_000
                                    && {
                                        digest_checks += 1;
                                        let stale = crate::texture::content_stale(
                                            r.data().cast_const(),
                                            &r.desc,
                                            &host.holds,
                                            &mut event_content_budget,
                                        );
                                        if !stale {
                                            r.host.checked_at.store(now_sweep, Relaxed);
                                        }
                                        stale
                                    });
                            if ghost {
                                let refs = crate::host::references(&host.texture);
                                if refs == 1 && std::sync::Arc::strong_count(host) == 1 {
                                    evict_now = true;
                                } else if to_unpin.len() < 1024 {
                                    use windows::core::Interface;
                                    if refs > 1 {
                                        to_unpin.insert(host.texture.as_raw() as usize);
                                    }
                                    next_pending.push((at, 0));
                                }
                            }
                        }
                        if evict_now && crate::texture::try_unstage(at as This) {
                            r.host.wanted.store(u32::MAX, Relaxed);
                            r.host.used.store(0, Relaxed);
                            r.host.pool_block.store(u32::MAX, Relaxed);
                            RESOURCE_EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                            made.take()
                        } else {
                            None
                        }
                    };
                    if let Some((host, _)) = gone {
                        let freed = host.live_bytes();
                        r.host.gone.store(true, Relaxed);
                        STALE_GONE[0].fetch_add(1, Relaxed);
                        STALE_GONE[1].fetch_add(freed, Relaxed);
                        KINDS[2].fetch_add(1, Relaxed);
                        KINDS[3].fetch_add(freed, Relaxed);
                        stale_went += 1;
                        stale_bytes += freed;
                        stale_retire.push(host);
                    }
                }
            }
            for host in stale_retire {
                crate::host::retire(host);
            }
            if stale_went > 0 {
                crate::descriptor::host::bump_texture_view_epoch();
                crate::host::trail(|| {
                    format!(
                        "sweep: event-evicted {stale_went} unmapped/overwritten placed textures ({} KiB)",
                        stale_bytes >> 10
                    )
                });
            }
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let (idle_ms, most) = if crate::host::emergency_pressure() {
        (250, 1 << 30)
    } else {
        match memory {
            Some([budget, used, ..]) if keep => {
                let pool_free = crate::pool::texture_room();
                let tile_free = crate::tiles::free_room();
                let pool_tex_mb = crate::pool::memory()[0];
                let effective = used.saturating_sub(pool_free.saturating_add(tile_free))
                    + crate::shadow::card_room_kept()
                    + targets_room_kept();
                // Never let fragmented free bytes inside `pool_tex` mask raw VRAM
                // pressure once local VRAM crosses 80%, AND proactively start
                // pressured eviction when `pool_tex` >= 4,608 MiB with < 512 MiB
                // free so ghosts clear BEFORE the pool hits its soft cap.
                let pool_tight = pool_tex_mb >= 4_608 && pool_free < (512 << 20);
                let accounted = if used >= budget / 100 * 80 || pool_tight {
                    used.max(effective).max(if pool_tight { budget / 100 * 82 } else { 0 })
                } else {
                    effective
                };
                crate::residency::vram_keep(budget, accounted)
            }
            _ => (crate::host::vram_idle_ms(memory), u64::MAX),
        }
    };
    // Bounded pressured sweep (non-blocking `try_lock` + micro-chunked
    // `textures()` lock holds of <=256 entries so `victory-sweep` at
    // BELOW_NORMAL priority never priority-inverts `Resource::new`/`Drop`
    // for tens or thousands of milliseconds).
    let high_vram = memory.is_some_and(|[budget, used, ..]| budget > 0 && used >= budget / 100 * 80)
        || (crate::pool::memory()[0] >= 4_608 && crate::pool::texture_room() < (512 << 20));
    const EMPTY_PRESSURE_SWEEP_COOLDOWN_MS: u64 = 1_500;
    const CHUNK: usize = 256;
    let pressure_sweep_window: usize = if high_vram { 16_384 } else { 8_192 };
    let pressure_max_lock_checks: usize = if high_vram { 3_072 } else { 1_024 };
    const MIN_PRESSURE_SWEEP_PROGRESS_BYTES: u64 = 4 << 20;
    static PRESSURE_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static PRESSURE_STREAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static LAST_EMPTY_PRESSURE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static LAST_EMPTY_IDLE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

    let mut skip_pressure = false;
    if most != u64::MAX {
        // Release per-thread `ListViews::kept` COM refs periodically under VRAM pressure
        // so cross-frame cached descriptor templates never pin evicted textures.
        crate::descriptor::host::request_list_views_drain_throttled(if high_vram { 4_000 } else { 8_000 });
        if crate::residency::pressured() || crate::residency::critical_commit() {
            crate::texback::trim_spare();
        }
        let last_empty = LAST_EMPTY_PRESSURE_MS.load(Relaxed);
        let last_idle = LAST_EMPTY_IDLE_MS.load(Relaxed);
        if last_empty != 0
            && idle_ms >= last_idle
            && now_sweep < last_empty.saturating_add(EMPTY_PRESSURE_SWEEP_COOLDOWN_MS)
        {
            skip_pressure = true;
        }
    }

    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let mut to_retire = Vec::new();
    let mut lock_checks = 0usize;
    let mut stale_checks = 0usize;
    let mut content_checks = 0usize;
    let mut content_budget: usize = if most != u64::MAX { 32 << 20 } else { 8 << 20 };
    const MAX_PRESSURE_SWEEP_MS: u128 = MAX_SWEEP_MS;
    if high_vram && most != u64::MAX {
        // Under high VRAM pressure, target the 16 sparsest 64 MiB pool blocks
        // first so eviction empties whole blocks and returns physical VRAM to
        // WDDM instead of scattering holes across 100+ heaps.
    } else {
        crate::pool::clear_draining();
    }
    if most != u64::MAX && !skip_pressure {
        let drain_blocks = if high_vram { crate::pool::sparse_blocks(16) } else { Vec::new() };
        // Pressured sweep: gather idle candidates in micro-chunks of `CHUNK`
        // (releasing `textures()` between chunks), prioritize UNCHECKED textures
        // before recently-verified live boot textures (`recently_live`), then
        // sparse draining blocks, then oldest-first so permanent boot textures
        // never starve streaming ghost eviction.
        let mut by_age: Vec<(bool, bool, u64, usize)> = Vec::new();
        let mut pressure_scanned = 0usize;
        let mut full_len = 0usize;
        let mut cursor = PRESSURE_FROM.load(Relaxed);
        while pressure_scanned < pressure_sweep_window {
            if began.elapsed().as_millis() >= MAX_PRESSURE_SWEEP_MS / 2 {
                break;
            }
            let step = CHUNK.min(pressure_sweep_window - pressure_scanned);
            let mut chunk_count = 0usize;
            let mut last_at = 0usize;
            {
                let all = textures();
                full_len = all.len();
                for &at in all.range(cursor..).take(step) {
                    chunk_count += 1;
                    last_at = at;
                    // SAFETY: `at` is live while `all` (`textures()`) is locked.
                    let r = unsafe { &*(at as *const Resource) };
                    let used = r.host.used.load(Relaxed);
                    if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                        let block = r.host.pool_block.load(Relaxed);
                        let in_drain = block != u32::MAX && drain_blocks.binary_search(&block).is_ok();
                        let recently_live = now_sweep.saturating_sub(r.host.checked_at.load(Relaxed)) < 25_000;
                        by_age.push((recently_live, !in_drain, used & 0xffff_ffff, at));
                    }
                }
            }
            pressure_scanned += chunk_count;
            if chunk_count < step {
                cursor = 0;
                break;
            }
            cursor = last_at.saturating_add(1);
            std::thread::yield_now();
        }
        PRESSURE_FROM.store(cursor, Relaxed);
        by_age.sort_unstable();
        for batch in by_age.chunks(CHUNK) {
            if bytes >= most
                || lock_checks >= pressure_max_lock_checks
                || began.elapsed().as_millis() >= MAX_PRESSURE_SWEEP_MS
            {
                break;
            }
            {
                let chunk_began = std::time::Instant::now();
                let all = textures();
                for &(recently_live, not_in_drain, _, at) in batch {
                    if bytes >= most
                        || lock_checks >= pressure_max_lock_checks
                        || chunk_began.elapsed().as_millis() >= 4
                        || began.elapsed().as_millis() >= MAX_PRESSURE_SWEEP_MS
                    {
                        break;
                    }
                    if !all.contains(&at) {
                        continue;
                    }
                    // SAFETY: membership in `all` guarantees `at` has not been dropped.
                    let r = unsafe { &*(at as *const Resource) };
                    let used = r.host.used.load(Relaxed);
                    if used == 0 || !fills(&r.desc) || crate::texture::host_wrote(at) {
                        continue;
                    }
                    if !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                        continue;
                    }
                    lock_checks += 1;
                    let gone = {
                        let Ok(mut made) = r.host.made.try_write() else {
                            continue;
                        };
                        if made.is_none() {
                            r.host.used.store(0, Relaxed);
                            r.host.pool_block.store(u32::MAX, Relaxed);
                            None
                        } else {
                            let mut evict_now = false;
                            if let Some((host, _)) = made.as_ref()
                                && crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                            {
                                let refs = crate::host::references(&host.texture);
                                if refs == 1 && std::sync::Arc::strong_count(host) == 1 {
                                    evict_now = true;
                                } else if !recently_live
                                    && to_unpin.len() < 1024
                                    && stale_checks < 1024
                                    && r.host.placed.load(Relaxed)
                                    && (!not_in_drain
                                        || crate::host::long_ago(used, idle_ms.max(8_000), IDLE_FRAMES))
                                {
                                    // Unpin from `HostHeap::kept` ONLY when the title itself has
                                    // unmapped the texture's pages (`!committed`) OR overwritten
                                    // the texture's bytes in its streaming pool (`content_stale`,
                                    // verified via AES-NI digest). Live bindless surfaces
                                    // (asphalt, road signs, walls) keep identical bytes and are
                                    // marked with `checked_at` so sweeps skip re-hashing them
                                    // for 25 s instead of starving newer streaming textures.
                                    stale_checks += 1;
                                    let ghost = !crate::texture::committed(r.data().cast_const(), 1)
                                        || (content_checks < 256
                                            && content_budget > 0
                                            && crate::host::long_ago(used, 8_000, 20)
                                            && {
                                                content_checks += 1;
                                                let stale = crate::texture::content_stale(
                                                    r.data().cast_const(),
                                                    &r.desc,
                                                    &host.holds,
                                                    &mut content_budget,
                                                );
                                                if !stale {
                                                    r.host.checked_at.store(now_sweep, Relaxed);
                                                }
                                                stale
                                            });
                                    if ghost {
                                        use windows::core::Interface;
                                        if refs > 1 {
                                            to_unpin.insert(host.texture.as_raw() as usize);
                                        }
                                        next_pending.push((at, 0));
                                    }
                                }
                            }
                            if evict_now && crate::texture::try_unstage(at as This) {
                                r.host.wanted.store(u32::MAX, Relaxed);
                                r.host.used.store(0, Relaxed);
                                r.host.pool_block.store(u32::MAX, Relaxed);
                                RESOURCE_EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                                made.take()
                            } else {
                                None
                            }
                        }
                    };
                    if let Some((host, _)) = gone {
                        let freed = host.live_bytes();
                        r.host.gone.store(true, Relaxed);
                        KINDS[2].fetch_add(1, Relaxed);
                        KINDS[3].fetch_add(freed, Relaxed);
                        went += 1;
                        bytes += freed;
                        if first.is_none() {
                            first = Some(at);
                        }
                        to_retire.push(host);
                    }
                }
            }
            std::thread::yield_now();
        }
        if bytes >= most || bytes >= MIN_PRESSURE_SWEEP_PROGRESS_BYTES || !to_unpin.is_empty() {
            PRESSURE_STREAK.store(0, Relaxed);
            LAST_EMPTY_PRESSURE_MS.store(0, Relaxed);
        } else {
            let next = PRESSURE_STREAK.load(Relaxed).saturating_add(pressure_scanned.max(1));
            if full_len == 0 || next >= full_len {
                PRESSURE_STREAK.store(0, Relaxed);
                LAST_EMPTY_PRESSURE_MS.store(crate::host::now_ms(), Relaxed);
                LAST_EMPTY_IDLE_MS.store(idle_ms, Relaxed);
            } else {
                PRESSURE_STREAK.store(next, Relaxed);
            }
        }
    } else if most == u64::MAX {
        // Without pressure, scan a rolling window (`PART`) in micro-chunks of
        // `CHUNK`, releasing `textures()` between chunks.
        const PART: usize = 4096;
        static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
        let total = if whole { usize::MAX } else { PART };
        let mut cursor = if whole { 0 } else { FROM.load(Relaxed) };
        let mut looked = 0usize;
        while looked < total {
            if began.elapsed().as_millis() >= MAX_PRESSURE_SWEEP_MS {
                break;
            }
            let step = CHUNK.min(total - looked);
            let mut chunk_count = 0usize;
            let mut last_at = 0usize;
            let mut chunk_stale = 0usize;
            {
                let chunk_began = std::time::Instant::now();
                let all = textures();
                for &at in all.range(cursor..).take(step) {
                    if chunk_began.elapsed().as_millis() >= 4 || began.elapsed().as_millis() >= MAX_PRESSURE_SWEEP_MS {
                        break;
                    }
                    chunk_count += 1;
                    last_at = at;
                    // SAFETY: a texture leaves the table before it is freed, under `all`.
                    let r = unsafe { &*(at as *const Resource) };
                    let used = r.host.used.load(Relaxed);
                    if used == 0 || crate::texture::host_wrote(at) {
                        continue;
                    }
                    let is_filled = fills(&r.desc);
                    let mut stale = false;
                    let idle_here = if is_filled {
                        stale = idle_ms > STALE_MS
                            && stale_checks < STALE_CHECKS
                            && chunk_stale < 8
                            && r.host.placed.load(Relaxed)
                            && crate::host::long_ago(used, STALE_MS, IDLE_FRAMES)
                            && !crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
                            && {
                                stale_checks += 1;
                                chunk_stale += 1;
                                !crate::texture::committed(r.data().cast_const(), 1)
                            };
                        if stale { STALE_MS } else { idle_ms }
                    } else {
                        if !r.host.placed.load(Relaxed)
                            || stale_checks >= STALE_CHECKS
                            || chunk_stale >= 8
                            || !crate::host::long_ago(used, 30_000, 60)
                        {
                            continue;
                        }
                        stale_checks += 1;
                        chunk_stale += 1;
                        if crate::texture::committed(r.data().cast_const(), 1) {
                            continue;
                        }
                        30_000
                    };
                    if !crate::host::long_ago(used, idle_here, IDLE_FRAMES) {
                        continue;
                    }
                    let gone = {
                        let Ok(mut made) = r.host.made.try_write() else {
                            continue;
                        };
                        if made.is_none() {
                            r.host.used.store(0, Relaxed);
                            r.host.pool_block.store(u32::MAX, Relaxed);
                            None
                        } else if !is_filled {
                            // Dead unmapped render target / depth texture whose host copies are idle
                            // and referenced nowhere else: evict cleanly to reclaim VRAM.
                            let can_evict = if let Some((host, twin)) = made.as_ref()
                                && crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
                                && std::sync::Arc::strong_count(host) == 1
                                && crate::host::references(&host.texture) == 1
                            {
                                twin.as_ref().is_none_or(|t| {
                                    std::sync::Arc::strong_count(&t.colour) == 1
                                        && crate::host::references(&t.colour.texture) == 1
                                        && t.plane.as_ref().is_none_or(|p| {
                                            std::sync::Arc::strong_count(p) == 1
                                                && crate::host::references(&p.texture) == 1
                                        })
                                })
                            } else {
                                false
                            };
                            if can_evict {
                                r.host.wanted.store(u32::MAX, Relaxed);
                                r.host.used.store(0, Relaxed);
                                r.host.pool_block.store(u32::MAX, Relaxed);
                                if r.host.pool2_state.load(Relaxed) == POOL2_STATE_ALIASED {
                                    r.host.pool2_state.store(POOL2_STATE_UNKNOWN, Relaxed);
                                }
                                RESOURCE_EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                                made.take()
                            } else {
                                None
                            }
                        } else {
                            let mut evict_now = false;
                            if let Some((host, _)) = made.as_ref()
                                && crate::host::long_ago(r.host.used.load(Relaxed), idle_here, IDLE_FRAMES)
                                && std::sync::Arc::strong_count(host) == 1
                            {
                                let refs = crate::host::references(&host.texture);
                                if refs == 1 {
                                    evict_now = true;
                                } else if refs > 1
                                    && to_unpin.len() < 256
                                    && (stale
                                        || (stale_checks < STALE_CHECKS
                                            && chunk_stale < 8
                                            && r.host.placed.load(Relaxed)
                                            && {
                                                stale_checks += 1;
                                                chunk_stale += 1;
                                                !crate::texture::committed(r.data().cast_const(), 1)
                                                    || (content_checks < 32
                                                        && content_budget > 0
                                                        && crate::host::long_ago(used, 20_000, 30)
                                                        && now_sweep
                                                            .saturating_sub(r.host.checked_at.load(Relaxed))
                                                            >= 25_000
                                                        && {
                                                            content_checks += 1;
                                                            let is_stale = crate::texture::content_stale(
                                                                r.data().cast_const(),
                                                                &r.desc,
                                                                &host.holds,
                                                                &mut content_budget,
                                                            );
                                                            if !is_stale {
                                                                r.host.checked_at.store(now_sweep, Relaxed);
                                                            }
                                                            is_stale
                                                        })
                                            }))
                                {
                                    use windows::core::Interface;
                                    to_unpin.insert(host.texture.as_raw() as usize);
                                    next_pending.push((at, 0));
                                }
                            }
                            if evict_now && crate::texture::try_unstage(at as This) {
                                r.host.wanted.store(u32::MAX, Relaxed);
                                r.host.used.store(0, Relaxed);
                                r.host.pool_block.store(u32::MAX, Relaxed);
                                RESOURCE_EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                                made.take()
                            } else {
                                None
                            }
                        }
                    };
                    if let Some((host, _)) = gone {
                        let freed = host.live_bytes();
                        if stale {
                            STALE_GONE[0].fetch_add(1, Relaxed);
                            STALE_GONE[1].fetch_add(freed, Relaxed);
                        }
                        r.host.gone.store(true, Relaxed);
                        KINDS[2].fetch_add(1, Relaxed);
                        KINDS[3].fetch_add(freed, Relaxed);
                        went += 1;
                        bytes += freed;
                        if first.is_none() {
                            first = Some(at);
                        }
                        to_retire.push(host);
                    }
                }
            }
            looked += chunk_count;
            if chunk_count < step {
                cursor = 0;
                break;
            }
            cursor = last_at.saturating_add(1);
            std::thread::yield_now();
        }
        if !whole {
            FROM.store(cursor, Relaxed);
        }
    }
    for host in to_retire {
        crate::host::retire(host);
    }
    let unpinned = if !to_unpin.is_empty() {
        crate::descriptor::unpin_host_resources(&to_unpin)
    } else {
        0
    };
    let has_pending = !next_pending.is_empty();
    if has_pending {
        let mut p = UNPINNED_PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let room = 2048usize.saturating_sub(p.len());
        p.extend(next_pending.into_iter().take(room));
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if went > 0 || unpinned > 0 || has_pending {
        RESOURCE_EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    if went > 0 || unpinned > 0 {
        crate::descriptor::host::bump_texture_view_epoch();
    }
    if unpinned > 0 {
        UNPINNED_SLOTS.fetch_add(unpinned as u64, Relaxed);
        crate::host::trail(|| {
            format!("sweep: unpinned {unpinned} idle texture descriptor slots from HostHeap::kept so 64 MiB pool blocks can drain")
        });
    }
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Total idle texture/shadow descriptor slots unpinned from `HostHeap::kept`
/// so evicted textures and windows can release VRAM/RAM back to WDDM.
#[cfg(windows)]
pub(crate) static UNPINNED_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    log_pool2_census();
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.read().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.live_bytes() + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.read().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                let hb = host.live_bytes();
                count[kind] += 1;
                count[kind + 1] += hb + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += hb * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += hb * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
pub(crate) fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    #[inline]
    pub(crate) fn desc_format(&self) -> i32 {
        self.desc_format
    }

    #[inline]
    pub(crate) fn desc_mips(&self) -> u16 {
        self.desc_mips
    }

    /// Live GPU bytes currently backing this host copy: static allocation size
    /// for committed/pooled textures, or live mapped tile bytes
    /// (`tiled.given_bytes()`) for Tier-2 tiled textures.
    #[inline]
    pub(crate) fn live_bytes(&self) -> u64 {
        match &self.tiled {
            Some(tiled) => tiled.given_bytes(),
            None => self.bytes,
        }
    }

    /// Whether this is a Tier-2 tiled texture created within the last second
    /// (for `ahead.rs`, since reserved textures are not placed in `pool.rs`).
    #[inline]
    pub(crate) fn tiled_fresh(&self) -> bool {
        self.tiled.is_some() && crate::host::now_ms().saturating_sub(self.made_at) <= 1000
    }

    /// Submission begun when this Tier-2 tiled texture was created, if that
    /// submission has not yet finished on the GPU (`ahead.rs` fence gate).
    #[inline]
    pub(crate) fn tiled_begun_before(&self) -> Option<u64> {
        self.tiled.as_ref()?;
        (self.made_sub > crate::host::submissions().1).then_some(self.made_sub)
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let flags = desc.Flags.0 as u32;
        let desc_format = desc.Format.0;
        let desc_mips = desc.MipLevels;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
            desc_format,
            desc_mips,
            pooled: false,
            pool2_aliased: false,
            pool2_logical_bytes: 0,
            pool2_phys_offset: 0,
            pool2_needs_discard: std::sync::atomic::AtomicBool::new(false),
            pool2_heap: None,
            made_at: crate::host::now_ms(),
            made_sub: crate::host::submissions().0,
        }
    }

    /// A texture placed inside the Pool-2 (`GpuTransientPool`) aliased `DEFAULT`
    /// heap: `bytes` stays 0 so `HOST_TEXTURES[1]` never double-counts overlapping
    /// transient targets, while `POOL2_LIVE_HEAP_BYTES` counts the single backing
    /// heap once and `pool2_heap` keeps the `ID3D12Heap` alive past `self.texture`.
    fn new_pool2(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        pool2_heap: std::sync::Arc<Pool2Heap>,
        phys_offset: u64,
        logical_bytes: u64,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let flags = desc.Flags.0 as u32;
        let desc_format = desc.Format.0;
        let desc_mips = desc.MipLevels;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        POOL2_LIVE_ALIASED.fetch_add(1, Relaxed);
        POOL2_LIVE_LOGICAL_BYTES.fetch_add(logical_bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
            desc_format,
            desc_mips,
            pooled: true,
            pool2_aliased: true,
            pool2_logical_bytes: logical_bytes,
            pool2_phys_offset: phys_offset,
            pool2_needs_discard: std::sync::atomic::AtomicBool::new(false),
            pool2_heap: Some(pool2_heap),
            made_at: crate::host::now_ms(),
            made_sub: crate::host::submissions().0,
        }
    }

    /// Physical `(section, start, end)` byte span inside `Pool2Heap`, if Pool-2 aliased.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn pool2_range(&self) -> Option<(usize, u64, u64)> {
        let heap = self.pool2_heap.as_ref()?;
        Some((
            heap.section,
            self.pool2_phys_offset,
            self.pool2_phys_offset.saturating_add(self.pool2_logical_bytes),
        ))
    }

    /// Whether two `HostTexture`s alias overlapping physical bytes in the same `Pool2Heap`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn pool2_overlaps(&self, other: &HostTexture) -> bool {
        if !self.pool2_aliased || !other.pool2_aliased || self.serial == other.serial {
            return false;
        }
        let (Some((s1, a1, b1)), Some((s2, a2, b2))) = (self.pool2_range(), other.pool2_range())
        else {
            return false;
        };
        s1 == s2 && a1 < b2 && a2 < b1
    }

    /// Evaluates whether this Pool-2 aliased texture requires a
    /// `D3D12_RESOURCE_BARRIER_TYPE_ALIASING(None -> Some(self))` and/or
    /// `DiscardResource(self, None)` when entering `target_state`.
    /// Returns `{ aliasing: false, discard: false }` immediately for non-Pool-2
    /// textures (zero overhead when `VICTORY_POOL2_ALIAS=0`).
    #[allow(dead_code)]
    pub(crate) fn prepare_pool2_aliasing(&self, target_state: u32) -> Pool2BarrierAction {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.pool2_aliased {
            return Pool2BarrierAction::NONE;
        }
        let Some(heap) = self.pool2_heap.as_ref() else {
            return Pool2BarrierAction::NONE;
        };
        let start = self.pool2_phys_offset;
        let end = start.saturating_add(self.pool2_logical_bytes);
        let reason = {
            let mut tracker = heap.active.lock().unwrap_or_else(|e| e.into_inner());
            tracker.acquire(self.serial, start, end)
        };
        let aliasing = reason != Pool2AcquireReason::AlreadyActive;
        let discard_legal = pool2_discard_legal_in_state(self.flags, target_state);
        let discard = if aliasing {
            if discard_legal {
                self.pool2_needs_discard.store(false, Relaxed);
                true
            } else {
                // Defer `DiscardResource` until this texture enters a writable
                // state (`RENDER_TARGET`, `DEPTH_WRITE`, `UNORDERED_ACCESS`, `COPY_DEST`).
                self.pool2_needs_discard.store(true, Relaxed);
                false
            }
        } else if discard_legal && self.pool2_needs_discard.swap(false, Relaxed) {
            true
        } else {
            false
        };
        if aliasing {
            POOL2_ALIAS_BARRIERS.fetch_add(1, Relaxed);
        }
        if discard {
            POOL2_DISCARDS.fetch_add(1, Relaxed);
        }
        Pool2BarrierAction { aliasing, discard }
    }

    /// Acquires this Pool-2 aliased texture's physical byte span inside
    /// `Pool2Heap` for an Enhanced `DISCARD` barrier (`LayoutBefore = UNDEFINED`,
    /// `Flags = D3D12_TEXTURE_BARRIER_FLAG_DISCARD`).
    ///
    /// Returns `Some(reason)` (`Initial` or `Reused`) when the caller must emit
    /// the Enhanced `DISCARD` barrier to synchronize prior aliased owners and
    /// re-initialize RDNA2 DCC/HTILE/CMASK metadata, or `None` when not Pool-2
    /// aliased or already the sole active owner (`AlreadyActive`).
    pub(crate) fn acquire_pool2_enhanced_discard(&self) -> Option<Pool2AcquireReason> {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.pool2_aliased {
            return None;
        }
        let heap = self.pool2_heap.as_ref()?;
        let start = self.pool2_phys_offset;
        let end = start.saturating_add(self.pool2_logical_bytes);
        let reason = {
            let mut tracker = heap.active.lock().unwrap_or_else(|e| e.into_inner());
            tracker.acquire(self.serial, start, end)
        };
        if reason == Pool2AcquireReason::AlreadyActive {
            return None;
        }
        // Enhanced DISCARD re-initializes metadata immediately for any `LayoutAfter`,
        // satisfying any pending deferred legacy `DiscardResource`.
        self.pool2_needs_discard.store(false, Relaxed);
        POOL2_ALIAS_BARRIERS.fetch_add(1, Relaxed);
        POOL2_DISCARDS.fetch_add(1, Relaxed);
        Some(reason)
    }

    /// Builds a legacy `D3D12_RESOURCE_BARRIER_TYPE_ALIASING(None -> Some(self))`
    /// acquiring this Pool-2 placed texture, or `None` if not Pool-2 aliased.
    ///
    /// # Safety
    /// Returned barrier borrows `self.texture` without incrementing its COM
    /// refcount; caller must keep `self` alive past command-list execution.
    #[allow(dead_code)]
    pub(crate) unsafe fn pool2_aliasing_barrier(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER> {
        self.pool2_aliased
            // SAFETY: caller upholds borrowed COM pointer lifetime.
            .then(|| unsafe { pool2_aliasing_barrier(&self.texture) })
    }

    /// Records any required Pool-2 `ALIASING(None -> Some(self))` barrier and/or
    /// `DiscardResource(self, None)` directly onto an open command list when
    /// switching active aliased owners mid-list.
    ///
    /// # Safety
    /// `list` must be an open graphics command list, `self` must remain live
    /// until `list` finishes executing, and `self.texture` must already be in
    /// `target_state` (or will only be discarded if `target_state` is discard-legal).
    #[allow(dead_code)]
    pub(crate) unsafe fn emit_pool2_acquire_on(
        &self,
        list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
        target_state: u32,
    ) -> Pool2BarrierAction {
        let action = self.prepare_pool2_aliasing(target_state);
        if action.aliasing {
            // SAFETY: caller upholds open list and borrowed texture lifetime.
            let barrier = unsafe { pool2_aliasing_barrier(&self.texture) };
            // SAFETY: open list and valid aliasing barrier on placed resource.
            unsafe { list.ResourceBarrier(&[barrier]) };
        }
        if action.discard {
            // SAFETY: open list; `prepare_pool2_aliasing` verified `target_state`
            // is a legal `DiscardResource` state for `self.flags`.
            unsafe { list.DiscardResource(&self.texture, None) };
        }
        action
    }

    /// A texture made without memory of its own (`crate::tiles`): `bytes` stays
    /// 0 so `HOST_TEXTURES[1]` / `KINDS[1]` never double-count dynamic tile
    /// allocations (tracked by `tiles::given_total()`), while `live_bytes()`
    /// reports real `tiled.given_bytes()` for `let_go_idle` and census.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let flags = desc.Flags.0 as u32;
        let desc_format = desc.Format.0;
        let desc_mips = desc.MipLevels;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
            desc_format,
            desc_mips,
            pooled: false,
            pool2_aliased: false,
            pool2_logical_bytes: 0,
            pool2_phys_offset: 0,
            pool2_needs_discard: std::sync::atomic::AtomicBool::new(false),
            pool2_heap: None,
            made_at: crate::host::now_ms(),
            made_sub: crate::host::submissions().0,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
        if self.pool2_aliased {
            POOL2_LIVE_ALIASED.fetch_sub(1, Relaxed);
            POOL2_LIVE_LOGICAL_BYTES.fetch_sub(self.pool2_logical_bytes, Relaxed);
            if let Some(heap) = &self.pool2_heap {
                heap.active
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .release(self.serial);
            }
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    placed_shards().iter().map(|s| s.read().unwrap_or_else(|e| e.into_inner()).len() as u64).sum()
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    if crate::list::thin::translating() {
        let cur = RESOURCE_EVICT_GEN.load(std::sync::atomic::Ordering::Acquire);
        let addr = this as usize;
        let slot = HostedTlsCache::slot(addr);
        let ptr = HOSTED_TLS.with(|c| {
            let c = c.borrow();
            if c.epoch == cur && c.entries[slot].0 == addr {
                c.entries[slot]
                    .1
                    .as_ref()
                    .map(|h| std::ptr::from_ref(&h.texture))
            } else {
                None
            }
        });
        if let Some(ptr) = ptr {
            let r = resource(this);
            let now = crate::host::moment();
            if r.host.used.load(std::sync::atomic::Ordering::Relaxed) != now {
                r.host.used.store(now, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: same invariant as below — `RESOURCE_EVICT_GEN` did not
            // change and `r.host.used` was stamped.
            return Some(unsafe { &*ptr });
        }
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    if crate::list::thin::translating() {
        let cur = RESOURCE_EVICT_GEN.load(std::sync::atomic::Ordering::Acquire);
        let addr = this as usize;
        let slot = HostedTlsCache::slot(addr);
        let hit = HOSTED_TLS.with(|c| {
            let c = c.borrow();
            if c.epoch == cur && c.entries[slot].0 == addr {
                c.entries[slot].1.clone()
            } else {
                None
            }
        });
        if let Some(copy) = hit {
            let r = resource(this);
            let now = crate::host::moment();
            if r.host.used.load(std::sync::atomic::Ordering::Relaxed) != now {
                r.host.used.store(now, std::sync::atomic::Ordering::Relaxed);
            }
            return Some(copy);
        }
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    if crate::list::thin::translating() {
        let cur = RESOURCE_EVICT_GEN.load(std::sync::atomic::Ordering::Acquire);
        let addr = this as usize;
        let slot = HostedTlsCache::slot(addr);
        let hit = HOSTED_TLS.with(|c| {
            let c = c.borrow();
            if c.epoch == cur && c.entries[slot].0 == addr {
                c.entries[slot].1.clone()
            } else {
                None
            }
        });
        if let Some(copy) = hit {
            let r = resource(this);
            let now = crate::host::moment();
            if r.host.used.load(std::sync::atomic::Ordering::Relaxed) != now {
                r.host.used.store(now, std::sync::atomic::Ordering::Relaxed);
            }
            return Some(copy);
        }
    }
    hosted(this, false).map(|made| made.0)
}

/// Maximum Pool-2 aliased `DEFAULT` heap size in bytes (covers up to 1024 MiB
/// console physical Pool-2 sections scaled by [`POOL2_SCALE_NUM`]/[`POOL2_SCALE_DEN`],
/// including Series S 297 -> 372 MiB and Series X 710 -> 888 MiB).
#[cfg(windows)]
const MAX_POOL2_HEAP_BYTES: u64 = 1280 << 20;

/// Monotonic 64 KiB-aligned expansion factor (`5/4 = 1.25x`) mapping console
/// Pool-2 physical offsets into `Pool2Heap`. Covers AMD RDNA2 DCC/CMASK/HTILE
/// metadata and 64 KiB pitch/mip-tail padding (+0.4%..+25% measured on RX 6800
/// for 360p–4K RT/DS/UAV targets) while mathematically preserving disjointness:
/// any two disjoint 64 KiB-aligned console spans `[p1, p1 + c1)` and
/// `[p2, p2 + c2)` map to strictly disjoint PC spans whenever
/// `pc_size <= map(p + ceil_64k(c)) - map(p)`.
#[cfg(windows)]
const POOL2_SCALE_NUM: u64 = 5;
#[cfg(windows)]
const POOL2_SCALE_DEN: u64 = 4;

#[cfg(windows)]
#[inline]
fn pool2_scaled_offset(console_offset: u64) -> Option<u64> {
    let chunks = console_offset / KIB_64;
    chunks
        .checked_mul(POOL2_SCALE_NUM)?
        .checked_div(POOL2_SCALE_DEN)?
        .checked_mul(KIB_64)
}

#[cfg(windows)]
#[inline]
fn pool2_scaled_heap_bytes(section_bytes: u64) -> Option<u64> {
    let aligned = section_bytes.checked_next_multiple_of(KIB_64)?;
    let chunks = aligned / KIB_64;
    chunks
        .checked_mul(POOL2_SCALE_NUM)?
        .div_ceil(POOL2_SCALE_DEN)
        .checked_mul(KIB_64)
}

/// Maps a 64 KiB-aligned console physical span `[phys_offset, phys_offset + console_bytes)`
/// inside `section_bytes` to `(heap_bytes, pc_offset, pc_slot_bytes)` in the scaled `Pool2Heap`.
#[cfg(windows)]
#[inline]
fn pool2_slot_span(phys_offset: u64, console_bytes: u64, section_bytes: u64) -> Option<(u64, u64, u64)> {
    if !phys_offset.is_multiple_of(KIB_64) || console_bytes == 0 {
        return None;
    }
    if phys_offset.checked_add(console_bytes).is_none_or(|end| end > section_bytes) {
        return None;
    }
    let console_span = console_bytes.checked_next_multiple_of(KIB_64)?;
    let section_aligned = section_bytes.checked_next_multiple_of(KIB_64)?;
    let console_end = phys_offset.checked_add(console_span)?.min(section_aligned);
    let heap_bytes = pool2_scaled_heap_bytes(section_bytes)?;
    let pc_offset = pool2_scaled_offset(phys_offset)?;
    let pc_slot_end = pool2_scaled_offset(console_end)?.min(heap_bytes);
    let pc_slot_bytes = pc_slot_end.saturating_sub(pc_offset);
    Some((heap_bytes, pc_offset, pc_slot_bytes))
}

/// Result of checking whether a Pool-2 placed texture must acquire ownership of
/// its physical byte span inside `Pool2Heap`.
#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pool2AcquireReason {
    /// Already the sole active owner of its physical span (no aliasing barrier needed).
    AlreadyActive,
    /// First activation (or re-activation after prior owner dropped): emit `ALIASING`.
    Initial,
    /// Displaced one or more overlapping active textures: emit `ALIASING`.
    Reused,
}

/// Barrier actions required for a Pool-2 aliased texture entering a command list.
#[cfg(windows)]
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pool2BarrierAction {
    pub(crate) aliasing: bool,
    pub(crate) discard: bool,
}

#[cfg(windows)]
impl Pool2BarrierAction {
    #[allow(dead_code)]
    pub(crate) const NONE: Self = Self {
        aliasing: false,
        discard: false,
    };
}

/// Tracks non-overlapping active `(HostTexture::serial, start, end)` physical
/// spans inside a `Pool2Heap` so overlapping placed textures always emit
/// `D3D12_RESOURCE_BARRIER_TYPE_ALIASING(None -> Some(tex))` + `DiscardResource`
/// on first activation and whenever an overlapping neighbor took their memory.
#[cfg(windows)]
#[derive(Debug, Default)]
struct Pool2AliasTracker {
    active: Vec<(u64, u64, u64)>,
}

#[cfg(windows)]
impl Pool2AliasTracker {
    fn acquire(&mut self, serial: u64, start: u64, end: u64) -> Pool2AcquireReason {
        if end <= start {
            return Pool2AcquireReason::AlreadyActive;
        }
        if self
            .active
            .iter()
            .any(|&(s, a, b)| s == serial && a == start && b == end)
        {
            return Pool2AcquireReason::AlreadyActive;
        }
        let mut displaced = false;
        self.active.retain(|&(s, a, b)| {
            if s == serial {
                return false;
            }
            if a < end && b > start {
                displaced = true;
                false
            } else {
                true
            }
        });
        self.active.push((serial, start, end));
        if displaced {
            Pool2AcquireReason::Reused
        } else {
            Pool2AcquireReason::Initial
        }
    }

    fn release(&mut self, serial: u64) {
        self.active.retain(|&(s, _, _)| s != serial);
    }

    #[cfg(test)]
    fn is_active(&self, serial: u64) -> bool {
        self.active.iter().any(|&(s, _, _)| s == serial)
    }

    #[cfg(test)]
    fn active_count(&self) -> usize {
        self.active.len()
    }
}

/// Returns `true` iff `ID3D12GraphicsCommandList::DiscardResource` is D3D12-legal
/// for a texture with `D3D12_RESOURCE_FLAGS` `flags` currently in legacy
/// `D3D12_RESOURCE_STATES` `state`.
#[cfg(windows)]
#[allow(dead_code)]
#[inline]
pub(crate) fn pool2_discard_legal_in_state(flags: u32, state: u32) -> bool {
    const ALLOW_RT: u32 = 1;
    const ALLOW_DS: u32 = 2;
    const ALLOW_UAV: u32 = 4;
    const STATE_RT: u32 = 0x4;
    const STATE_UAV: u32 = 0x8;
    const STATE_DEPTH_WRITE: u32 = 0x10;
    const STATE_COPY_DEST: u32 = 0x400;
    (state == STATE_RT && (flags & ALLOW_RT) != 0)
        || (state == STATE_DEPTH_WRITE && (flags & ALLOW_DS) != 0)
        || (state == STATE_UAV && (flags & ALLOW_UAV) != 0)
        || (state == STATE_COPY_DEST && (flags & ALLOW_DS) == 0)
}

/// Builds a `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` acquiring `texture` from any
/// prior aliased resource in its `Pool2Heap` (`pResourceBefore = None`,
/// `pResourceAfter = Some(texture)`).
///
/// # Safety
/// The returned barrier borrows `texture` without incrementing its COM refcount;
/// caller must keep `texture` alive past command-list execution.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) unsafe fn pool2_aliasing_barrier(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER {
    use windows::Win32::Graphics::Direct3D12::*;
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                // SAFETY: caller upholds borrowed COM pointer lifetime.
                pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
            }),
        },
    }
}

/// Builds an Enhanced Texture Barrier performing an aliasing acquire + metadata
/// discard (`LayoutBefore = UNDEFINED`, `SyncBefore = ALL`, `AccessBefore = NO_ACCESS`,
/// `Flags = D3D12_TEXTURE_BARRIER_FLAG_DISCARD`) transitioning `texture` into
/// `after_state`.
///
/// # Safety
/// The returned barrier borrows `texture` without incrementing its COM refcount;
/// caller must keep `texture` alive past command-list execution.
#[cfg(windows)]
pub(crate) unsafe fn pool2_enhanced_discard_barrier(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    after_state: u32,
) -> windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_BARRIER {
    use windows::Win32::Graphics::Direct3D12::*;
    let (sync_after, access_after, layout_after) =
        crate::host::rec::legacy_state_to_enhanced(after_state);
    D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: sync_after,
        AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
        AccessAfter: access_after,
        LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
        LayoutAfter: layout_after,
        // SAFETY: caller upholds borrowed COM pointer lifetime.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            NumMipLevels: 0,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 0,
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
    }
}

/// Pool-2 (`Segment::GpuTransientPool`) aliased `DEFAULT` heap backing.
/// Held via `Arc<Pool2Heap>` inside both `POOL2_HEAP` and every placed
/// `HostTexture` (declared after `HostTexture::texture` so every placed
/// `ID3D12Resource` drops before its parent `ID3D12Heap`).
#[cfg(windows)]
struct Pool2Heap {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    section: usize,
    size: u64,
    tier: u32,
    active: std::sync::Mutex<Pool2AliasTracker>,
}

// SAFETY: `ID3D12Heap` is free-threaded; lifetime is governed by `Arc` + `host::retire`.
#[cfg(windows)]
unsafe impl Send for Pool2Heap {}
#[cfg(windows)]
unsafe impl Sync for Pool2Heap {}

#[cfg(windows)]
impl Drop for Pool2Heap {
    fn drop(&mut self) {
        POOL2_LIVE_HEAP_BYTES.fetch_sub(self.size, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Lazy single `DEFAULT` heap for contiguous Pool-2 RT/DS/UAV textures.
#[cfg(windows)]
static POOL2_HEAP: std::sync::Mutex<Option<std::sync::Arc<Pool2Heap>>> = std::sync::Mutex::new(None);

/// Live Pool-2 aliased texture count, logical PC bytes, and live backing heap bytes.
#[cfg(windows)]
static POOL2_LIVE_ALIASED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_LIVE_LOGICAL_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_LIVE_HEAP_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_ALIAS_BARRIERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_DISCARDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_DISCARD_BARRIERS_EMITTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_DISCARD_BARRIERS_PRESERVED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_OVERSIZED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_OVERSIZED_MAX_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static POOL2_MAX_TEX_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pool-2 aliasing census counters:
/// `[0]` total placed succeeded, `[1]` total committed fallbacks,
/// `[2]` total contiguous-eligible textures seen (even when disabled),
/// `[3]` total contiguous-eligible logical bytes,
/// `[4]` total scatter/hole/unmapped fallbacks,
/// `[5]` total oversized/out-of-section fallbacks,
/// `[6]` total incompatible/driver-refused fallbacks (depth+UAV twin, MSAA, misaligned, Tier-1 UAV),
/// `[7]` total `fills(desc)` (SRV-only / non-RT/DS/UAV) textures seen in `GpuTransientPool`.
#[cfg(windows)]
static POOL2_COUNTS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Classification of a host texture candidate against Pool 2 (`Segment::GpuTransientPool`).
#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pool2TextureClass {
    NotPool2,
    RtDsUav,
    Filled,
}

#[cfg(windows)]
#[inline]
fn classify_pool2_texture(title_va: usize, seg: crate::wc::Segment, fills_tex: bool) -> Pool2TextureClass {
    if title_va == 0 || seg != crate::wc::Segment::GpuTransientPool {
        Pool2TextureClass::NotPool2
    } else if fills_tex {
        Pool2TextureClass::Filled
    } else {
        Pool2TextureClass::RtDsUav
    }
}

#[cfg(windows)]
#[inline]
fn pool2_census_has_activity(
    aliased_total: u64,
    fallback: u64,
    contiguous_eligible: u64,
    filled_seen: u64,
) -> bool {
    aliased_total > 0 || fallback > 0 || contiguous_eligible > 0 || filled_seen > 0
}

/// Parses `VICTORY_POOL2_ALIAS`.
///
/// Rollback: `VICTORY_POOL2_ALIAS=0`.
/// Default: OFF (`0`, opt-in `=1` for live `bench_fast.ps1` verification).
/// When `VICTORY_POOL2_ALIAS=1`, `list/thin.rs` preserves `+0x490` `UNDEFINED`
/// acquire barriers for Pool-2 aliased textures and emits RX 6800-verified
/// Enhanced `DISCARD` barriers on `Initial`/`Reused` aliasing alongside
/// `HostList` prelude/transition safety; read-only Pool-2 contiguity/size
/// census always runs.
#[cfg(windows)]
fn pool2_alias_enabled_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "true" | "on"))
}

/// Whether Pool-2 native `DEFAULT` heap aliasing is enabled (`VICTORY_POOL2_ALIAS`).
#[cfg(windows)]
pub(crate) fn pool2_alias_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pool2_alias_enabled_from(std::env::var("VICTORY_POOL2_ALIAS").ok().as_deref()))
}

/// O(1) check whether title resource `this` is backed by (or eligible for lazy
/// realization into) `Pool2Heap`. Returns `false` immediately with zero extra
/// work when `enabled == false` (`VICTORY_POOL2_ALIAS=0`).
#[cfg(windows)]
#[inline]
pub(crate) fn is_pool2_aliased_for(this: This, enabled: bool) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !enabled || this.is_null() {
        return false;
    }
    let r = resource(this);
    match r.host.pool2_state.load(Relaxed) {
        POOL2_STATE_ALIASED => true,
        POOL2_STATE_NOT_ALIASED => false,
        _ => {
            r.desc.dimension != BUFFER
                && !fills(&r.desc)
                && !r.host.refused.load(Relaxed)
                && crate::wc::segment(r.data() as usize) == crate::wc::Segment::GpuTransientPool
        }
    }
}

/// O(1) check whether title resource `this` is backed by `Pool2Heap` when
/// `VICTORY_POOL2_ALIAS=1` (returns `false` immediately when `VICTORY_POOL2_ALIAS=0`).
#[cfg(windows)]
#[inline]
#[allow(dead_code)]
pub(crate) fn is_pool2_aliased(this: This) -> bool {
    is_pool2_aliased_for(this, pool2_alias_enabled())
}

/// Increments the count of Pool-2 `UNDEFINED` acquire barriers preserved by
/// `list/thin.rs` (instead of stripped by the `sb == 0 && ab == NO_ACCESS` filter).
#[cfg(windows)]
#[inline]
pub(crate) fn record_pool2_discard_preserved() {
    POOL2_DISCARD_BARRIERS_PRESERVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Increments the count of Pool-2 Enhanced `DISCARD` acquire barriers emitted
/// onto host command lists on `Initial`/`Reused` aliasing.
#[cfg(windows)]
#[inline]
pub(crate) fn record_pool2_discard_emitted() {
    POOL2_DISCARD_BARRIERS_EMITTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(all(windows, test))]
pub(crate) fn pool2_discard_barrier_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        POOL2_DISCARD_BARRIERS_PRESERVED.load(Relaxed),
        POOL2_DISCARD_BARRIERS_EMITTED.load(Relaxed),
    )
}

/// Queries the host D3D12 device's `ResourceHeapTier` (cached once per device).
#[cfg(windows)]
fn resource_heap_tier(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> u32 {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: plain query into our own stack struct.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    if ok.is_ok() { options.ResourceHeapTier.0 as u32 } else { 0 }
}

/// Heap flags for a Pool-2 `DEFAULT` heap given `ResourceHeapTier` and whether
/// the candidate texture is an RT/DS texture (`Tier >= 2` allows RT, DS, and
/// UAV-only textures in one heap; `Tier == 1` only allows RT/DS textures).
#[cfg(windows)]
fn pool2_heap_flags_for_tier(
    tier: u32,
    is_rt_or_ds: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAGS> {
    use windows::Win32::Graphics::Direct3D12::*;
    if tier >= D3D12_RESOURCE_HEAP_TIER_2.0 as u32 {
        Some(D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES)
    } else if tier == 1 && is_rt_or_ds {
        Some(D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES)
    } else {
        None
    }
}

/// Pure placement decision for a Pool-2 (`Segment::GpuTransientPool`) texture.
#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pool2Decision {
    NotPool2,
    Place {
        section: usize,
        section_bytes: u64,
        phys_offset: u64,
        pc_size: u64,
    },
    DisabledEligible {
        pc_size: u64,
    },
    FallbackScattered,
    FallbackOversized,
    FallbackIncompatible,
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn plan_pool2_placement(
    in_pool2: bool,
    is_rt_ds_uav: bool,
    is_depth_uav_twin: bool,
    sample_count: u32,
    is_rt_or_ds: bool,
    console_bytes: Option<u64>,
    pc_size: u64,
    pc_alignment: u64,
    cover: crate::inplace::Cover,
    section_bytes: Option<u64>,
    heap_tier: u32,
    enabled: bool,
) -> Pool2Decision {
    if !in_pool2 || !is_rt_ds_uav {
        return Pool2Decision::NotPool2;
    }
    if is_depth_uav_twin
        || sample_count > 1
        || pc_size == 0
        || pc_size == u64::MAX
        || pool2_heap_flags_for_tier(heap_tier, is_rt_or_ds).is_none()
    {
        return Pool2Decision::FallbackIncompatible;
    }
    let Some(console_bytes) = console_bytes.filter(|&b| b > 0) else {
        return Pool2Decision::FallbackIncompatible;
    };
    let crate::inplace::Cover::Run(section, phys_offset) = cover else {
        return Pool2Decision::FallbackScattered;
    };
    let Some(section_bytes) = section_bytes.filter(|&b| b >= KIB_64) else {
        return Pool2Decision::FallbackIncompatible;
    };
    let Some(heap_bytes) = pool2_scaled_heap_bytes(section_bytes).filter(|&b| b <= MAX_POOL2_HEAP_BYTES) else {
        return Pool2Decision::FallbackIncompatible;
    };
    let align = pc_alignment.max(KIB_64);
    if !align.is_power_of_two() || !phys_offset.is_multiple_of(KIB_64) {
        return Pool2Decision::FallbackIncompatible;
    }
    let Some((_, pc_offset, pc_slot_bytes)) = pool2_slot_span(phys_offset, console_bytes, section_bytes) else {
        return Pool2Decision::FallbackOversized;
    };
    if !pc_offset.is_multiple_of(align) {
        return Pool2Decision::FallbackIncompatible;
    }
    let fits = pc_size <= pc_slot_bytes
        && pc_offset
            .checked_add(pc_size)
            .is_some_and(|end| end <= heap_bytes);
    if !fits {
        return Pool2Decision::FallbackOversized;
    }
    if !enabled {
        return Pool2Decision::DisabledEligible { pc_size };
    }
    Pool2Decision::Place {
        section,
        section_bytes: heap_bytes,
        phys_offset: pc_offset,
        pc_size,
    }
}

/// Retires the cached Pool-2 `DEFAULT` heap on a Pool-2 teardown/rebuild
/// (`VirtualFree` of a >=64 MiB `GpuTransientPool` span). Any still-live
/// placed `HostTexture` holds its own `Arc<Pool2Heap>` until its GPU fence ends.
#[cfg(windows)]
fn maybe_retire_pool2_heap(at: usize, len: usize) {
    if POOL2_LIVE_HEAP_BYTES.load(std::sync::atomic::Ordering::Relaxed) == 0
        || len < (64 << 20)
        || crate::wc::segment(at) != crate::wc::Segment::GpuTransientPool
    {
        return;
    }
    let old = POOL2_HEAP.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(old) = old {
        tracing::info!(
            at = format_args!("{at:#x}"),
            len_mb = len >> 20,
            heap_mb = old.size >> 20,
            "retiring Pool-2 aliased DEFAULT heap after Pool-2 VA unmap/rebuild"
        );
        crate::host::retire(old);
    }
}

#[cfg(windows)]
fn get_or_create_pool2_heap(
    host: &crate::host::Host,
    section: usize,
    section_bytes: u64,
    tier: u32,
) -> Option<std::sync::Arc<Pool2Heap>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    let heap_size = section_bytes.checked_next_multiple_of(KIB_64)?;
    if heap_size == 0 || heap_size > MAX_POOL2_HEAP_BYTES {
        return None;
    }
    {
        let slot = POOL2_HEAP.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = slot.as_ref()
            && existing.section == section
            && existing.size == heap_size
            && existing.tier == tier
        {
            return Some(std::sync::Arc::clone(existing));
        }
    }
    let base_flags = pool2_heap_flags_for_tier(tier, true)?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: base_flags | crate::host::not_resident(),
    };
    let mut raw_heap: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation on the live host device.
    if let Err(e) = unsafe { host.device.CreateHeap(&desc, &mut raw_heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, heap_mb = heap_size >> 20, tier, "no Pool-2 aliased DEFAULT heap");
        return None;
    }
    let raw_heap = raw_heap?;
    if let Err(e) = crate::host::resident(&host.device, &raw_heap).and_then(|()| crate::host::mapped(&host.device)) {
        tracing::warn!(error = %e, heap_mb = heap_size >> 20, "Pool-2 aliased DEFAULT heap is not resident");
        return None;
    }
    crate::host::name(&raw_heap, || {
        format!("pool2 aliased DEFAULT heap ({} MiB, tier {tier})", heap_size >> 20)
    });
    POOL2_LIVE_HEAP_BYTES.fetch_add(heap_size, Relaxed);
    let created = std::sync::Arc::new(Pool2Heap {
        heap: raw_heap,
        section,
        size: heap_size,
        tier,
        active: std::sync::Mutex::new(Pool2AliasTracker::default()),
    });
    let mut slot = POOL2_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = slot.as_ref()
        && existing.section == section
        && existing.size == heap_size
        && existing.tier == tier
    {
        // Another worker raced and initialized the same heap first; drop ours.
        let keep = std::sync::Arc::clone(existing);
        drop(slot);
        drop(created);
        return Some(keep);
    }
    let old = slot.replace(std::sync::Arc::clone(&created));
    drop(slot);
    if let Some(old) = old {
        crate::host::retire(old);
    }
    tracing::info!(
        section = format_args!("{section:#x}"),
        pool2_heap_mb = heap_size >> 20,
        tier,
        "created lazy Pool-2 aliased DEFAULT heap"
    );
    Some(created)
}

/// Logs Pool-2 aliasing statistics cleanly (throttled to 15 s) from
/// `let_go_idle()` (always active on release builds), `idle_census()`
/// (`VICTORY_CARD_CENSUS=1`), and `targets_census()` (diagnostics builds).
#[cfg(windows)]
fn log_pool2_census() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST_LOG_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let aliased_total = POOL2_COUNTS[0].load(Relaxed);
    let fallback = POOL2_COUNTS[1].load(Relaxed);
    let contiguous_eligible = POOL2_COUNTS[2].load(Relaxed);
    let pool2_filled_seen = POOL2_COUNTS[7].load(Relaxed);
    if !pool2_census_has_activity(aliased_total, fallback, contiguous_eligible, pool2_filled_seen) {
        return;
    }
    let now = crate::host::now_ms();
    let prev = LAST_LOG_MS.load(Relaxed);
    if prev != 0 && now.saturating_sub(prev) < 15_000 {
        return;
    }
    if LAST_LOG_MS.compare_exchange(prev, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let pool2_aliased = POOL2_LIVE_ALIASED.load(Relaxed);
    let live_logical = POOL2_LIVE_LOGICAL_BYTES.load(Relaxed);
    let live_heap = POOL2_LIVE_HEAP_BYTES.load(Relaxed);
    let pool2_saved_mb = live_logical.saturating_sub(live_heap) >> 20;
    let pool2_heap_mb = live_heap >> 20;
    let pool2_logical_mb = live_logical >> 20;
    let pool2_contiguous_mb = POOL2_COUNTS[3].load(Relaxed) >> 20;
    let pool2_scattered = POOL2_COUNTS[4].load(Relaxed);
    let pool2_oversized = POOL2_COUNTS[5].load(Relaxed);
    let pool2_oversized_mb = POOL2_OVERSIZED_BYTES.load(Relaxed) >> 20;
    let pool2_oversized_max_kb = POOL2_OVERSIZED_MAX_BYTES.load(Relaxed) >> 10;
    let pool2_max_tex_kb = POOL2_MAX_TEX_BYTES.load(Relaxed) >> 10;
    let pool2_heap_scale_pct = (POOL2_SCALE_NUM * 100) / POOL2_SCALE_DEN;
    let pool2_incompatible = POOL2_COUNTS[6].load(Relaxed);
    let pool2_alias_barriers = POOL2_ALIAS_BARRIERS.load(Relaxed);
    let pool2_discards = POOL2_DISCARDS.load(Relaxed);
    let pool2_discard_barriers_emitted = POOL2_DISCARD_BARRIERS_EMITTED.load(Relaxed);
    let pool2_discard_barriers_preserved = POOL2_DISCARD_BARRIERS_PRESERVED.load(Relaxed);
    let enabled = pool2_alias_enabled();
    tracing::info!(
        enabled,
        pool2_aliased,
        pool2_aliased_total = aliased_total,
        pool2_fallback = fallback,
        pool2_saved_mb,
        pool2_heap_mb,
        pool2_heap_scale_pct,
        pool2_logical_mb,
        pool2_contiguous_eligible = contiguous_eligible,
        pool2_contiguous_mb,
        pool2_scattered,
        pool2_oversized,
        pool2_oversized_mb,
        pool2_oversized_max_kb,
        pool2_max_tex_kb,
        pool2_incompatible,
        pool2_filled_seen,
        pool2_alias_barriers,
        pool2_discards,
        pool2_discard_barriers_emitted,
        pool2_discard_barriers_preserved,
        "pool2 aliasing census"
    );
    if enabled {
        static LAST_ACTIVE_LOG_MS: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let prev_active = LAST_ACTIVE_LOG_MS.load(Relaxed);
        if (prev_active == 0 || now.saturating_sub(prev_active) >= 30_000)
            && LAST_ACTIVE_LOG_MS
                .compare_exchange(prev_active, now, Relaxed, Relaxed)
                .is_ok()
        {
            tracing::info!(
                pool2_aliased_tex = pool2_aliased,
                pool2_discard_barriers_emitted,
                pool2_discard_barriers_preserved,
                pool2_logical_mb,
                pool2_heap_mb,
                pool2_vram_saved_mb = pool2_saved_mb,
                "pool2 active aliasing telemetry"
            );
        }
    }
}

/// Attempts safe Pool-2 (`Segment::GpuTransientPool`) `CreatePlacedResource`
/// placement on the lazy `DEFAULT` heap for contiguous RT/DS/UAV textures,
/// cleanly returning `None` so callers fall back to `CreateCommittedResource`
/// for scatter-mapped, oversized, depth+UAV-twin, MSAA, or disabled textures.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn try_place_pool2_texture(
    host: &crate::host::Host,
    title_va: usize,
    console_desc: &ResourceDesc,
    pc_desc: &ResourceDesc,
    state: u32,
    clear_value: Option<&[u32; 5]>,
    enabled: bool,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, std::sync::Arc<Pool2Heap>, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    if title_va == 0 || crate::wc::segment(title_va) != crate::wc::Segment::GpuTransientPool {
        return None;
    }
    const TARGET_OR_DEPTH: u32 = 3;
    const DEPTH_AND_UNORDERED: u32 = 6;
    let is_rt_ds_uav = !fills(console_desc);
    if !is_rt_ds_uav {
        return None;
    }
    let console_bytes = footprint(console_desc).map(|f| f.size);
    // SAFETY: `ResourceDesc` matches `D3D12_RESOURCE_DESC` layout (56 bytes).
    let pc_info = unsafe {
        let d3d_desc = std::ptr::from_ref(pc_desc).cast::<D3D12_RESOURCE_DESC>().read();
        host.device.GetResourceAllocationInfo(0, &[d3d_desc])
    };
    if pc_info.SizeInBytes > 0 && pc_info.SizeInBytes != u64::MAX {
        POOL2_MAX_TEX_BYTES.fetch_max(pc_info.SizeInBytes, Relaxed);
    }
    let cover = match console_bytes.and_then(|b| usize::try_from(b).ok()).filter(|&b| b > 0) {
        Some(len) => crate::inplace::cover(title_va, len),
        None => crate::inplace::Cover::None,
    };
    let section_bytes = match cover {
        crate::inplace::Cover::Run(section, _) => crate::inplace::section_info(section).map(|(b, _)| b),
        _ => None,
    };
    static TIER: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let tier = *TIER.get_or_init(|| resource_heap_tier(&host.device));
    let decision = plan_pool2_placement(
        true,
        is_rt_ds_uav,
        (console_desc.flags & DEPTH_AND_UNORDERED) == DEPTH_AND_UNORDERED,
        pc_desc.sample_count,
        (pc_desc.flags & TARGET_OR_DEPTH) != 0,
        console_bytes,
        pc_info.SizeInBytes,
        pc_info.Alignment,
        cover,
        section_bytes,
        tier,
        enabled,
    );
    match decision {
        Pool2Decision::NotPool2 => None,
        Pool2Decision::DisabledEligible { pc_size } => {
            POOL2_COUNTS[2].fetch_add(1, Relaxed);
            POOL2_COUNTS[3].fetch_add(pc_size, Relaxed);
            POOL2_COUNTS[1].fetch_add(1, Relaxed);
            None
        }
        Pool2Decision::FallbackScattered => {
            POOL2_COUNTS[1].fetch_add(1, Relaxed);
            POOL2_COUNTS[4].fetch_add(1, Relaxed);
            None
        }
        Pool2Decision::FallbackOversized => {
            POOL2_COUNTS[1].fetch_add(1, Relaxed);
            POOL2_COUNTS[5].fetch_add(1, Relaxed);
            if pc_info.SizeInBytes != u64::MAX {
                POOL2_OVERSIZED_BYTES.fetch_add(pc_info.SizeInBytes, Relaxed);
                POOL2_OVERSIZED_MAX_BYTES.fetch_max(pc_info.SizeInBytes, Relaxed);
            }
            None
        }
        Pool2Decision::FallbackIncompatible => {
            POOL2_COUNTS[1].fetch_add(1, Relaxed);
            POOL2_COUNTS[6].fetch_add(1, Relaxed);
            None
        }
        Pool2Decision::Place {
            section,
            section_bytes,
            phys_offset,
            pc_size,
        } => {
            POOL2_COUNTS[2].fetch_add(1, Relaxed);
            POOL2_COUNTS[3].fetch_add(pc_size, Relaxed);
            let Some(pool2_heap) = get_or_create_pool2_heap(host, section, section_bytes, tier) else {
                POOL2_COUNTS[1].fetch_add(1, Relaxed);
                POOL2_COUNTS[6].fetch_add(1, Relaxed);
                return None;
            };
            let initial_state = D3D12_RESOURCE_STATES(
                crate::host::legal_for(pc_desc.flags, crate::host::texture_state(state)) as i32,
            );
            let clear_ptr = clear_value
                .filter(|_| (pc_desc.flags & TARGET_OR_DEPTH) != 0)
                .map(|v| std::ptr::from_ref(v).cast());
            let mut texture: Option<ID3D12Resource> = None;
            // SAFETY: `pool2_heap` is a resident DEFAULT heap of `section_bytes`;
            // `phys_offset` and `pc_size` were validated aligned and in-bounds above.
            let made = unsafe {
                host.device.CreatePlacedResource(
                    &pool2_heap.heap,
                    phys_offset,
                    std::ptr::from_ref(pc_desc).cast(),
                    initial_state,
                    clear_ptr,
                    &mut texture,
                )
            };
            match (made, texture) {
                (Ok(()), Some(t)) => {
                    POOL2_COUNTS[0].fetch_add(1, Relaxed);
                    crate::host::name(&t, || {
                        format!(
                            "pool2 aliased texture {}x{} f{} flags {:#x} +{:#x}",
                            pc_desc.width, pc_desc.height, pc_desc.format, pc_desc.flags, phys_offset
                        )
                    });
                    Some((t, pool2_heap, phys_offset, pc_size))
                }
                (Err(e), _) => {
                    POOL2_COUNTS[1].fetch_add(1, Relaxed);
                    POOL2_COUNTS[6].fetch_add(1, Relaxed);
                    tracing::warn!(
                        error = %e,
                        va = format_args!("{title_va:#x}"),
                        phys_offset = format_args!("{phys_offset:#x}"),
                        pc_size,
                        desc = ?pc_desc,
                        "Pool-2 CreatePlacedResource failed; falling back to committed"
                    );
                    None
                }
                (Ok(()), None) => {
                    POOL2_COUNTS[1].fetch_add(1, Relaxed);
                    POOL2_COUNTS[6].fetch_add(1, Relaxed);
                    None
                }
            }
        }
    }
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
fn host_texture_for(
    title_va: usize,
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<(
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    Option<u32>,
    Option<(std::sync::Arc<Pool2Heap>, u64, u64)>,
)> {
    host_texture_as(title_va, desc, state, clear, false)
}

/// [`host_texture_for`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`). Returns `(resource, pool_block, pool2_placed)`.
#[cfg(windows)]
fn host_texture_as(
    title_va: usize,
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<(
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    Option<u32>,
    Option<(std::sync::Arc<Pool2Heap>, u64, u64)>,
)> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let is_filled = fills(desc);
    let pool2_class = if !reserved && title_va != 0 {
        classify_pool2_texture(title_va, crate::wc::segment(title_va), is_filled)
    } else {
        Pool2TextureClass::NotPool2
    };
    if pool2_class == Pool2TextureClass::Filled {
        POOL2_COUNTS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    if !reserved
        && is_filled
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
    {
        // SAFETY: the description has the host layout, as below.
        if let Some((t, block)) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        } {
            crate::host::name(&t, || {
                format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
            });
            return Some((t, Some(block), None));
        }
        // When VRAM is already in reuse-only territory (>=93% budget) and the
        // texture did not fit in any existing pool block, never fall through to
        // `CreateCommittedResource` and push WDDM over budget.
        if crate::pool::on()
            && host
                .video_memory()
                .is_some_and(|[budget, used, ..]| budget > 0 && used >= budget / 100 * 93)
        {
            return None;
        }
    }
    if pool2_class == Pool2TextureClass::RtDsUav
        && let Some((t, pool2_heap, phys_offset, pc_size)) = try_place_pool2_texture(
            host,
            title_va,
            desc,
            &d,
            state,
            clear_value.as_ref(),
            pool2_alias_enabled(),
        )
    {
        return Some((t, None, Some((pool2_heap, phys_offset, pc_size))));
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    if let Err(e) = &made {
        if !reserved {
            crate::residency::allocation_error(e);
            tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
        } else {
            tracing::debug!(error = %e, desc = ?d, "reserved texture unsupported; falling back to pooled/committed");
        }
    }
    if !reserved
        && made.is_ok()
        && let Some(t) = &texture
        && let Err(e) =
            crate::host::resident(&host.device, t).and_then(|()| crate::host::mapped(&host.device))
    {
        tracing::warn!(error = %e, desc = ?d, "host texture not resident");
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
    }
    texture.map(|t| (t, None, None))
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::host::host().and_then(|h| h.video_memory())));
        if changed {
            crate::descriptor::host::levels_changed_after(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed_after(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    #[cfg(windows)]
    let initial_pool2_state = if desc.dimension == BUFFER || fills(&desc) {
        POOL2_STATE_NOT_ALIASED
    } else {
        let backing_ptr = match &backing {
            Backing::Committed(memory) => memory.ptr.as_ptr() as usize,
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*(*heap).cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(*offset as usize) as usize
            },
            Backing::Address(at) => *at as usize,
        };
        if crate::wc::segment(backing_ptr) == crate::wc::Segment::GpuTransientPool {
            POOL2_STATE_UNKNOWN
        } else {
            POOL2_STATE_NOT_ALIASED
        }
    };
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::RwLock::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            reduced: std::sync::atomic::AtomicU32::new(0),
            pool_block: std::sync::atomic::AtomicU32::new(u32::MAX),
            pool2_state: std::sync::atomic::AtomicU8::new(initial_pool2_state),
            checked_at: std::sync::atomic::AtomicU64::new(0),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
            TARGETS_CHANGED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            targets.insert(resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            RESOURCE_EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            crate::texlate::gone(address);
            textures().remove(&address);
            if self.host.placed.load(std::sync::atomic::Ordering::Relaxed) {
                let mut by_addr = PLACED_BY_ADDR.lock().unwrap_or_else(|e| e.into_inner());
                let key = self.data() as u64;
                if let Some(list) = by_addr.get_mut(&key) {
                    list.retain(|&p| p != address);
                    if list.is_empty() {
                        by_addr.remove(&key);
                    }
                }
            }
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    TARGETS_CHANGED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    targets.remove(&at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if self.desc.dimension != BUFFER && made.is_some() {
            crate::descriptor::host::bump_texture_view_epoch();
        }
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind, heap_flags, desc.flags) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    crate::inplace::note_page_pool(address as usize, (pages as usize).saturating_mul(KIB_64 as usize));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)).and_then(Option::take) {
        Some((address, pages)) => {
            crate::inplace::forget_page_pool(address as usize, (pages as usize).saturating_mul(KIB_64 as usize));
            S_OK
        }
        None => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
const PLACED_SHARDS: usize = 64;

#[cfg(windows)]
fn placed_shards() -> &'static [std::sync::RwLock<std::collections::HashMap<(u64, [u32; 14]), usize>>; PLACED_SHARDS] {
    static SHARDS: std::sync::OnceLock<
        [std::sync::RwLock<std::collections::HashMap<(u64, [u32; 14]), usize>>; PLACED_SHARDS],
    > = std::sync::OnceLock::new();
    SHARDS.get_or_init(|| std::array::from_fn(|_| std::sync::RwLock::new(std::collections::HashMap::new())))
}

#[cfg(windows)]
#[inline]
fn placed_shard(address: u64) -> &'static std::sync::RwLock<std::collections::HashMap<(u64, [u32; 14]), usize>> {
    let idx = ((address >> 12) ^ (address >> 24)) as usize & (PLACED_SHARDS - 1);
    &placed_shards()[idx]
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. At most
/// [`twin_room`] entries: past that, new twins go uncounted.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`PLACED_RAW`] holding `len` entries takes one more.
#[cfg(all(windows, feature = "diagnostics"))]
fn twin_room(len: usize) -> bool {
    len < 65_536
}

/// Counts in [`PLACED_TWINS`] a placed texture at `address` asked for with
/// the filler words `raw` when another set of them was seen for `key`.
#[cfg(all(windows, feature = "diagnostics"))]
fn count_twin(address: u64, raw: &[u32; 14], key: &[u32; 14]) {
    if raw == key {
        return;
    }
    let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
    if !twin_room(seen.len()) || !seen.insert((address, *raw)) {
        return;
    }
    let others = seen
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .filter(|(_, r)| without_filler(r) == *key);
    if others.count() > 1 {
        PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `desc` with words 1 and 13, the filler of its layout, zeroed: what the
/// title leaves there is not part of what a texture is ([`texture_at`]).
/// The padding of [`ResourceDesc`] after `dimension` and after `flags`.
#[cfg(windows)]
pub(crate) fn without_filler(desc: &[u32; 14]) -> [u32; 14] {
    let mut d = *desc;
    d[1] = 0;
    d[13] = 0;
    d
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = placed_shard(address).read().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner())
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    if address == 0 {
        return None;
    }
    // The registry owns one permanent title object per placed allocation.
    // Cache that identity only. Host copies, residency and view mip ranges
    // are still checked at use. Comparing the raw words also preserves the
    // filler diagnostics for each new description.
    type Entry = (u64, [u32; 14], usize);
    thread_local! {
        static RECENT: [std::cell::Cell<Entry>; 512] =
            const { [const { std::cell::Cell::new((0, [0; 14], 0)) }; 512] };
    }
    let slot = ((address >> 8) ^ (address >> 16) ^ (address >> 24)) as usize & 511;
    let (old_address, old_desc, object) = RECENT.with(|cache| cache[slot].get());
    if address == old_address && *desc == old_desc {
        return Some(object as This);
    }
    let object = lookup_placed_texture(address, desc)?;
    RECENT.with(|cache| cache[slot].set((address, *desc, object as usize)));
    Some(object)
}

#[cfg(windows)]
fn lookup_placed_texture(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    #[cfg(feature = "diagnostics")]
    count_twin(address, desc, &key);
    let desc = &key;
    let shard = placed_shard(address);
    if let Some(&r) = shard.read().unwrap_or_else(|e| e.into_inner()).get(&(address, *desc)) {
        return Some(r as This);
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    PLACED_BY_ADDR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(address)
        .or_default()
        .push(out as usize);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(all(windows, test))]
pub(crate) fn test_pool2_texture(pool2_aliased: bool, flags: u32) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28, // R8G8B8A8_UNORM
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    resource(out).host.pool2_state.store(
        if pool2_aliased {
            POOL2_STATE_ALIASED
        } else {
            POOL2_STATE_NOT_ALIASED
        },
        std::sync::atomic::Ordering::Relaxed,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None).unwrap();
        let depth_view = host
            .dsv(
                host_depth,
                Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT(45),
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
            )
            .unwrap();
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour.handle, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour.handle), false, Some(&depth_view.handle));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    #[cfg(windows)]
    #[test]
    fn placed_lookup_checks_the_description_on_cached_address_hits() {
        let backing = Box::leak(Box::new([0u8; 4096]));
        let address = backing.as_ptr() as u64;
        let mut desc = [3, 0, 0, 0, 16, 0, 16, 0x1_0001, 42, 1, 0, 0, 4, 0];
        let first = texture_at(address, &desc).unwrap();
        assert_eq!(texture_at(address, &desc), Some(first));
        desc[4] = 8;
        assert_ne!(texture_at(address, &desc).unwrap(), first);
        desc[4] = 16;
        assert_eq!(texture_at(address, &desc), Some(first));
        assert!(texture_at(0, &desc).is_none());
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// The filler words of a placed texture's description change neither
    /// its size nor what is remembered of it.
    #[cfg(windows)]
    #[test]
    fn placed_sizes_leave_out_the_filler() {
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let mut junk = desc;
        junk[1] = 0xdead_beef;
        junk[13] = 0x1234_5678;
        assert_eq!(without_filler(&junk), desc);
        assert_eq!(placed_bytes_from(&desc, 0), placed_bytes(&desc));
        for first in [0, 2] {
            assert_eq!(placed_bytes_from(&junk, first), placed_bytes_from(&desc, first));
        }
        let known = PLACED_SIZES.with(|k| k.borrow().len());
        for first in [0, 2] {
            assert!(placed_bytes_from(&junk, first).is_some());
        }
        assert_eq!(PLACED_SIZES.with(|k| k.borrow().len()), known);
    }

    #[cfg(windows)]
    #[test]
    fn over_cap_and_effective_min_mip_preserved_with_tiled_pool() {
        let make_desc = |side: u32, mips: u16| ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: u64::from(side),
            height: side,
            depth_or_array_size: 1,
            mip_levels: mips,
            format: 98, // BC7_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0x105,
            flags: 0,
        };
        // 4096x4096 BC7 under default VICTORY_TEXTURE_MAX=1024 skips mips 0 and 1.
        assert_eq!(over_cap_for(&make_desc(4096, 13), 1024), 2);
        // Under 95% VRAM pressure (512 cap), skips mips 0..3.
        assert_eq!(over_cap_for(&make_desc(4096, 13), 512), 3);
        // 2048x2048 under 1024 cap skips mip 0.
        assert_eq!(over_cap_for(&make_desc(2048, 12), 1024), 1);
        // 1024x1024 and 512x512 under 1024 cap skip 0 mips.
        assert_eq!(over_cap_for(&make_desc(1024, 11), 1024), 0);
        assert_eq!(over_cap_for(&make_desc(512, 10), 1024), 0);
        // Uncapped (0) skips 0 mips.
        assert_eq!(over_cap_for(&make_desc(4096, 13), 0), 0);

        // `effective_min_mip` respects both `reduced` (`VICTORY_PRESSURE_LEVELS`)
        // and `over_cap` on a placed 4096x4096 texture while `held_only()` stays ON.
        let backing = Box::leak(Box::new([0u8; 4096]));
        let desc = [3u32, 0, 0, 0, 4096, 0, 4096, 0xd_0001, 98, 1, 0, 0x105, 0, 0];
        let tex = texture_at(backing.as_ptr() as u64, &desc).unwrap();
        let cap0 = over_cap(&resource(tex).desc);
        assert_eq!(effective_min_mip(tex, 0), cap0);
        assert_eq!(effective_min_mip(tex, 4), 4.max(cap0));
        reduce_levels(backing.as_ptr() as u64, &desc, 2);
        assert_eq!(effective_min_mip(tex, 0), 2u32.max(cap0));
        assert_eq!(effective_min_mip(tex, 3), 5u32.max(cap0));
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn placed_twins_stop_at_the_cap() {
        assert!(twin_room(0));
        assert!(twin_room(65_535));
        assert!(!twin_room(65_536));
    }

    #[cfg(windows)]
    #[test]
    fn pool2_alias_planning_contiguity_scatter_and_rollback() {
        use crate::inplace::Cover;
        const POOL2_PHYS: u64 = 297 << 20;
        const TEX_BYTES: u64 = 4 << 20;

        // Rollback (`VICTORY_POOL2_ALIAS=0`) and default-off policy vs opt-in (`=1`).
        assert!(!pool2_alias_enabled_from(Some("0")));
        assert!(!pool2_alias_enabled_from(Some("false")));
        assert!(!pool2_alias_enabled_from(Some("off")));
        assert!(!pool2_alias_enabled_from(None));
        assert!(pool2_alias_enabled_from(Some("1")));
        assert!(pool2_alias_enabled_from(Some("true")));
        assert!(pool2_alias_enabled_from(Some("on")));

        let scaled_pool2 = pool2_scaled_heap_bytes(POOL2_PHYS).unwrap();
        let scaled_off = pool2_scaled_offset(0x20_0000).unwrap();
        assert_eq!(scaled_pool2, 371 * (1 << 20) + 256 * (1 << 10)); // 297 MiB * 5/4 = 371.25 MiB
        assert_eq!(scaled_off, 0x28_0000); // 2 MiB * 5/4 = 2.5 MiB

        // (a) Contiguous Pool-2 physical run -> Place at monotonic 5/4 scaled offset.
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                1,
                true,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::Place {
                section: 0x1234,
                section_bytes: scaled_pool2,
                phys_offset: scaled_off,
                pc_size: TEX_BYTES,
            }
        );

        // (a2) RX 6800 DCC/HTILE metadata overhead (+64..+512 KiB, <= 1.25x) is admitted cleanly!
        let rt_1080_console = 8640 * (1 << 10);
        let rt_1080_pc = 8704 * (1 << 10); // +64 KiB DCC on RX 6800
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                1,
                true,
                Some(rt_1080_console),
                rt_1080_pc,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::Place {
                section: 0x1234,
                section_bytes: scaled_pool2,
                phys_offset: scaled_off,
                pc_size: rt_1080_pc,
            }
        );

        // (b) `VICTORY_POOL2_ALIAS=0` rollback on the exact same contiguous texture ->
        // DisabledEligible (clean committed fallback, still counted in census).
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                1,
                true,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                2,
                false,
            ),
            Pool2Decision::DisabledEligible { pc_size: TEX_BYTES }
        );

        // Non-contiguous scatter / holes / unmapped -> FallbackScattered.
        for cover in [Cover::Scattered, Cover::Holes, Cover::None] {
            assert_eq!(
                plan_pool2_placement(
                    true,
                    true,
                    false,
                    1,
                    true,
                    Some(TEX_BYTES),
                    TEX_BYTES,
                    KIB_64,
                    cover,
                    Some(POOL2_PHYS),
                    2,
                    true,
                ),
                Pool2Decision::FallbackScattered
            );
        }

        // Stand-in / oversized PC footprint (`pc_size > console_bytes`) -> FallbackOversized.
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                1,
                true,
                Some(TEX_BYTES),
                TEX_BYTES * 2,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::FallbackOversized
        );

        // Offset + size past physical section end -> FallbackOversized.
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                1,
                true,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, POOL2_PHYS - KIB_64),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::FallbackOversized
        );

        // Depth+UAV twin, MSAA, misaligned offset, and Tier-1 UAV-only -> FallbackIncompatible.
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                true,
                1,
                true,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::FallbackIncompatible
        );
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                4,
                true,
                Some(TEX_BYTES),
                TEX_BYTES,
                MIB_4,
                Cover::Run(0x1234, 0x40_0000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::FallbackIncompatible
        );
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                1,
                true,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, 0x1000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::FallbackIncompatible
        );
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                1,
                false,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                1,
                true,
            ),
            Pool2Decision::FallbackIncompatible
        );
        // Tier-2 allows UAV-only textures in the single Pool-2 heap.
        assert_eq!(
            plan_pool2_placement(
                true,
                true,
                false,
                1,
                false,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::Place {
                section: 0x1234,
                section_bytes: scaled_pool2,
                phys_offset: scaled_off,
                pc_size: TEX_BYTES,
            }
        );

        // Non-Pool-2 or CPU-filled textures are ignored (`NotPool2`).
        assert_eq!(
            plan_pool2_placement(
                false,
                true,
                false,
                1,
                true,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::NotPool2
        );
        assert_eq!(
            plan_pool2_placement(
                true,
                false,
                false,
                1,
                false,
                Some(TEX_BYTES),
                TEX_BYTES,
                KIB_64,
                Cover::Run(0x1234, 0x20_0000),
                Some(POOL2_PHYS),
                2,
                true,
            ),
            Pool2Decision::NotPool2
        );
    }

    #[cfg(windows)]
    #[test]
    fn pool2_texture_census_classification_and_activity() {
        use crate::wc::Segment;

        // Default OFF until aliasing barriers are wired; explicit `=1` opts in.
        assert!(!pool2_alias_enabled_from(None));
        assert!(!pool2_alias_enabled_from(Some("0")));
        assert!(pool2_alias_enabled_from(Some("1")));

        // Pool-2 VA (`0xac2420000..0xb322d0000`) tagged `GpuTransientPool`.
        let pool2_va = 0xad0a_f0000usize;
        assert_eq!(
            classify_pool2_texture(pool2_va, Segment::GpuTransientPool, false),
            Pool2TextureClass::RtDsUav
        );
        assert_eq!(
            classify_pool2_texture(pool2_va, Segment::GpuTransientPool, true),
            Pool2TextureClass::Filled
        );
        // Zero VA or non-Pool-2 segment is classified `NotPool2`.
        assert_eq!(
            classify_pool2_texture(0, Segment::GpuTransientPool, false),
            Pool2TextureClass::NotPool2
        );
        assert_eq!(
            classify_pool2_texture(pool2_va, Segment::GpuWriteCombined, false),
            Pool2TextureClass::NotPool2
        );
        assert_eq!(
            classify_pool2_texture(0x5_4e00_0000, Segment::GpuArenaNoCpu, false),
            Pool2TextureClass::NotPool2
        );

        // `pool2_census_has_activity` triggers periodic release logging for any Pool-2 traffic.
        assert!(!pool2_census_has_activity(0, 0, 0, 0));
        assert!(pool2_census_has_activity(0, 1, 0, 0));
        assert!(pool2_census_has_activity(0, 0, 1, 0));
        assert!(pool2_census_has_activity(0, 0, 0, 1));
        assert!(pool2_census_has_activity(1, 0, 0, 0));
    }

    /// Live RX 6800 GPU verification of `CreatePlacedResource` aliasing on a
    /// Tier-2 `DEFAULT` `ID3D12Heap` with `D3D12_RESOURCE_BARRIER_TYPE_ALIASING`,
    /// `DiscardResource`, and `CopyTextureRegion` readback (`texback`-identical).
    #[cfg(windows)]
    #[test]
    fn pool2_live_tier2_heap_aliasing_barrier_and_copy_readback() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU available
        };
        let tier = resource_heap_tier(&host.device);
        let Some(heap_flags) = pool2_heap_flags_for_tier(tier, true) else {
            return;
        };
        const HEAP_BYTES: u64 = 1 << 20;
        const SIDE: u32 = 64;
        const RGBA8_UNORM: i32 = 28;

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: HEAP_BYTES,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: heap_flags | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation on live device.
        unsafe { host.device.CreateHeap(&heap_desc, &mut heap) }.expect("Tier-2 DEFAULT heap");
        let heap = heap.unwrap();
        crate::host::resident(&host.device, &heap)
            .and_then(|()| crate::host::mapped(&host.device))
            .expect("Pool-2 test heap resident");

        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(SIDE),
            Height: SIDE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(RGBA8_UNORM),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        // SAFETY: plain query on live device.
        let alloc_info = unsafe { host.device.GetResourceAllocationInfo(0, &[tex_desc]) };
        assert!(alloc_info.SizeInBytes > 0 && alloc_info.SizeInBytes <= HEAP_BYTES);

        let clear_a = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT(RGBA8_UNORM),
            Anonymous: D3D12_CLEAR_VALUE_0 {
                Color: [1.0, 0.0, 0.0, 1.0],
            },
        };
        let clear_b = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT(RGBA8_UNORM),
            Anonymous: D3D12_CLEAR_VALUE_0 {
                Color: [0.0, 1.0, 0.5, 1.0],
            },
        };

        // Place TWO render-target textures at the exact same heap offset (0).
        let mut tex_a: Option<ID3D12Resource> = None;
        let mut tex_b: Option<ID3D12Resource> = None;
        // SAFETY: both fit inside `heap` at offset 0.
        unsafe {
            host.device
                .CreatePlacedResource(
                    &heap,
                    0,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    Some(&raw const clear_a),
                    &mut tex_a,
                )
                .expect("placed RT A");
            host.device
                .CreatePlacedResource(
                    &heap,
                    0,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    Some(&raw const clear_b),
                    &mut tex_b,
                )
                .expect("placed RT B");
        }
        let tex_a = tex_a.unwrap();
        let tex_b = tex_b.unwrap();

        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0u32;
        let mut total = 0u64;
        // SAFETY: valid single-subresource footprint query.
        unsafe {
            host.device.GetCopyableFootprints(
                &tex_desc,
                0,
                1,
                0,
                Some(&raw mut footprint),
                Some(&raw mut rows),
                None,
                Some(&raw mut total),
            );
        }
        let pitch = footprint.Footprint.RowPitch as usize;
        let mapped_len = footprint.Offset as usize + pitch * rows as usize;
        let readback_a = host.read_back_buffer(total.max(mapped_len as u64)).unwrap();
        let readback_b = host.read_back_buffer(total.max(mapped_len as u64)).unwrap();
        let rtv_a = host.rtv(Some(&tex_a), None).unwrap();
        let rtv_b = host.rtv(Some(&tex_b), None).unwrap();

        let whole = |tex: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer never released by the copy location.
            pResource: unsafe { std::mem::transmute_copy(tex) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let placed_buf = |buf: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer never released by the copy location.
            pResource: unsafe { std::mem::transmute_copy(buf) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let aliasing_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    // SAFETY: borrowed COM pointers valid for the lifetime of this command list.
                    pResourceBefore: unsafe { std::mem::transmute_copy(&tex_a) },
                    pResourceAfter: unsafe { std::mem::transmute_copy(&tex_b) },
                }),
            },
        };

        let list = host.new_list().unwrap();
        // SAFETY: open command list with live placed resources, RTVs, and readback buffers.
        unsafe {
            let l = &list.list;
            l.DiscardResource(&tex_a, None);
            l.ClearRenderTargetView(rtv_a.handle, &[1.0, 0.0, 0.0, 1.0], None);
            l.ResourceBarrier(&[crate::host::transition(
                &tex_a,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            l.CopyTextureRegion(&placed_buf(&readback_a), 0, 0, 0, &whole(&tex_a), None);

            // Switch active aliased owner at offset 0 from `tex_a` -> `tex_b`.
            l.ResourceBarrier(&[aliasing_barrier]);
            l.DiscardResource(&tex_b, None);
            l.ClearRenderTargetView(rtv_b.handle, &[0.0, 1.0, 0.5, 1.0], None);
            l.ResourceBarrier(&[crate::host::transition(
                &tex_b,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            l.CopyTextureRegion(&placed_buf(&readback_b), 0, 0, 0, &whole(&tex_b), None);
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: plain device-removed status check after synchronous execution.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        let verify = |buf: &ID3D12Resource, expected: [u8; 4]| {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: GPU execution completed; readback buffer holds `mapped_len` bytes.
            unsafe {
                buf.Map(
                    0,
                    Some(&D3D12_RANGE { Begin: 0, End: mapped_len }),
                    Some(&mut ptr),
                )
                .unwrap();
                let data = std::slice::from_raw_parts(ptr.cast::<u8>(), mapped_len);
                for y in 0..SIDE as usize {
                    for x in 0..SIDE as usize {
                        let off = footprint.Offset as usize + y * pitch + x * 4;
                        let px = [data[off], data[off + 1], data[off + 2], data[off + 3]];
                        for c in 0..4 {
                            let diff = px[c].abs_diff(expected[c]);
                            assert!(
                                diff <= 1,
                                "pixel ({x},{y}) channel {c}: got {}, expected {}",
                                px[c],
                                expected[c]
                            );
                        }
                    }
                }
                buf.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            }
        };
        verify(&readback_a, [255, 0, 0, 255]);
        verify(&readback_b, [0, 255, 128, 255]);

        // Drop placed resources before parent heap (exact invariant enforced by `HostTexture`).
        drop(tex_a);
        drop(tex_b);
        drop(heap);
    }

    #[cfg(windows)]
    #[test]
    fn pool2_aliasing_tracker_overlap_reuse_discard_and_default_off() {
        // Hard invariant: `VICTORY_POOL2_ALIAS` stays default OFF (`0`) until live A/B verified.
        assert!(!pool2_alias_enabled_from(None));
        assert!(!pool2_alias_enabled_from(Some("0")));
        assert!(pool2_alias_enabled_from(Some("1")));

        let mut tracker = Pool2AliasTracker::default();
        const MIB: u64 = 1 << 20;

        // First activation of texture A at [0, 4 MiB) -> Initial aliasing barrier required.
        assert_eq!(tracker.acquire(10, 0, 4 * MIB), Pool2AcquireReason::Initial);
        assert!(tracker.is_active(10));
        assert_eq!(tracker.active_count(), 1);

        // Subsequent use of A while sole owner -> AlreadyActive (preserves rendered pixels).
        assert_eq!(tracker.acquire(10, 0, 4 * MIB), Pool2AcquireReason::AlreadyActive);

        // Non-overlapping texture C at [4 MiB, 8 MiB) activates without displacing A.
        assert_eq!(tracker.acquire(20, 4 * MIB, 8 * MIB), Pool2AcquireReason::Initial);
        assert!(tracker.is_active(10));
        assert!(tracker.is_active(20));
        assert_eq!(tracker.active_count(), 2);

        // Overlapping texture B at [0, 2 MiB) displaces A (Reused) while keeping C active.
        assert_eq!(tracker.acquire(30, 0, 2 * MIB), Pool2AcquireReason::Reused);
        assert!(!tracker.is_active(10));
        assert!(tracker.is_active(20));
        assert!(tracker.is_active(30));
        assert_eq!(tracker.active_count(), 2);

        // Re-activating A displaces B (Reused) and still keeps C intact.
        assert_eq!(tracker.acquire(10, 0, 4 * MIB), Pool2AcquireReason::Reused);
        assert!(tracker.is_active(10));
        assert!(tracker.is_active(20));
        assert!(!tracker.is_active(30));

        // Dropping A releases its entry; new texture D at [0, 4 MiB) gets Initial.
        tracker.release(10);
        assert!(!tracker.is_active(10));
        assert_eq!(tracker.acquire(40, 0, 4 * MIB), Pool2AcquireReason::Initial);

        // Discard legality strictly enforces D3D12 state/flag compatibility.
        const ALLOW_RT: u32 = 1;
        const ALLOW_DS: u32 = 2;
        const ALLOW_UAV: u32 = 4;
        const COMMON: u32 = 0;
        const RT: u32 = 0x4;
        const UAV: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const DEPTH_READ: u32 = 0x20;
        const PIXEL_SRV: u32 = 0x80;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;

        assert!(pool2_discard_legal_in_state(ALLOW_RT, RT));
        assert!(pool2_discard_legal_in_state(ALLOW_RT, COPY_DEST));
        assert!(!pool2_discard_legal_in_state(ALLOW_RT, COMMON));
        assert!(!pool2_discard_legal_in_state(ALLOW_RT, PIXEL_SRV));
        assert!(!pool2_discard_legal_in_state(ALLOW_RT, COPY_SOURCE));
        assert!(!pool2_discard_legal_in_state(ALLOW_RT, DEPTH_WRITE));

        assert!(pool2_discard_legal_in_state(ALLOW_DS, DEPTH_WRITE));
        assert!(!pool2_discard_legal_in_state(ALLOW_DS, DEPTH_READ));
        assert!(!pool2_discard_legal_in_state(ALLOW_DS, COPY_DEST));
        assert!(!pool2_discard_legal_in_state(ALLOW_DS, RT));

        assert!(pool2_discard_legal_in_state(ALLOW_UAV, UAV));
        assert!(pool2_discard_legal_in_state(ALLOW_UAV, COPY_DEST));
        assert!(!pool2_discard_legal_in_state(ALLOW_UAV, PIXEL_SRV));
    }

    /// Live RX 6800 GPU test exercising `HostTexture::prepare_pool2_aliasing`,
    /// `pool2_aliasing_barrier`, `pool2_enhanced_discard_barrier`, and
    /// `emit_pool2_acquire_on` on real overlapping Pool-2 `HostTexture`s.
    #[cfg(windows)]
    #[test]
    fn pool2_live_host_texture_aliasing_barrier_generation_and_reuse() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return;
        };
        let tier = resource_heap_tier(&host.device);
        let Some(heap_flags) = pool2_heap_flags_for_tier(tier, true) else {
            return;
        };
        const HEAP_BYTES: u64 = 1 << 20;
        const SIDE: u32 = 64;
        const RGBA8_UNORM: i32 = 28;
        const COMMON: u32 = 0;
        const RT: u32 = 0x4;
        const COPY_SOURCE: u32 = 0x800;

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: HEAP_BYTES,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: heap_flags | crate::host::not_resident(),
        };
        let mut raw_heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation on live device.
        unsafe { host.device.CreateHeap(&heap_desc, &mut raw_heap) }.expect("Pool-2 test heap");
        let raw_heap = raw_heap.unwrap();
        crate::host::resident(&host.device, &raw_heap)
            .and_then(|()| crate::host::mapped(&host.device))
            .expect("Pool-2 test heap resident");
        POOL2_LIVE_HEAP_BYTES.fetch_add(HEAP_BYTES, std::sync::atomic::Ordering::Relaxed);
        let pool2_heap = std::sync::Arc::new(Pool2Heap {
            heap: raw_heap,
            section: 0xdead_beef,
            size: HEAP_BYTES,
            tier,
            active: std::sync::Mutex::new(Pool2AliasTracker::default()),
        });

        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(SIDE),
            Height: SIDE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(RGBA8_UNORM),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        // SAFETY: plain query on live device.
        let alloc_info = unsafe { host.device.GetResourceAllocationInfo(0, &[tex_desc]) };
        let pc_size = alloc_info.SizeInBytes;
        let offset_c = pc_size.next_multiple_of(alloc_info.Alignment.max(KIB_64));
        assert!(offset_c + pc_size <= HEAP_BYTES);

        let place = |off: u64, init_state: u32| -> HostTexture {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: valid placed resource in resident Pool-2 heap.
            unsafe {
                host.device
                    .CreatePlacedResource(
                        &pool2_heap.heap,
                        off,
                        &tex_desc,
                        D3D12_RESOURCE_STATES(init_state as i32),
                        None,
                        &mut res,
                    )
                    .expect("placed Pool-2 texture");
            }
            HostTexture::new_pool2(
                res.unwrap(),
                init_state,
                std::sync::Arc::clone(&pool2_heap),
                off,
                pc_size,
            )
        };

        let host_a = place(0, COMMON);
        let host_b = place(0, RT);
        let host_c = place(offset_c, RT);

        assert!(host_a.pool2_overlaps(&host_b));
        assert!(host_b.pool2_overlaps(&host_a));
        assert!(!host_a.pool2_overlaps(&host_c));
        assert!(!host_a.pool2_overlaps(&host_a));

        // Verify legacy aliasing barrier and Enhanced discard barrier construction.
        // SAFETY: `host_a` stays alive across these assertions.
        unsafe {
            let legacy = host_a.pool2_aliasing_barrier().expect("Pool-2 aliasing barrier");
            assert_eq!(legacy.Type, D3D12_RESOURCE_BARRIER_TYPE_ALIASING);
            assert!(legacy.Anonymous.Aliasing.pResourceBefore.is_none());
            assert!(legacy.Anonymous.Aliasing.pResourceAfter.is_some());

            let enh = pool2_enhanced_discard_barrier(&host_a.texture, RT);
            assert_eq!(enh.SyncBefore, D3D12_BARRIER_SYNC_ALL);
            assert_eq!(enh.AccessBefore, D3D12_BARRIER_ACCESS_NO_ACCESS);
            assert_eq!(enh.LayoutBefore, D3D12_BARRIER_LAYOUT_UNDEFINED);
            assert_eq!(enh.LayoutAfter, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
            assert_eq!(enh.Flags, D3D12_TEXTURE_BARRIER_FLAG_DISCARD);
        }

        // First touch of A in COMMON: aliasing barrier fires, DiscardResource deferred until RT.
        assert_eq!(
            host_a.prepare_pool2_aliasing(COMMON),
            Pool2BarrierAction {
                aliasing: true,
                discard: false
            }
        );
        // Entering RT on A: no second aliasing barrier, deferred DiscardResource fires now!
        assert_eq!(
            host_a.prepare_pool2_aliasing(RT),
            Pool2BarrierAction {
                aliasing: false,
                discard: true
            }
        );
        // Transitioning A to COPY_SOURCE while still active: neither aliasing nor discard.
        assert_eq!(host_a.prepare_pool2_aliasing(COPY_SOURCE), Pool2BarrierAction::NONE);

        // Execute live aliasing transition A -> B -> A through `emit_pool2_acquire_on` on GPU.
        let rtv_b = host.rtv(Some(&host_b.texture), None).unwrap();
        let rtv_a = host.rtv(Some(&host_a.texture), None).unwrap();
        let list = host.new_list().unwrap();
        // SAFETY: open command list; `host_a`, `host_b`, `host_c` outlive execution.
        unsafe {
            let l = &list.list;
            // Activate B at offset 0 (displaces A): emits ALIASING + DiscardResource(B).
            let act_b = host_b.emit_pool2_acquire_on(l, RT);
            assert_eq!(
                act_b,
                Pool2BarrierAction {
                    aliasing: true,
                    discard: true
                }
            );
            l.ClearRenderTargetView(rtv_b.handle, &[0.25, 0.5, 0.75, 1.0], None);

            // Activate non-overlapping C at `offset_c`: emits ALIASING + DiscardResource(C) without displacing B.
            let act_c = host_c.emit_pool2_acquire_on(l, RT);
            assert_eq!(
                act_c,
                Pool2BarrierAction {
                    aliasing: true,
                    discard: true
                }
            );
            assert_eq!(host_b.prepare_pool2_aliasing(RT), Pool2BarrierAction::NONE);

            // Re-activate A at offset 0 (displaces B) in exact D3D12 prelude order:
            // 1. ALIASING(None -> A)  2. Transition(A, COMMON -> RT)  3. DiscardResource(A)
            let act_a2 = host_a.prepare_pool2_aliasing(RT);
            assert_eq!(
                act_a2,
                Pool2BarrierAction {
                    aliasing: true,
                    discard: true
                }
            );
            let alias_a = host_a.pool2_aliasing_barrier().unwrap();
            l.ResourceBarrier(&[
                alias_a,
                crate::host::transition(
                    &host_a.texture,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                ),
            ]);
            l.DiscardResource(&host_a.texture, None);
            l.ClearRenderTargetView(rtv_a.handle, &[1.0, 0.25, 0.0, 1.0], None);
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: plain device-removed status check after synchronous execution.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        drop(host_a);
        drop(host_b);
        drop(host_c);
        assert_eq!(pool2_heap.active.lock().unwrap().active_count(), 0);
        drop(pool2_heap);
    }

    /// Live RX 6800 GPU regression proving that 5/4 monotonic Pool-2 scaling admits
    /// real 360p–4K RT/DS/UAV targets with RDNA2 DCC/HTILE/pitch overhead (+0.4%..+25%)
    /// while preserving strict disjointness between adjacent console spans.
    #[cfg(windows)]
    #[test]
    fn pool2_rx6800_dcc_htile_scaled_admission_and_disjointness() {
        use crate::inplace::Cover;
        use windows::Win32::Graphics::Direct3D12::*;

        // 1. Exhaustive disjointness property proof over adjacent 64 KiB-aligned console spans.
        const POOL2_PHYS: u64 = 297 << 20;
        let sample_sizes = [
            16 * (1 << 10),
            64 * (1 << 10),
            256 * (1 << 10),
            512 * (1 << 10),
            1920 * (1 << 10),
            2040 * (1 << 10),
            8640 * (1 << 10),
            16320 * (1 << 10),
        ];
        for &c1 in &sample_sizes {
            for step in 0..8u64 {
                let p1 = step * KIB_64;
                let p2 = (p1 + c1).next_multiple_of(KIB_64);
                let (h1, o1, slot1) = pool2_slot_span(p1, c1, POOL2_PHYS).unwrap();
                let (h2, o2, slot2) = pool2_slot_span(p2, c1, POOL2_PHYS).unwrap();
                assert_eq!(h1, h2);
                assert!(o1.is_multiple_of(KIB_64) && o2.is_multiple_of(KIB_64));
                assert!(
                    o1 + slot1 <= o2,
                    "disjoint console spans [{p1:#x}, +{c1:#x}) and [{p2:#x}, ...) must remain disjoint in Pool2Heap: {o1:#x}+{slot1:#x} > {o2:#x}"
                );
                assert!(o2 + slot2 <= h2);
            }
        }

        // 2. Live RX 6800 `GetResourceAllocationInfo` admission check across real GTA VI RT/DS/UAV shapes.
        let Some(host) = crate::host::host() else {
            return;
        };
        let tier = resource_heap_tier(&host.device);
        const RT: u32 = 1;
        const DS: u32 = 2;
        const UAV: u32 = 4;
        let must_admit: &[(&str, u64, u32, u16, u16, u32, u32)] = &[
            ("1080p RGBA8 RT", 1920, 1080, 1, 1, 28, RT),
            ("1080p RGBA8 RT+UAV", 1920, 1080, 1, 1, 28, RT | UAV),
            ("1080p R11G11B10F RT+UAV", 1920, 1080, 1, 1, 26, RT | UAV),
            ("1080p RGBA16F RT+UAV", 1920, 1080, 1, 1, 10, RT | UAV),
            ("1080p R32F UAV", 1920, 1080, 1, 1, 41, UAV),
            ("1080p R8 UAV", 1920, 1080, 1, 1, 61, UAV),
            ("1080p D32F DS", 1920, 1080, 1, 1, 39, DS),
            ("1080p D24S8 DS", 1920, 1080, 1, 1, 44, DS),
            ("720p RGBA16F RT+UAV", 1280, 720, 1, 1, 10, RT | UAV),
            ("720p R9G9B9E5 RT+UAV", 1280, 720, 1, 1, 67, RT | UAV),
            ("720p B5G5R5A1 RT+UAV", 1280, 720, 1, 1, 86, RT | UAV),
            ("720p RGBA8 6-mip RT+UAV", 1280, 720, 1, 6, 28, RT | UAV),
            ("360p RGBA16F RT+UAV", 640, 360, 1, 1, 10, RT | UAV),
            ("1440p RGBA16F RT+UAV", 2560, 1440, 1, 1, 10, RT | UAV),
            ("1440p D32F DS", 2560, 1440, 1, 1, 39, DS),
            ("4K RGBA8 RT", 3840, 2160, 1, 1, 28, RT),
        ];
        for &(label, w, h, d, mips, fmt, flags) in must_admit {
            let console_desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: w,
                height: h,
                depth_or_array_size: d,
                mip_levels: mips,
                format: fmt,
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                flags,
            };
            let console_bytes = footprint(&console_desc).map(|f| f.size).unwrap();
            let mut pc_desc = console_desc;
            pc_desc.format = pc_format(pc_desc.format);
            if pc_desc.flags & (RT | UAV) != 0 {
                pc_desc.format = target_format(pc_desc.format);
            }
            if let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == pc_desc.format) {
                pc_desc.format = typeless;
            }
            // SAFETY: plain query on live device.
            let pc_info = unsafe {
                let d3d = std::ptr::from_ref(&pc_desc).cast::<D3D12_RESOURCE_DESC>().read();
                host.device.GetResourceAllocationInfo(0, &[d3d])
            };
            let decision = plan_pool2_placement(
                true,
                true,
                false,
                1,
                (pc_desc.flags & (RT | DS)) != 0,
                Some(console_bytes),
                pc_info.SizeInBytes,
                pc_info.Alignment,
                Cover::Run(0xdfc, 0x40_0000),
                Some(POOL2_PHYS),
                tier,
                true,
            );
            assert!(
                matches!(decision, Pool2Decision::Place { .. }),
                "expected 5/4 scaled Pool2Heap to admit {label} (console={}K, pc={}K), got {decision:?}",
                console_bytes >> 10,
                pc_info.SizeInBytes >> 10,
            );
        }
    }

    /// Verifies `pool2_enhanced_discard_barrier` against all 4 RX 6800 Enhanced
    /// Barrier invariants, verifies 5/4 (`125%`) scaling + default-OFF env flag,
    /// and executes live `Rec::pool2_enhanced_discard` on aliased RT + UAV + DS
    /// Pool-2 `HostTexture`s on RX 6800 (`GetDeviceRemovedReason() == S_OK`).
    #[cfg(windows)]
    #[test]
    fn pool2_enhanced_discard_barrier_rx6800_invariants_and_live_execution() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

        // 1. Scale factor stays strictly 5/4 (125%) and default stays OFF (0).
        assert_eq!((POOL2_SCALE_NUM, POOL2_SCALE_DEN), (5, 4));
        assert_eq!((POOL2_SCALE_NUM * 100) / POOL2_SCALE_DEN, 125);
        assert!(!pool2_alias_enabled_from(None));
        assert!(!pool2_alias_enabled_from(Some("0")));
        assert!(pool2_alias_enabled_from(Some("1")));

        // 2. Verify RX 6800 invariant checker rejects every rule violation.
        let base_bad = |sb: D3D12_BARRIER_SYNC,
                        sa: D3D12_BARRIER_SYNC,
                        ab: D3D12_BARRIER_ACCESS,
                        aa: D3D12_BARRIER_ACCESS,
                        lb: D3D12_BARRIER_LAYOUT,
                        la: D3D12_BARRIER_LAYOUT,
                        flags: D3D12_TEXTURE_BARRIER_FLAGS| {
            D3D12_TEXTURE_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                LayoutBefore: lb,
                LayoutAfter: la,
                pResource: std::mem::ManuallyDrop::new(None),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    ..Default::default()
                },
                Flags: flags,
            }
        };
        // Rule 1: SYNC_ALL OR'd with another bit must be rejected.
        assert!(
            crate::host::rec::validate_rx6800_enhanced_texture_barrier(&base_bad(
                D3D12_BARRIER_SYNC_ALL | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            ))
            .is_err()
        );
        // Rule 2: A_DSW in AccessBefore on UNDEFINED must be rejected.
        assert!(
            crate::host::rec::validate_rx6800_enhanced_texture_barrier(&base_bad(
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            ))
            .is_err()
        );
        // Rule 3: NO_ACCESS paired with non-NONE sync outside UNDEFINED must be rejected.
        assert!(
            crate::host::rec::validate_rx6800_enhanced_texture_barrier(&base_bad(
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_COMMON,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_TEXTURE_BARRIER_FLAG_NONE,
            ))
            .is_err()
        );
        // Rule 4: DISCARD flag with non-UNDEFINED LayoutBefore must be rejected.
        assert!(
            crate::host::rec::validate_rx6800_enhanced_texture_barrier(&base_bad(
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_COMMON,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            ))
            .is_err()
        );

        let Some(host) = crate::host::host() else {
            return;
        };
        let tier = resource_heap_tier(&host.device);
        let Some(heap_flags) = pool2_heap_flags_for_tier(tier, true) else {
            return;
        };
        const HEAP_BYTES: u64 = 4 << 20;
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: HEAP_BYTES,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: heap_flags | crate::host::not_resident(),
        };
        let mut raw_heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation on live device.
        unsafe { host.device.CreateHeap(&heap_desc, &mut raw_heap) }.expect("Pool-2 test heap");
        let raw_heap = raw_heap.unwrap();
        crate::host::resident(&host.device, &raw_heap)
            .and_then(|()| crate::host::mapped(&host.device))
            .expect("Pool-2 test heap resident");
        POOL2_LIVE_HEAP_BYTES.fetch_add(HEAP_BYTES, std::sync::atomic::Ordering::Relaxed);
        let pool2_heap = std::sync::Arc::new(Pool2Heap {
            heap: raw_heap,
            section: 0xface_b00c,
            size: HEAP_BYTES,
            tier,
            active: std::sync::Mutex::new(Pool2AliasTracker::default()),
        });

        let make_placed = |fmt: i32, flags: D3D12_RESOURCE_FLAGS, off: u64| -> HostTexture {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 128,
                Height: 128,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(fmt),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: flags,
            };
            // SAFETY: plain query + placed creation inside resident Pool-2 heap.
            let ai = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                host.device
                    .CreatePlacedResource(
                        &pool2_heap.heap,
                        off,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut res,
                    )
                    .expect("placed Pool-2 texture");
            }
            HostTexture::new_pool2(
                res.unwrap(),
                0,
                std::sync::Arc::clone(&pool2_heap),
                off,
                ai.SizeInBytes,
            )
        };

        let rt = make_placed(28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 0);
        let uav = make_placed(10, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 0);
        let ds = make_placed(40, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, 0);
        let disjoint_rt = make_placed(28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 1 << 20);

        // 3. Every legacy target state produces a strictly RX 6800-legal Enhanced DISCARD barrier
        // matching `leap3_rebar_probe.rs` exact parameters.
        const ALL_STATES: &[u32] = &[
            0x0,
            0x4,
            0x8,
            0x10,
            0x20,
            0x40,
            0x80,
            0xC0,
            0x400,
            0x800,
            0x1000,
            0x2000,
            0x100_0000,
            0x20 | 0xC0,
            0xC0 | 0x800,
        ];
        for &st in ALL_STATES {
            // SAFETY: `rt` stays alive across assertion.
            let b = unsafe { pool2_enhanced_discard_barrier(&rt.texture, st) };
            assert_eq!(b.SyncBefore, D3D12_BARRIER_SYNC_ALL);
            assert_eq!(b.AccessBefore, D3D12_BARRIER_ACCESS_NO_ACCESS);
            assert_eq!(b.LayoutBefore, D3D12_BARRIER_LAYOUT_UNDEFINED);
            assert_eq!(b.Flags, D3D12_TEXTURE_BARRIER_FLAG_DISCARD);
            assert_eq!(b.Subresources.IndexOrFirstMipLevel, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
            assert_eq!(b.Subresources.NumMipLevels, 0);
            assert_eq!(b.Subresources.FirstArraySlice, 0);
            assert_eq!(b.Subresources.NumArraySlices, 0);
            assert_eq!(b.Subresources.FirstPlane, 0);
            assert_eq!(b.Subresources.NumPlanes, 0);
            assert_eq!(
                crate::host::rec::validate_rx6800_enhanced_texture_barrier(&b),
                Ok(()),
                "after_state={st:#x} failed RX 6800 Enhanced Barrier invariant check"
            );
        }

        // 4. Exercise `acquire_pool2_enhanced_discard` + `Rec::pool2_enhanced_discard`
        // live on RX 6800 across aliased RT -> UAV -> DS -> RT + disjoint RT.
        assert_eq!(rt.acquire_pool2_enhanced_discard(), Some(Pool2AcquireReason::Initial));
        assert_eq!(rt.acquire_pool2_enhanced_discard(), None, "second acquire while active must be AlreadyActive");
        assert_eq!(disjoint_rt.acquire_pool2_enhanced_discard(), Some(Pool2AcquireReason::Initial));
        assert_eq!(rt.acquire_pool2_enhanced_discard(), None, "disjoint RT must not displace RT at offset 0");
        assert_eq!(uav.acquire_pool2_enhanced_discard(), Some(Pool2AcquireReason::Reused));
        assert_eq!(ds.acquire_pool2_enhanced_discard(), Some(Pool2AcquireReason::Reused));
        assert_eq!(rt.acquire_pool2_enhanced_discard(), Some(Pool2AcquireReason::Reused));

        if crate::host::enhanced_barriers() {
            let list = host.new_list().unwrap();
            let before_emitted = POOL2_DISCARD_BARRIERS_EMITTED.load(std::sync::atomic::Ordering::Relaxed);
            // SAFETY: open command list and live Pool-2 placed textures.
            unsafe {
                assert!(list.list.pool2_enhanced_discard(&rt.texture, 0x4));
                record_pool2_discard_emitted();
                assert!(list.list.pool2_enhanced_discard(&uav.texture, 0x8));
                record_pool2_discard_emitted();
                assert!(list.list.pool2_enhanced_discard(&ds.texture, 0x10));
                record_pool2_discard_emitted();
                assert!(list.list.pool2_enhanced_discard(&disjoint_rt.texture, 0x4));
                record_pool2_discard_emitted();
                assert!(list.list.pool2_enhanced_discard(&rt.texture, 0x0));
                record_pool2_discard_emitted();
            }
            list.close();
            host.execute(&[&list]);
            let after_emitted = POOL2_DISCARD_BARRIERS_EMITTED.load(std::sync::atomic::Ordering::Relaxed);
            assert!(after_emitted >= before_emitted + 5);
            // SAFETY: plain device-removed status check after synchronous execution.
            assert!(
                unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
                "live RX 6800 Pool-2 Enhanced DISCARD barriers must not remove device"
            );
        }

        drop(disjoint_rt);
        drop(ds);
        drop(uav);
        drop(rt);
        assert_eq!(pool2_heap.active.lock().unwrap().active_count(), 0);
        drop(pool2_heap);
    }
}
