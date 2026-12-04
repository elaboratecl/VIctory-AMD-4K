//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }
}

struct Spare(ID3D12Resource);

// SAFETY: a D3D12 buffer (free-threaded), touched by nobody while it is spare.
unsafe impl Send for Spare {}

/// Spare read-back buffers by size (a power of two), and their bytes in all.
static SPARE: Mutex<(BTreeMap<u64, Vec<Spare>>, u64)> = Mutex::new((BTreeMap::new(), 0));
/// The most bytes kept spare unless `VICTORY_READBACK_POOL_MB` says, and
/// the largest buffer that is pooled.
const SPARE_MOST: (u64, u64) = (256 << 20, 16 << 20);
/// Read-back buffers taken from the spare ones, and made, since the start.
static SPARE_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether read-back buffers are kept and used again (on unless
/// `VICTORY_READBACK_POOL=0`: made for each copy and let go, as before).
fn pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READBACK_POOL").is_none_or(|v| v != "0"))
}

/// The most bytes of read-back buffers kept spare (`VICTORY_READBACK_POOL_MB`).
fn spare_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_READBACK_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or_else(
                || if crate::residency::limited_host_ram() { 32 << 20 } else { SPARE_MOST.0 },
                |mb| mb << 20,
            )
    })
}

/// Drops idle texture read-back buffers under memory pressure,
/// releasing D3D12 resources outside the pool lock.
pub(crate) fn trim_spare() {
    let gone = {
        let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if all.0.is_empty() {
            return;
        }
        all.1 = 0;
        std::mem::take(&mut all.0)
    };
    drop(gone);
}

/// The size a buffer of `total` bytes is pooled at; 0: not pooled.
fn pool_size(total: u64, on: bool) -> u64 {
    let size = total.max(64 << 10).next_power_of_two();
    if on && size <= SPARE_MOST.1 { size } else { 0 }
}

/// A read-back buffer of at least `total` bytes, in COPY_DEST, and its pool size (0: not pooled).
fn read_back_buffer(host: &crate::host::Host, total: u64) -> Option<(ID3D12Resource, u64)> {
    let size = pool_size(total, pool_on());
    if size != 0 {
        let spare = {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            let taken = all.0.get_mut(&size).and_then(Vec::pop);
            if taken.is_some() {
                all.1 -= size;
            }
            taken
        };
        if let Some(Spare(buffer)) = spare {
            SPARE_STATS[0].fetch_add(1, Ordering::Relaxed);
            return Some((buffer, size));
        }
    }
    let made = if size != 0 { size } else { total };
    let buffer = host.read_back_buffer(made)?;
    SPARE_STATS[1].fetch_add(1, Ordering::Relaxed);
    crate::host::name(&buffer, || format!("texback read-back buffer of {made} bytes"));
    Some((buffer, size))
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    /// The buffer's pool size (`read_back_buffer`); 0: unpooled.
    pooled: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Drop for Back {
    fn drop(&mut self) {
        if self.pooled != 0 {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            if all.1 + self.pooled <= spare_most() {
                all.1 += self.pooled;
                all.0.entry(self.pooled).or_default().push(Spare(self.buffer.clone()));
            }
        }
    }
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let (buffer, pooled) = read_back_buffer(host, total)?;
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back { buffer, pooled, footprints, rows, mips, layout: target.layout, ticket: target.ticket })
}

/// Whether texture read-backs are written into title memory by a dedicated
/// background thread (`VICTORY_TEXBACK_ASYNC`; on unless `0`).
pub(crate) fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXBACK_ASYNC").is_none_or(|v| v != "0"))
}

/// Completed single-use read-back moved to the async writer thread so
/// `victory-relay` does zero `Map`/`memcpy`/tiling work on its critical path.
struct OwnedBack(Back);

// SAFETY: D3D12 read-back buffers are free-threaded; the GPU list has finished.
unsafe impl Send for OwnedBack {}

enum Landing {
    Owned(OwnedBack),
    Copied {
        footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
        rows: Vec<u32>,
        mips: u32,
        layout: victory_formats::texture::Layout,
        ticket: Arc<Ticket>,
        data: Vec<u8>,
    },
}

impl Landing {
    fn ticket(&self) -> &Arc<Ticket> {
        match self {
            Self::Owned(b) => &b.0.ticket,
            Self::Copied { ticket, .. } => ticket,
        }
    }
}

fn back_mapped_len(back: &Back) -> usize {
    back.footprints
        .iter()
        .zip(&back.rows)
        .map(|(f, &rows)| f.Offset as usize + f.Footprint.RowPitch as usize * rows as usize * f.Footprint.Depth as usize)
        .max()
        .unwrap_or(0)
}

/// Zero-copy handoff for single-use detached lists (`relay` / `settle`).
pub(crate) fn land_owned(back: Back) {
    if !back.ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let landing = Landing::Owned(OwnedBack(back));
    match asynchronous().then(writer).flatten() {
        Some(writer) => writer.send(landing),
        None => write(&landing),
    }
}

/// Once the list has run, tile its texels back into the same title allocation
/// (on the background writer thread when [`asynchronous`]).
pub(crate) fn land(back: &Back) {
    if !back.ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let len = back_mapped_len(back);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run.
    let data = unsafe {
        if back.buffer.Map(0, None, Some(&mut mapped)).is_err() || mapped.is_null() {
            return;
        }
        let data = std::slice::from_raw_parts(mapped.cast::<u8>().cast_const(), len).to_vec();
        back.buffer.Unmap(0, None);
        data
    };
    let landing = Landing::Copied {
        footprints: back.footprints.clone(),
        rows: back.rows.clone(),
        mips: back.mips,
        layout: back.layout.clone(),
        ticket: back.ticket.clone(),
        data,
    };
    match asynchronous().then(writer).flatten() {
        Some(writer) => writer.send(landing),
        None => write(&landing),
    }
}

fn stale() {
    static STALE: AtomicU64 = AtomicU64::new(0);
    let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
    if skipped.is_power_of_two() {
        tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
    }
}

fn tile_subresources(
    tiled: &mut [u8],
    data: &[u8],
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    mips: u32,
    layout: &victory_formats::texture::Layout,
) -> bool {
    for (i, (footprint, &rows)) in footprints.iter().zip(rows).enumerate() {
        let (mip, slice) = (i as u32 % mips, i as u32 / mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let from = footprint.Offset as usize;
        let linear = &data[from..from + pitch * rows as usize * f.Depth as usize];
        if let Err(e) = layout.tile(tiled, mip, slice, linear, pitch, pitch * rows as usize) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
            return false;
        }
    }
    true
}

/// Pool 2 (`GpuTransientPool`) title VA window (`0xac2420000 + 0x6feb0000 = 0xb322d0000`).
/// Wave 29 census (`bench-20261205-005610.log`) measured `pool2_hits=264`,
/// `pool2_bytes=69,206,016` (66.0 MiB), `pool2_first_va=0xad1010000` — proving
/// Pool 2's CPU backing MUST remain committed/accessible (NEVER `SEC_RESERVE` /
/// `PAGE_NOACCESS`), while GPU `CopyTextureRegion` readback works identically on
/// `CreatePlacedResource` textures in Pool 2's aliased `DEFAULT` heap.
const POOL2_VA_START: usize = 0xac24_20000;
const POOL2_VA_END: usize = 0xb322_d0000;

/// Pool-2 VA census counters for `texback` writes:
/// `[0]` inside/overlapping Pool 2, `[1]` outside Pool 2, `[2]` Pool-2 bytes,
/// `[3]` first Pool-2 VA seen (0 if none).
static POOL2_CENSUS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[inline]
fn va_overlaps_pool2(at: usize, end: usize) -> bool {
    at < POOL2_VA_END && end > POOL2_VA_START
}

#[inline]
fn note_pool2_va(at: usize, end: usize) {
    if va_overlaps_pool2(at, end) {
        let prev = POOL2_CENSUS[0].fetch_add(1, Ordering::Relaxed);
        POOL2_CENSUS[2].fetch_add(end.saturating_sub(at) as u64, Ordering::Relaxed);
        let _ = POOL2_CENSUS[3].compare_exchange(0, at as u64, Ordering::Relaxed, Ordering::Relaxed);
        if prev == 0 {
            tracing::info!(
                va = format_args!("{at:#x}"),
                end = format_args!("{end:#x}"),
                bytes = end.saturating_sub(at),
                "texback Pool-2 VA census: first readback overlapping Pool 2 (0xac2420000..0xb322d0000)"
            );
        }
    } else {
        POOL2_CENSUS[1].fetch_add(1, Ordering::Relaxed);
    }
}

fn write(landing: &Landing) {
    use crate::land::{count, spent, stat};
    static COPIED: AtomicU64 = AtomicU64::new(0);
    let asked = std::time::Instant::now();
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    let working = spent(stat::TB_WAIT, asked);
    let ticket = landing.ticket();
    if !ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let (at, end) = (ticket.at, ticket.end);
    note_pool2_va(at, end);
    let size = end - at;
    let mut tiled = vec![0u8; size];
    // Keep title bytes the subresources do not cover.
    if !crate::host::read_into(at as *const u8, &mut tiled) {
        return;
    }
    let ok = match landing {
        Landing::Owned(OwnedBack(back)) => {
            let len = back_mapped_len(back);
            let mut mapped = std::ptr::null_mut();
            // SAFETY: completed read-back buffer owned exclusively by this landing.
            unsafe {
                if back.buffer.Map(0, None, Some(&mut mapped)).is_err() || mapped.is_null() {
                    return;
                }
                let data = std::slice::from_raw_parts(mapped.cast::<u8>().cast_const(), len);
                let ok = tile_subresources(&mut tiled, data, &back.footprints, &back.rows, back.mips, &back.layout);
                back.buffer.Unmap(0, None);
                ok
            }
        }
        Landing::Copied { footprints, rows, mips, layout, data, .. } => {
            tile_subresources(&mut tiled, data, footprints, rows, *mips, layout)
        }
    };
    if !ok {
        return;
    }
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
    spent(stat::TB_WORK, working);
    count(stat::TB_WRITTEN, 1);
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(
            copied,
            bytes = size,
            buffers_reused = SPARE_STATS[0].load(Ordering::Relaxed),
            buffers_made = SPARE_STATS[1].load(Ordering::Relaxed),
            pool2_hits = POOL2_CENSUS[0].load(Ordering::Relaxed),
            non_pool2_hits = POOL2_CENSUS[1].load(Ordering::Relaxed),
            pool2_bytes = POOL2_CENSUS[2].load(Ordering::Relaxed),
            pool2_first_va = format_args!("{:#x}", POOL2_CENSUS[3].load(Ordering::Relaxed)),
            last_va = format_args!("{:#x}", at),
            "texture readback landed"
        );
    }
}

struct Writer {
    waiting: Mutex<std::collections::HashMap<usize, Landing>>,
    more: std::sync::Condvar,
}

impl Writer {
    fn send(&self, landing: Landing) {
        let at = landing.ticket().at;
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        if waiting.insert(at, landing).is_some() {
            crate::land::count(crate::land::stat::TB_REPLACED, 1);
        }
        drop(waiting);
        self.more.notify_one();
    }
}

fn writer() -> Option<&'static Writer> {
    static WRITER: OnceLock<Option<&'static Writer>> = OnceLock::new();
    *WRITER.get_or_init(|| {
        let writer: &'static Writer = Box::leak(Box::new(Writer {
            waiting: Mutex::new(std::collections::HashMap::new()),
            more: std::sync::Condvar::new(),
        }));
        let started = std::thread::Builder::new()
            .name("texture read-backs".into())
            .spawn(move || loop {
                let batch: Vec<Landing> = {
                    let mut waiting = writer.waiting.lock().unwrap_or_else(|e| e.into_inner());
                    while waiting.is_empty() {
                        waiting = writer.more.wait(waiting).unwrap_or_else(|e| e.into_inner());
                    }
                    waiting.drain().map(|(_, landing)| landing).collect()
                };
                for landing in batch {
                    write(&landing);
                }
            });
        match started {
            Ok(_) => Some(writer),
            Err(e) => {
                tracing::warn!(error = %e, "no thread for texture read-backs: they are written where they land");
                None
            }
        }
    })
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    #[test]
    fn readback_buffers_pool_by_power_of_two_up_to_16_mib() {
        assert_eq!(pool_size(1, true), 64 << 10);
        assert_eq!(pool_size(64 << 10, true), 64 << 10);
        assert_eq!(pool_size((256 * 256 * 4) * 4 / 3, true), 512 << 10);
        assert_eq!(pool_size(16 << 20, true), 16 << 20);
        assert_eq!(pool_size((16 << 20) + 1, true), 0);
        assert_eq!(pool_size(1, false), 0);
    }

    #[test]
    fn pool2_va_census_window_boundaries() {
        assert!(!va_overlaps_pool2(POOL2_VA_START - 0x1000, POOL2_VA_START));
        assert!(va_overlaps_pool2(POOL2_VA_START - 0x1000, POOL2_VA_START + 1));
        assert!(va_overlaps_pool2(POOL2_VA_START, POOL2_VA_START + 0x40000));
        assert!(va_overlaps_pool2(POOL2_VA_END - 1, POOL2_VA_END + 0x1000));
        assert!(!va_overlaps_pool2(POOL2_VA_END, POOL2_VA_END + 0x40000));
    }
}
