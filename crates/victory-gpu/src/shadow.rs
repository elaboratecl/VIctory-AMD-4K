//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// Cached `(width, uav_capable)` of `buffer`, populated once on first query.
    desc: std::sync::OnceLock<(u64, bool)>,
    pub(crate) buffer: ID3D12Resource,
    data: std::sync::atomic::AtomicPtr<u8>,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never). Lock-free atomic loads for
    /// `nothing_new` / `stale_pages_in`; serialized by `copied_write` for
    /// writers so `take_all` completes before new page askings are published.
    copied: Box<[AtomicU64]>,
    /// Per 64-page block (`COPIED_BLOCK_PAGES`): minimum `copied` asking across
    /// all pages in that block (0 if any page is uncopied), updated under `copied_write`.
    copied_block_min: Box<[AtomicU64]>,
    copied_write: Mutex<()>,
    /// Eight ranges of title memory taken whole (7 most recent + the longest),
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Locked inside
    /// `copied`'s lock; mirrored into the seqlock below for lock-free reads.
    ranged: Mutex<[(usize, usize, u64); 8]>,
    /// Seqlock mirror of `ranged` (odd while a writer updates `ranged_slots`,
    /// 0 while never ranged): lets [`Shadow::ranged`] read without locking or
    /// dirtying a shared cache line.
    ranged_seq: AtomicU64,
    ranged_slots: [(std::sync::atomic::AtomicUsize, std::sync::atomic::AtomicUsize, AtomicU64); 8],
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Lock-free mirror of `pending.len()` so `Shadow::update`, `nothing_new`,
    /// `writes_pending`, and `writes_pending_in` skip `pending.lock()` on the
    /// 95%+ of buffers with no in-flight GPU writes.
    pending_count: std::sync::atomic::AtomicUsize,
    /// With `VICTORY_WC_NO_BACK=1`: ranges shaders wrote and that were not
    /// copied back ([`crate::wc::no_back`]): title memory there is older
    /// than the copy for good, so a refresh that cannot tell what the CPU
    /// wrote (not watched) leaves them out.
    card_owned: Mutex<crate::wc::Ranges>,
    /// Lock-free flag set once [`Shadow::card_owns`] records any WC range, so
    /// hot [`Shadow::copy`] paths skip locking `card_owned` when empty.
    card_owned_any: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// Per-64 KiB page bitmap of pages ever declared GPU-written by a shader.
    /// Enables lock-free range-aware `VICTORY_PORT_CBV_SHADOW=2` so read-only
    /// CBV sub-ranges inside a large heap (e.g. the 174 MB heap) are not
    /// blocked by skinning UAV writes in disjoint pages.
    gpu_written_pages: Box<[AtomicU64]>,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64, Option<Arc<crate::inplace::OwnedView>>)>,
    /// Self weak handle for O(dirty) enrollment into [`DIRTY_CARDED`].
    self_weak: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// Set once removed from `BUFFERS` / `LOOSE` / `EXACT` so `ListViews`
    /// hits verify liveness per-shadow without wiping the whole thread cache.
    removed: std::sync::atomic::AtomicBool,
    /// True if this `LOOSE` window was clamped shorter than its 4 MiB cell at
    /// a placeholder hole boundary (`clamped_let_go`), updated atomically so
    /// concurrent `LOOSE` hits can promote a pre-existing window without recreating it.
    clamped_to_hole: std::sync::atomic::AtomicBool,
    /// Last `host::moment()` this `CardCpu::Direct` Pool-4 `LOOSE` window was CPU-refreshed.
    direct_refresh_moment: AtomicU64,
    /// Distinct frames this `CardCpu::Direct` Pool-4 `LOOSE` window was CPU-refreshed;
    /// once it reaches [`OP2_HOT_REFRESH_FRAMES`], the window is promoted back to Port 1.
    direct_refresh_frames: std::sync::atomic::AtomicU32,
    /// Marked by `Shadow::copy` once `port::note_op2_hot` accepts this window's slab(s);
    /// `let_go_idle` retires it immediately so the next draw opens it in-place on Port 1.
    demote_to_port1: std::sync::atomic::AtomicBool,
    /// True when backed directly by a `REBAR_DIRECT_REGIONS` `GPU_UPLOAD` mapping
    /// (`VICTORY_REBAR_SLOT2=1`): zero shadow copy, zero `watch.rs`, zero `land.rs`.
    rebar_direct: bool,
    /// Optional sub-slice inside `rebar_arena`'s `RebarSlabPool` for opt-in
    /// `VICTORY_REBAR_POOL4=1` pure `Op-2` (`GPU_ARENA`-only) windows.
    rebar_slice: Option<crate::rebar_arena::RebarSlice>,
}

/// Sparse per-64-KiB-piece CPU baseline for [`CardCpu::LazyCpu`] buffers:
/// allocates `64 KiB` (or tail-clamped) slices ONLY for 64 KiB title-memory
/// pieces that receive declared shader writes, shrinking multi-MiB full-buffer
/// allocations on a single `<64 KiB` write to `64 KiB`.
struct LazyPieces {
    /// Number of materialized pieces (fast lock-free empty check on hot `copy`/`placed_copy`).
    count: std::sync::atomic::AtomicUsize,
    /// Total allocated bytes across all materialized pieces (for `shared_census`).
    bytes: AtomicU64,
    /// Last coarse timestamp (ms) any piece was materialized or accessed for GPU merge/write.
    last_used_ms: AtomicU64,
    /// Piece index (`Shadow::pieces`) -> stable heap slice covering `[p_lo, p_hi)`.
    /// Entries stay valid while `Shadow` has pending GPU writes or in-flight relay merges;
    /// idle eviction in `let_go_idle` clears this map only on the submitting thread while
    /// holding `pending` -> `flights` -> `merging` -> `before` with `pending` and `flights` empty.
    pieces: std::sync::RwLock<std::collections::HashMap<usize, Box<[u8]>>>,
}

impl LazyPieces {
    fn new() -> Self {
        Self {
            count: std::sync::atomic::AtomicUsize::new(0),
            bytes: AtomicU64::new(0),
            last_used_ms: AtomicU64::new(0),
            pieces: std::sync::RwLock::new(std::collections::HashMap::new()),
        }
    }

    #[inline]
    fn allocated_bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.count.load(Ordering::Acquire) == 0
    }

    #[inline]
    fn touch(&self) {
        self.last_used_ms.store(crate::host::coarse_ms(), Ordering::Relaxed);
    }

    /// Drops all materialized piece slices, returning the bytes freed.
    /// Caller must hold `pending` -> `flights` -> `merging` -> `before` on the
    /// submitting thread with `pending.is_empty() && flights.is_empty()`.
    fn clear(&self) -> u64 {
        let mut map = self.pieces.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return 0;
        }
        map.clear();
        self.count.store(0, Ordering::Release);
        self.bytes.swap(0, Ordering::AcqRel)
    }

    /// Returns a pointer to the start of piece `piece` (copy offset `p_lo`, length
    /// `p_hi - p_lo`), allocating and seeding from title memory on first use.
    fn ensure_piece_ptr(&self, piece: usize, p_lo: usize, p_hi: usize, title_start: usize) -> *mut u8 {
        if p_lo >= p_hi {
            return std::ptr::null_mut();
        }
        self.touch();
        if self.count.load(Ordering::Acquire) > 0 {
            let map = self.pieces.read().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = map.get(&piece) {
                return buf.as_ptr() as *mut u8;
            }
        }
        let len = p_hi - p_lo;
        let mut fresh = vec![0u8; len].into_boxed_slice();
        crate::host::copy_mapped(fresh.as_mut_ptr(), (title_start + p_lo) as *const u8, len, false);
        let mut map = self.pieces.write().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(piece).or_insert_with(|| {
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::info!(
                    start = format_args!("{:#x}", title_start + p_lo),
                    piece,
                    len,
                    "shadow: lazy card_cpu piece materialized"
                );
            }
            self.count.fetch_add(1, Ordering::Release);
            self.bytes.fetch_add(len as u64, Ordering::Relaxed);
            fresh
        });
        entry.as_ptr() as *mut u8
    }

    #[inline]
    fn get_piece_ptr(&self, piece: usize) -> Option<(*mut u8, usize)> {
        if self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let map = self.pieces.read().unwrap_or_else(|e| e.into_inner());
        map.get(&piece).map(|b| (b.as_ptr() as *mut u8, b.len()))
    }

    fn ensure_range(&self, shadow: &Shadow, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let start = shadow.start as usize;
        for piece in shadow.pieces(from, to) {
            let (p_lo, p_hi) = shadow.piece(piece);
            self.ensure_piece_ptr(piece, p_lo, p_hi, start);
        }
    }

    fn update_existing_from_slice(&self, shadow: &Shadow, from: usize, bytes: &[u8]) {
        if bytes.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let to = from + bytes.len();
        for piece in shadow.pieces(from, to) {
            if let Some((ptr, plen)) = self.get_piece_ptr(piece) {
                let (p_lo, p_hi) = shadow.piece(piece);
                let (o_lo, o_hi) = (from.max(p_lo), to.min(p_hi));
                if o_lo < o_hi && o_hi - p_lo <= plen {
                    // SAFETY: `o_lo..o_hi` lies inside `[p_lo, p_lo + plen)` and `[from, to)`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr().add(o_lo - from),
                            ptr.add(o_lo - p_lo),
                            o_hi - o_lo,
                        );
                    }
                }
            }
        }
    }

    fn update_existing_from_title(&self, shadow: &Shadow, from: usize, to: usize) {
        if from >= to || self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let start = shadow.start as usize;
        for piece in shadow.pieces(from, to) {
            if let Some((ptr, plen)) = self.get_piece_ptr(piece) {
                let (p_lo, p_hi) = shadow.piece(piece);
                let (o_lo, o_hi) = (from.max(p_lo), to.min(p_hi));
                if o_lo < o_hi && o_hi - p_lo <= plen {
                    // SAFETY: `o_lo..o_hi` lies inside `[p_lo, p_lo + plen)`.
                    crate::host::copy_mapped(
                        unsafe { ptr.add(o_lo - p_lo) },
                        (start + o_lo) as *const u8,
                        o_hi - o_lo,
                        false,
                    );
                }
            }
        }
    }
}

/// CPU-side backing for a copy whose shader-visible buffer lives in local VRAM.
enum CardCpu {
    /// Traditional D3D12 `NON_LOCAL` (`L0`) shared buffer (used when
    /// `VICTORY_SEND_OWN=0` or `VICTORY_UPCHECK` is active).
    Gpu(ID3D12Resource),
    /// Sparse per-64-KiB-piece host heap baseline (outside WDDM `NON_LOCAL`
    /// Shared GPU memory). Keeps `card_direct() == true` for zero-staging uploads
    /// and allocates `64 KiB` pieces only for ranges declared shader-written.
    LazyCpu(LazyPieces),
    /// Zero-staging direct VRAM mode for read-only loose windows: no duplicate
    /// CPU copy and no `NON_LOCAL` GPU buffer (`send::take` reads title memory
    /// safely via `copy_mapped`).
    Direct,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side (D3D12 shared buffer, plain host heap, or direct).
    cpu: CardCpu,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// Whether this card side is counted in `CARD_BYTES[0]` / `WINDOW_CARD_BYTES`.
    vram_counted: bool,
    /// Whether this card side reserved space in `BY_ADDRESS_USED` / `BY_ADDRESS_CARD_BYTES`.
    by_address_vram: bool,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
#[cfg(test)]
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
#[cfg(test)]
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let policy = crate::residency::vram_policy();
        let min_mb_override = crate::residency::env_override_u64("VICTORY_CARD_BUFFERS_MIN_MB");
        let max_mb_override = crate::residency::env_override_u64("VICTORY_CARD_BUFFERS_MB");
        let min_kb_override = crate::residency::env_override_u64("VICTORY_CARD_BUFFERS_MIN_KB").filter(|&k| k > 0);
        let mut min_bytes = if let Some(kib) = min_kb_override {
            kib << 10
        } else if let Some(mib) = min_mb_override {
            mib.saturating_mul(1 << 20).max(1 << 20)
        } else {
            policy.card_buffers_min_kb << 10
        };
        let max_bytes = max_mb_override.unwrap_or(policy.card_buffers_max_mb).saturating_mul(1 << 20);
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_tier = policy.tier.label(),
            vram_budget_mb = policy.local_budget_bytes >> 20,
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            wc_card_min_kb = wc_card_min_bytes() >> 10,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Minimum size (in bytes) for carding pure GPU write-combined (`0x2404`, `!0x40000`)
/// buffers when `VICTORY_WC_NO_BACK=1` is active (`VICTORY_WC_CARD_MIN_KB`, default 64 KiB;
/// 0 disables the WC-specific floor). Keeps cached `0x22004` buffers at `card_limits().0`
/// (1 MiB) so `card.check` dword-scatter stays zero while eliminating uncarded WC copy-backs.
fn wc_card_min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_WC_CARD_MIN_KB")
            .unwrap_or(64)
            << 10
    })
}

#[inline]
fn card_min_for(address: u64, len: u64) -> u64 {
    let base_min = card_limits().0;
    let route_small_vram = crate::wc::no_back()
        && crate::wc::is_pure_wc_gpu_rw(address as usize, len as usize);
    if route_small_vram {
        let wc_min = wc_card_min_bytes();
        if wc_min > 0 {
            return base_min.min(wc_min);
        }
    }
    base_min
}

/// Distinct frames a Pool-4 (`0x5..0x8`) `CardCpu::Direct` `LOOSE` window must be
/// CPU-refreshed before promoting its 2 MiB slab back to zero-copy Port 1.
/// Static streamed geometry refreshes once (`1`); dynamic CPU-written rings cross
/// `6` within ~0.25s and stop incurring VEH faults and `VICTORY_SEND_OWN` copies.
const OP2_HOT_REFRESH_FRAMES: u32 = 6;

#[inline]
fn record_op2_direct_refresh(
    moment_cell: &AtomicU64,
    frames_cell: &std::sync::atomic::AtomicU32,
    now_moment: u64,
) -> bool {
    if now_moment == 0 {
        return false;
    }
    let prev = moment_cell.load(Ordering::Relaxed);
    if prev == now_moment {
        return false;
    }
    if moment_cell
        .compare_exchange(prev, now_moment, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return false;
    }
    let count = frames_cell.fetch_add(1, Ordering::Relaxed).saturating_add(1);
    count == OP2_HOT_REFRESH_FRAMES
}

/// Evaluates whether a `CardCpu::Direct` Pool-4 `LOOSE` window should promote to
/// Port 1 on this CPU refresh. If the `OP2_HOT_SLABS` table is temporarily full
/// of `< 15 s`-active slabs (`admit()` returns `false`), resets `frames_cell` to
/// `0` so the window backs off and cleanly re-evaluates after another
/// [`OP2_HOT_REFRESH_FRAMES`] distinct refresh frames instead of getting stuck.
#[inline]
fn try_promote_op2_direct(
    moment_cell: &AtomicU64,
    frames_cell: &std::sync::atomic::AtomicU32,
    demote_cell: &std::sync::atomic::AtomicBool,
    now_moment: u64,
    admit: impl FnOnce() -> bool,
) -> bool {
    if demote_cell.load(Ordering::Relaxed)
        || !record_op2_direct_refresh(moment_cell, frames_cell, now_moment)
    {
        return false;
    }
    if admit() {
        demote_cell.store(true, Ordering::Release);
        true
    } else {
        frames_cell.store(0, Ordering::Relaxed);
        false
    }
}

/// Whether `VICTORY_SEND_OWN` is active (default on): submissions copy dirty
/// ranges into a transient upload buffer via `shadow.card_data()`, so a card
/// copy's CPU side does not need to occupy WDDM `NON_LOCAL` Shared GPU memory.
fn send_own_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Whether card buffers may keep their CPU-side reference in plain host heap
/// memory (`CardCpu::Cpu`) instead of a D3D12 `NON_LOCAL` shared buffer.
fn card_cpu_heap_ok() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        send_own_enabled()
            && !crate::host::upcheck::on()
            && std::env::var_os("VICTORY_CARD_CPU_HEAP").is_none_or(|v| v != "0")
    })
}

/// Whether read-only loose windows placed in local VRAM may skip allocating a
/// CPU-side shadow altogether (`CardCpu::Direct`), saving 100% of their
/// `NON_LOCAL` Shared GPU footprint, 100% of duplicate CPU commit, and half
/// the CPU copy work.
fn window_direct_ok() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        card_cpu_heap_ok()
            && !send_changed()
            && !windows_own()
            && std::env::var_os("VICTORY_CARD_WINDOWS_DIRECT").is_none_or(|v| v != "0")
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of title-memory-by-address (RT BVH) arenas placed in local VRAM.
static BY_ADDRESS_CARD_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes alive across `by_address` local-VRAM reservations.
static BY_ADDRESS_USED: AtomicU64 = AtomicU64::new(0);

/// Local-VRAM buffer breakdown for the HUD: `[card_buffers_and_windows, bvh_arenas]`.
pub(crate) fn vram_breakdown() -> [u64; 2] {
    let bvh = BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed);
    let win = WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    let buf = CARD_BYTES[0].load(Ordering::Relaxed)
        + CARD_BYTES[1].load(Ordering::Relaxed)
        + win
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
        + crate::rebar_arena::pool4_allocated_bytes()
        + crate::rebar_arena::direct_allocated_bytes();
    [buf, bvh]
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    // With `port 1` placing title buffers in place, `CARD_BYTES[0]` stays small
    // for the entire run; keep only 256 MiB reserved for scattered card buffers
    // so 768 MiB of phantom reservation does not starve the texture queue.
    let cap = if crate::port::on() { 256 << 20 } else { SEEN };
    card_limits().1.min(cap).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Subset of [`CARDED`] that actually received dirty ranges since the last
/// [`card_dirty`] drain, avoiding an O(4,900+) `Weak::upgrade` scan on every
/// submission.
static DIRTY_CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Registers a newly-created carded [`Shadow`] in [`CARDED`] and initializes
/// its `self_weak` handle for O(dirty) tracking.
fn register_carded(shadow: &Arc<Shadow>) {
    let weak = Arc::downgrade(shadow);
    let _ = shadow.self_weak.set(weak.clone());
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    // Lazily prune dead weak entries when the vec grows large.
    if carded.len() >= 1024 && carded.len().is_multiple_of(512) {
        carded.retain(|w| w.strong_count() > 0);
    }
    carded.push(weak);
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Bytes of buffer copies in the card's memory and in windows (for the
/// memory pressure log, [`crate::residency`]).
/// MiB of host copies in the PC's memory the card shares: title buffers'
/// copies, windows, and card copies' CPU sides in such memory (heartbeat).
pub(crate) fn shared_census() -> [u64; 3] {
    let shared = |s: &Shadow| {
        s.place.is_none()
            && !s.rebar_direct
            && s.rebar_slice.is_none()
            && s.card.is_none()
            && !s.mapped
    };
    let side_bytes = |s: &Shadow| -> u64 {
        match s.card.as_ref().map(|c| &c.cpu) {
            Some(CardCpu::Gpu(_)) => s.len,
            Some(CardCpu::LazyCpu(lp)) => lp.allocated_bytes(),
            _ => 0,
        }
    };
    let mut n = [0u64; 3];
    let mut seen = std::collections::HashSet::new();
    for s in BUFFERS.read().unwrap_or_else(|e| e.into_inner()).values().filter_map(|e| e.shadow.as_ref()) {
        if !seen.insert(Arc::as_ptr(s) as usize) {
            continue;
        }
        n[0] += if shared(s) { s.len } else { 0 };
        n[2] += side_bytes(s);
    }
    for s in LOOSE.read().unwrap_or_else(|e| e.into_inner()).values() {
        if !seen.insert(Arc::as_ptr(s) as usize) {
            continue;
        }
        n[1] += if shared(s) { s.len } else { 0 };
        n[2] += side_bytes(s);
    }
    n.map(|b| b >> 20)
}

/// Breakdown of live `LOOSE` windows in MiB by residency (`[shared, vram]`)
/// across 4 UMA buckets: `[stream (<0x9_0000_0000), cached (>=0x9e9), wc, other]`.
pub(crate) fn loose_region_census() -> [[u64; 4]; 2] {
    let mut bytes = [[0u64; 4]; 2];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let mut seen = std::collections::HashSet::with_capacity(loose.len());
    for s in loose.values() {
        if !seen.insert(Arc::as_ptr(s) as usize) || s.place.is_some() {
            continue;
        }
        let tier = usize::from(s.card.is_some() || s.mapped || s.rebar_slice.is_some());
        let bucket = if s.start < (0x9u64 << 32) {
            0
        } else {
            match crate::wc::kind(s.start as usize) {
                crate::wc::Kind::Cached => 1,
                crate::wc::Kind::WriteCombined => 2,
                crate::wc::Kind::Unknown | crate::wc::Kind::Uncached => 3,
            }
        };
        bytes[tier][bucket] += s.len;
    }
    [bytes[0].map(|b| b >> 20), bytes[1].map(|b| b >> 20)]
}

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// `VICTORY_CARD_CENSUS=1`: the copies in the card's memory now, buffers
/// and windows apart: how many, their bytes, the bytes of title memory they
/// cover (overlaps once), and the bytes of those not asked for in 10 and
/// 60 s. One line, for the memory work.
pub(crate) fn card_census() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_CENSUS").is_some_and(|v| v == "1")) {
        return;
    }
    let live: Vec<Arc<Shadow>> = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect();
    let mut out = String::new();
    for window in [false, true] {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let (mut n, mut bytes, mut idle10, mut idle60) = (0u64, 0u64, 0u64, 0u64);
        for s in live.iter().filter(|s| s.window == window) {
            n += 1;
            bytes += s.len;
            ranges.push((s.start, s.start + s.len));
            let used = s.used.load(Ordering::Relaxed);
            if crate::host::long_ago(used, 10_000, 300) {
                idle10 += s.len;
            }
            if crate::host::long_ago(used, 60_000, 1800) {
                idle60 += s.len;
            }
        }
        ranges.sort_unstable();
        let (mut union, mut reach) = (0u64, 0u64);
        for (a, b) in ranges {
            let a = a.max(reach);
            if b > a {
                union += b - a;
                reach = b;
            }
        }
        out += &format!(
            "{}: {n} copies {} MB covering {} MB of title memory, {} MB not asked for in 10 s, {} MB in 60 s; ",
            if window { "windows" } else { "buffers" },
            bytes >> 20,
            union >> 20,
            idle10 >> 20,
            idle60 >> 20
        );
    }
    let stale = [0, 1].map(|i| crate::resource::STALE_GONE[i].load(Ordering::Relaxed));
    let tex = crate::resource::idle_census();
    tracing::info!("card copies census: {out}placed textures let go since the start because their memory went: {} ({} MB); texture blocks {} MB holding {} MB; filled textures {} MB, {} MB not used in 10 s, {} MB in 60 s", stale[0], stale[1] >> 20, crate::pool::texture_fill()[0] >> 20, crate::pool::texture_fill()[1] >> 20, tex[0] >> 20, tex[1] >> 20, tex[2] >> 20);
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for_at(address: u64, buf_len: u64, size: u64) -> Option<ID3D12Resource> {
    let least = card_min_for(address, buf_len);
    // Compare unpadded `buf_len` (not 64 KiB-rounded `size`) against `least` so
    // tiny `<64 KiB` WC buffers (e.g. 164 B per-entity buffers) are never rounded
    // up into carded D3D12 committed allocations.
    if buf_len < least && !card_all() {
        return None;
    }
    card_for_min(size, least)
}

fn card_for_min(size: u64, least: u64) -> Option<ID3D12Resource> {
    let there = card_room_for_min(size, least);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
#[allow(dead_code)]
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    card_room_for_min(size, card_limits().0)
}

fn card_room_for_min(size: u64, least: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (_, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_CARD_WINDOWS_MB")
            .unwrap_or_else(|| crate::residency::vram_policy().card_windows_mb)
            << 20
    })
}

fn window_card_percent() -> u64 {
    static PCT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PCT.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_CARD_WINDOWS_PERCENT")
            .map_or_else(|| crate::residency::vram_policy().card_windows_percent, |p| p.clamp(50, 97))
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Hard ceiling on combined CPU-mapped ReBAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`)
/// bytes across loose windows (`WINDOW_MAPPED_BYTES`) and BAR-backed
/// `send::Memory` (`SEND_BAR_BYTES`): strictly `<= 1024 MiB`.
pub(crate) const MAX_BAR_BYTES: u64 = 1024 << 20;

/// Maximum share of [`MAX_BAR_BYTES`] reserved for `send::Memory` when
/// `VICTORY_SEND_BAR=1` (`64 MiB`).
const MAX_SEND_BAR_BYTES: u64 = 64 << 20;

/// Hard VRAM usage ceiling (percent of DXGI local budget) for loose window
/// allocations (`window_room_for` / `window_mapped_for`), strictly below
/// `pool.rs:82-89`'s 87% large-texture cap (88/92 blocks).
const MAX_WINDOW_VRAM_PERCENT: u64 = 86;

/// Bytes alive of `send::Memory` buffers allocated in CPU-mapped ReBAR.
static SEND_BAR_BYTES: AtomicU64 = AtomicU64::new(0);

/// Pure BAR budget clamp: ensures configured `VICTORY_WINDOWS_BAR_MB` never
/// exceeds [`MAX_BAR_BYTES`] (and leaves [`MAX_SEND_BAR_BYTES`] headroom when
/// `VICTORY_SEND_BAR=1`).
fn clamp_window_bar_bytes(configured_mb: u64, send_bar_on: bool) -> u64 {
    let cap = if send_bar_on {
        MAX_BAR_BYTES.saturating_sub(MAX_SEND_BAR_BYTES)
    } else {
        MAX_BAR_BYTES
    };
    configured_mb.saturating_mul(1 << 20).min(cap)
}

/// Reserves `size` bytes of CPU-mapped ReBAR for `send::Memory` (`VICTORY_SEND_BAR=1`),
/// enforcing both `<= 64 MiB` for sends and `WINDOW_MAPPED_BYTES + SEND_BAR_BYTES <= 1024 MiB`.
pub(crate) fn try_reserve_send_bar(size: u64) -> bool {
    let prev = SEND_BAR_BYTES.fetch_add(size, Ordering::AcqRel);
    let next = prev.saturating_add(size);
    if next > MAX_SEND_BAR_BYTES
        || next.saturating_add(WINDOW_MAPPED_BYTES.load(Ordering::Acquire)) > MAX_BAR_BYTES
    {
        SEND_BAR_BYTES.fetch_sub(size, Ordering::AcqRel);
        return false;
    }
    true
}

/// Releases `size` bytes previously reserved by [`try_reserve_send_bar`].
pub(crate) fn release_send_bar(size: u64) {
    SEND_BAR_BYTES.fetch_sub(size, Ordering::AcqRel);
}

/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let mb = crate::residency::env_override_u64("VICTORY_WINDOWS_BAR_MB")
            .unwrap_or_else(|| crate::residency::vram_policy().windows_bar_mb);
        let send_bar = std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1");
        clamp_window_bar_bytes(mb, send_bar)
    })
}

/// How full the card may be (percent of its budget) for a window to go into
/// its CPU-mapped memory ([`window_mapped_for`]).
fn windows_bar_percent() -> u64 {
    static P: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_WINDOWS_BAR_PERCENT")
            .map_or_else(|| crate::residency::vram_policy().windows_bar_percent, |p| p.clamp(50, 97))
            .min(MAX_WINDOW_VRAM_PERCENT)
    })
}

#[cfg(test)]
fn bar_line(setting: Option<&str>) -> u64 {
    setting.and_then(|v| v.trim().parse::<u64>().ok()).map_or(80, |p| p.clamp(50, 97))
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    // `VICTORY_WINDOWS_BAR_PERCENT` (50 to 86; unset: 80): how full the card
    // may be for a window to go there. Windows are read every frame; the
    // texture cache that keeps the card near its line is not.
    if let Some([budget, used, ..]) = host.video_memory()
        && !window_vram_fits(budget, used, size, window_card_line(windows_bar_percent()))
    {
        return None;
    }
    let next = WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::AcqRel).saturating_add(size);
    if next > most || next.saturating_add(SEND_BAR_BYTES.load(Ordering::Acquire)) > MAX_BAR_BYTES {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::AcqRel);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::AcqRel);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// Minimum `CardCpu::Direct` VRAM window cap (2048 MiB) when Op-2 buffers are
/// excluded from Port 1 (`VICTORY_PORT1_NO_OP2=1`) so Op-2 windows land in
/// local VRAM instead of spilling into `shared_buffer` or consuming the 1024 MiB
/// ReBAR `GPU_UPLOAD` cap, while still strictly obeying `MAX_WINDOW_VRAM_PERCENT` (`86%`).
const OP2_WINDOW_CARD_MIN_BYTES: u64 = 2048 << 20;

#[inline]
fn op2_window_card_most(base_most: u64, no_op2_on: bool) -> u64 {
    if base_most > 0 && no_op2_on {
        base_most.max(OP2_WINDOW_CARD_MIN_BYTES)
    } else {
        base_most
    }
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    window_room_for_cap(size, window_card_most())
}

/// [`window_room_for`] for pure GPU-only Op-2 (`Segment::GpuArenaNoCpu`) windows
/// excluded from Port 1: allows up to [`OP2_WINDOW_CARD_MIN_BYTES`] in idle local
/// VRAM while strictly obeying `window_card_line(...) <= MAX_WINDOW_VRAM_PERCENT` (`86%`).
fn window_room_for_op2(size: u64) -> Option<ID3D12Resource> {
    window_room_for_cap(size, op2_window_card_most(window_card_most(), crate::port::no_op2()))
}

/// Pure VRAM-headroom admission predicate for `window_room_for` / `window_room_for_op2`
/// / `window_mapped_for`: strictly caps admission at `<= MAX_WINDOW_VRAM_PERCENT` (`86%`)
/// of `budget`, staying below `pool.rs:82-89`'s `87%` large-texture ceiling (`88/92` blocks).
#[inline]
fn window_vram_fits(budget: u64, used: u64, size: u64, line_pct: u64) -> bool {
    if budget == 0 {
        return true;
    }
    let cap_pct = line_pct.min(MAX_WINDOW_VRAM_PERCENT);
    let ceiling = (budget / 100).saturating_mul(cap_pct);
    used.saturating_add(size) <= ceiling
}

fn window_room_for_cap(size: u64, most: u64) -> Option<ID3D12Resource> {
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && !window_vram_fits(budget, used, size, window_card_line(window_card_percent()))
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let pending = {
        let mut q = DIRTY_CARDED.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut *q)
    };
    let mut out = Vec::with_capacity(pending.len());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for weak in pending {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                c.touched.store(false, Ordering::Release);
                let ranges = joined(std::mem::take(&mut *dirty));
                if relay() && !ranges.is_empty() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                ranges
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
    }
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.write().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| {
        s.place.is_none()
            && !s.is_rebar_wc()
            && !s.data_ptr().is_null()
            && s.watched.load(Ordering::Relaxed) == 1
    });
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied: Vec<u64> = shadow.copied.iter().map(|v| v.load(Ordering::Acquire)).collect();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.data_ptr().add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 512 << 10 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature check confirmed AVX2 support.
        return unsafe { merge_piece_avx2(now, held, title) };
    }
    merge_piece_scalar(now, held, title)
}

fn merge_piece_scalar(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_piece_avx2(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    use std::arch::x86_64::*;

    let n = now.len().min(held.len()).min(title.len());
    let mut i = 0usize;
    let mut any_diff = false;
    let np = now.as_ptr();
    let hp = held.as_mut_ptr();
    let tp = title.as_mut_ptr();

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` keeps all unaligned 32-byte loads/stores in bounds.
        unsafe {
            let v_n = _mm256_loadu_si256(np.add(i).cast::<__m256i>());
            let v_h = _mm256_loadu_si256(hp.add(i).cast::<__m256i>());
            let eq = _mm256_cmpeq_epi8(v_n, v_h);
            if _mm256_movemask_epi8(eq) == -1 {
                i += 32;
                continue;
            }
            let v_t = _mm256_loadu_si256(tp.add(i).cast::<__m256i>());
            let merged = _mm256_blendv_epi8(v_n, v_t, eq);
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(merged, v_t)) != -1 {
                _mm256_storeu_si256(tp.add(i).cast::<__m256i>(), merged);
                any_diff = true;
            }
            _mm256_storeu_si256(hp.add(i).cast::<__m256i>(), v_n);
        }
        i += 32;
    }
    if i < n {
        any_diff |= merge_piece_scalar(&now[i..n], &mut held[i..n], &mut title[i..n]);
    }
    any_diff
}

#[cfg(test)]
mod merge_piece_tests {
    use super::{merge_piece, merge_piece_scalar};

    #[test]
    fn avx2_merge_piece_matches_scalar_across_lengths_and_patterns() {
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 32) as u8
        };
        for len in [0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 256, 4096] {
            for pattern in 0..6 {
                let held0: Vec<u8> = (0..len).map(|_| next_u8()).collect();
                let mut now = held0.clone();
                let mut title0 = held0.clone();
                for k in 0..len {
                    let r = next_u8();
                    if pattern == 1 || (pattern >= 3 && r < 24) {
                        now[k] = now[k].wrapping_add(3);
                    }
                    if pattern == 2 || (pattern >= 4 && (r & 0xF0) == 0x30) {
                        title0[k] = title0[k].wrapping_add(9);
                    }
                    if pattern == 5 && (r & 0x07) == 0 {
                        let v = held0[k].wrapping_add(5);
                        now[k] = v;
                        title0[k] = v;
                    }
                }
                let (mut h1, mut t1) = (held0.clone(), title0.clone());
                let (mut h2, mut t2) = (held0.clone(), title0.clone());
                assert_eq!(merge_piece_scalar(&now, &mut h1, &mut t1), merge_piece(&now, &mut h2, &mut t2));
                assert_eq!((&h1, &t1), (&h2, &t2));
            }
        }
    }
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// Original subtraction, retained for small batches and degenerate spans.
fn snapshot_parts_pairwise(
    range: (usize, usize),
    pending: &[(usize, usize)],
    inside: impl Fn((usize, usize)) -> (usize, usize),
) -> Vec<(usize, usize)> {
    let mut parts = vec![range];
    for &span in pending {
        let (a, e) = inside(span);
        let mut rest = Vec::with_capacity(parts.len() + 1);
        for (from, to) in parts {
            if e <= from || a >= to {
                rest.push((from, to));
                continue;
            }
            if from < a {
                rest.push((from, a));
            }
            if e < to {
                rest.push((e, to));
            }
        }
        parts = rest;
        if parts.is_empty() {
            break;
        }
    }
    parts
}

/// Compute the uncovered snapshot intervals without repeatedly rebuilding
/// the remaining ranges. Keep the exact old boundaries for empty spans,
/// which can split an interval despite containing no bytes.
fn snapshot_parts(
    range: (usize, usize),
    pending: &[(usize, usize)],
    inside: impl Fn((usize, usize)) -> (usize, usize),
) -> Vec<(usize, usize)> {
    let (from, to) = range;
    if pending.len() < 32 || from >= to {
        return snapshot_parts_pairwise(range, pending, inside);
    }
    let mut skip = Vec::new();
    for &span in pending {
        let (a, b) = inside(span);
        if b <= from || a >= to {
            continue;
        }
        if a >= b {
            return snapshot_parts_pairwise(range, pending, inside);
        }
        if a <= from && b >= to {
            return Vec::new();
        }
        skip.push((a, b));
    }
    outside(from, to, skip)
}

#[cfg(test)]
mod snapshot_sweep_tests {
    use super::{snapshot_parts, snapshot_parts_pairwise};

    #[test]
    fn snapshot_sweep_matches_pairwise() {
        let mut seed = 123456789u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize
        };
        for count in [0, 1, 31, 32, 33, 128, 1024, 2800] {
            for _ in 0..32 {
                let pending: Vec<_> = (0..count).map(|_| {
                    let a = next() % 32768;
                    (a, a + 1 + next() % 256)
                }).collect();
                let inside = |(a, b): (usize, usize)| (a.clamp(32, 32700), b.clamp(32, 32700));
                let a = next() % 16000;
                let b = a + 1 + next() % 16000;
                let range = inside((a, b));
                assert_eq!(snapshot_parts(range, &pending, inside),
                    snapshot_parts_pairwise(range, &pending, inside));
            }
        }
        let identity = |r| r;
        let mut pending: Vec<_> = (0..2800).map(|i| (i * 8 + 2, i * 8 + 4)).collect();
        for range in [(0, 22400), (8, 16), (9, 9), (50000, 60000)] {
            assert_eq!(snapshot_parts(range, &pending, identity),
                snapshot_parts_pairwise(range, &pending, identity));
        }
        pending.push((5, 5));
        assert_eq!(snapshot_parts((0, 22400), &pending, identity),
            snapshot_parts_pairwise((0, 22400), &pending, identity));
        pending.push((0, 22400));
        assert!(snapshot_parts((0, 22400), &pending, identity).is_empty());
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = crate::phase2_prof::lock_mutex(crate::phase2_prof::lock::L_SHADOW_POOL, &POOL);
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    let kept = if crate::residency::limited_host_ram() { 80 << 20 } else { 512 << 20 };
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept_count, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept_count > 0 && total > kept {
            break;
        }
        kept_count += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept_count);
    drop(pool);
    drop(gone);
}

pub(crate) fn trim_snapshots() {
    let gone = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Default spin duration (microseconds) before [`EachPool`] workers park on
/// the condvar (`VICTORY_WIDE_SPIN`; `0` disables spinning).
const DEFAULT_WIDE_SPIN_US: u64 = 50;

fn wide_spin_us_from(val: Option<&str>) -> u64 {
    val.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_WIDE_SPIN_US)
}

fn wide_spin_us() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| wide_spin_us_from(std::env::var("VICTORY_WIDE_SPIN").ok().as_deref()))
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (50 by default; `0`: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    let most = wide_spin_us();
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// Default helper thread count for [`wide`]: capped at `3` on `<=12`-LP CPUs
/// so `ABOVE_NORMAL` `victory-wide` workers do not oversubscribe alongside
/// `victory-submit` and `victory-list`; up to `6` on `>12`-LP CPUs.
fn default_wide_threads(logical_cpus: usize) -> usize {
    let cap = if logical_cpus <= 12 { 3 } else { 6 };
    (logical_cpus * 3 / 4).clamp(2, cap)
}

fn wide_threads_from(val: Option<&str>, logical_cpus: usize) -> usize {
    val.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| (1..=15).contains(n))
        .unwrap_or_else(|| default_wide_threads(logical_cpus))
}

/// How many threads are kept for [`wide`]: `VICTORY_WIDE_THREADS=<n>` (1-15),
/// else [`default_wide_threads`].
fn wide_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(8, |n| n.get());
        wide_threads_from(std::env::var("VICTORY_WIDE_THREADS").ok().as_deref(), cpus)
    })
}

#[derive(Clone, Copy)]
struct EachWork(*const (dyn Fn(usize) + Sync));

// SAFETY: the closure is `Sync` and `EachPool::each` waits for every worker
// before returning.
unsafe impl Send for EachWork {}
unsafe impl Sync for EachWork {}

struct EachState {
    work: Option<EachWork>,
    running: usize,
    panicked: bool,
}

/// Zero-allocation work-stealing pool shared by [`wide_each`] and [`wide`].
struct EachPool {
    state: Mutex<EachState>,
    more: std::sync::Condvar,
    idle: std::sync::Condvar,
    turn: Mutex<()>,
    next: std::sync::atomic::AtomicUsize,
    count: std::sync::atomic::AtomicUsize,
    /// Nonzero while a batch may still have work, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    threads: usize,
}

thread_local! {
    static IN_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn each_pool() -> &'static EachPool {
    static POOL: std::sync::OnceLock<EachPool> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let threads = wide_threads();
    let pool = POOL.get_or_init(|| EachPool {
        state: Mutex::new(EachState {
            work: None,
            running: 0,
            panicked: false,
        }),
        more: std::sync::Condvar::new(),
        idle: std::sync::Condvar::new(),
        turn: Mutex::new(()),
        next: std::sync::atomic::AtomicUsize::new(0),
        count: std::sync::atomic::AtomicUsize::new(0),
        there: std::sync::atomic::AtomicUsize::new(0),
        threads,
    });
    STARTED.call_once(|| {
        for i in 0..threads {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                IN_WIDE.set(true);
                let pool = POOL.get().expect("made above");
                let mut priority = crate::cores::Priority::new();
                loop {
                    priority.keep();
                    spin(|| pool.there.load(Ordering::Acquire) > 0);
                    let (work, first, batch_count) = {
                        let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(work) = state.work {
                                let batch_count = pool.count.load(Ordering::Acquire);
                                let i = pool.next.fetch_add(1, Ordering::AcqRel);
                                if i < batch_count {
                                    state.running += 1;
                                    break (work, i, batch_count);
                                }
                            }
                            state = pool.more.wait(state).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _working = crate::timeline::span("a job for another thread");
                    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        // SAFETY: `state.work` stays valid until `state.running == 0` after `each` waits.
                        unsafe {
                            (*work.0)(first);
                            loop {
                                let i = pool.next.fetch_add(1, Ordering::AcqRel);
                                if i >= batch_count {
                                    break;
                                }
                                (*work.0)(i);
                            }
                        }
                    }));
                    let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.running -= 1;
                    state.panicked |= ran.is_err();
                    if state.running == 0 {
                        pool.idle.notify_all();
                    }
                }
            });
        }
    });
    pool
}

impl EachPool {
    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads == 0 || IN_WIDE.get() {
            (0..count).for_each(f);
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                IN_WIDE.set(false);
            }
        }
        IN_WIDE.set(true);
        let _reset = Reset;
        let _wide = crate::timeline::span("work spread over threads");
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `f` outlives all workers because `each` waits for `state.running == 0` before returning.
        let work = EachWork(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f)
        });
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.next.store(0, Ordering::Release);
            self.count.store(count, Ordering::Release);
            state.work = Some(work);
            state.panicked = false;
            self.there.store(count, Ordering::Release);
        }
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let i = self.next.fetch_add(1, Ordering::AcqRel);
                if i >= count {
                    break;
                }
                f(i);
            }
        }));
        self.next.store(count, Ordering::Release);
        self.there.store(0, Ordering::Release);
        spin(|| self.state.try_lock().is_ok_and(|s| s.running == 0));
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.work = None;
        while state.running > 0 {
            state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let panicked = state.panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of shadow::wide_each panicked");
    }
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let slots: Vec<Mutex<Option<Job>>> = jobs.into_iter().map(|j| Mutex::new(Some(j))).collect();
    each_pool().each(slots.len(), &|i| {
        if let Some(job) = slots[i].lock().unwrap_or_else(|e| e.into_inner()).take() {
            job();
        }
    });
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync) {
    each_pool().each(n, &work);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 512 << 10;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            if shadow.in_place() || shadow.rebar_slice.is_some() {
                if shadow.is_rebar_wc() {
                    crate::rebar_arena::note_cpu_read_guard_hit();
                }
                return (0, 0, 0, 0, 0, false);
            }
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (
                    shadow.data_ptr() as usize,
                    before.as_ptr() as usize,
                    shadow.start as usize,
                    from,
                    to,
                    shadow.mapped,
                ),
                None => (0, 0, 0, 0, 0, false),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to, and whether
/// the source is a legacy WC BAR mapping): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize, bool)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place, plus WC flag.
    type Part = (usize, usize, usize, usize, usize, usize, usize, bool);
    let found: Mutex<Found> = Mutex::default();
    let mut groups: Vec<Vec<Part>> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, groups: &mut Vec<Vec<Part>>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            groups.push(group);
        }
    };
    let count = scans.len();
    for (which, (data, before, start, from, to, wc_mapped)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place, wc_mapped));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut groups);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut groups);
    let run_group = |i: usize| {
        let g = &groups[i];
        let mut mine: Found = Vec::with_capacity(g.len());
        let mut wc_stage: Vec<u8> = Vec::new();
        for &(data, before, start, from, to, which, place, wc_mapped) in g {
            let mut pieces = Vec::new();
            let mut at = from;
            if wc_mapped {
                crate::rebar_arena::note_cpu_read_guard_hit();
                wc_stage.resize(PIECE, 0);
            }
            while at < to {
                let n = (PIECE - (start + at) % PIECE).min(to - at);
                // SAFETY: inside the copy's mapping and its snapshot
                // (which holds the copy's bytes at the copy's offsets);
                // nothing writes either while a submission's results
                // are compared.
                let old = unsafe { std::slice::from_raw_parts((before + at) as *const u8, n) };
                let differs = if wc_mapped {
                    // Stage WC BAR via `vmovntdqa` (`454 MB/s`) instead of scalar/AVX2 WC reads.
                    // SAFETY: `data + at` is readable for `n <= PIECE` bytes.
                    unsafe {
                        crate::rebar_arena::read_wc_nt(wc_stage.as_mut_ptr(), (data + at) as *const u8, n);
                    }
                    &wc_stage[..n] != old
                } else {
                    let now = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                    now != old
                };
                if differs {
                    pieces.push((at, n));
                }
                at += n;
            }
            mine.push((which, place, pieces));
        }
        found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
    };
    if groups.len() <= 1 {
        if groups.len() == 1 {
            run_group(0);
        }
    } else {
        // Run landing diff scans on the dedicated `victory-land` pool so
        // `victory-relay` never contends with `victory-submit` on `EachPool::turn`.
        crate::land::each(groups.len(), &run_group);
    }
    let mut found = found.into_inner().unwrap_or_else(|e| e.into_inner());
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to, false));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0, false));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }

    #[test]
    fn wide_spin_and_thread_cap_defaults_and_overrides() {
        use super::{DEFAULT_WIDE_SPIN_US, default_wide_threads, wide_spin_us_from, wide_threads_from};
        assert_eq!(DEFAULT_WIDE_SPIN_US, 50);
        assert_eq!(wide_spin_us_from(None), 50);
        assert_eq!(wide_spin_us_from(Some("0")), 0);
        assert_eq!(wide_spin_us_from(Some("120")), 120);
        assert_eq!(wide_spin_us_from(Some("invalid")), 50);

        // <=12-LP CPUs (including 6c/12t Ryzen 5 5600) cap at 3 helpers.
        assert_eq!(default_wide_threads(2), 2);
        assert_eq!(default_wide_threads(8), 3);
        assert_eq!(default_wide_threads(12), 3);
        // >12-LP CPUs scale up to 6 helpers.
        assert_eq!(default_wide_threads(16), 6);
        assert_eq!(default_wide_threads(24), 6);
        // Explicit env overrides default cap within 1..=15.
        assert_eq!(wide_threads_from(None, 12), 3);
        assert_eq!(wide_threads_from(Some("1"), 12), 1);
        assert_eq!(wide_threads_from(Some("5"), 12), 5);
        assert_eq!(wide_threads_from(Some("0"), 12), 3);
        assert_eq!(wide_threads_from(Some("99"), 12), 3);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// Since the last frame-rate line, where [`Shadow::merge_under_writes`]'s
/// time went, in ns: 0 asking which pages were written, 1 finding the
/// stale ones, 2 waiting for the locks, 3 the pages compared (the wall
/// time), 4 noting the runs; summed over threads: 5 reading title memory,
/// 6 comparing and putting in. Then 7 (unused), 8 stale pages, 9 calls.
pub(crate) static UNDER_NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn under_ns(i: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    UNDER_NS[i].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

/// [`UNDER_NS`], taken.
pub(crate) fn under_stats() -> [u64; 10] {
    std::array::from_fn(|i| UNDER_NS[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Adds the time since it was made to [`UNDER_NS`]`[6]` when dropped.
struct Compared(std::time::Instant);

impl Drop for Compared {
    fn drop(&mut self) {
        under_ns(6, self.0);
    }
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.is_empty() {
                runs.reserve(64);
            }
            runs.push((from, len));
        }
    };
    let n = title.len();
    let ones = _mm256_set1_epi32(-1);
    let mut i = 0;
    while i + 128 <= n {
        // SAFETY: inside both slices (`i + 128 <= n`).
        unsafe {
            let tp = title.as_ptr().add(i);
            let hp = held.as_ptr().add(i);
            let eq0 = _mm256_cmpeq_epi32(_mm256_loadu_si256(tp.cast()), _mm256_loadu_si256(hp.cast()));
            let eq1 = _mm256_cmpeq_epi32(_mm256_loadu_si256(tp.add(32).cast()), _mm256_loadu_si256(hp.add(32).cast()));
            let eq2 = _mm256_cmpeq_epi32(_mm256_loadu_si256(tp.add(64).cast()), _mm256_loadu_si256(hp.add(64).cast()));
            let eq3 = _mm256_cmpeq_epi32(_mm256_loadu_si256(tp.add(96).cast()), _mm256_loadu_si256(hp.add(96).cast()));
            let all_eq = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
            if _mm256_testc_si256(all_eq, ones) == 0 {
                let m0 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq0)) as u8;
                let m1 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq1)) as u8;
                let m2 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq2)) as u8;
                let m3 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq3)) as u8;
                let mut differ = u32::from(m0)
                    | (u32::from(m1) << 8)
                    | (u32::from(m2) << 16)
                    | (u32::from(m3) << 24);
                while differ != 0 {
                    let first = differ.trailing_zeros();
                    let count = (differ >> first).trailing_ones();
                    push(i + 4 * first as usize, 4 * count as usize);
                    if first + count >= 32 {
                        break;
                    }
                    differ &= u32::MAX << (first + count);
                }
            }
        }
        i += 128;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether [`Shadow::merge_under_writes`] puts the title's bytes into the
/// CPU's side of a copy in the card's memory as it compares, a block of 32
/// bytes where one of its words differs (`VICTORY_UNDER_FUSED=0`: the runs
/// are found first and copied one by one afterwards, as before). The same
/// bytes end up there: the words of a block that do not differ are equal.
/// In session play-1125-1724 a frame had 190,000 runs in 400 pages, each
/// a copy of a few bytes of its own.
fn under_fused() -> bool {
    crate::toggled!("VICTORY_UNDER_FUSED")
}

/// [`word_runs`], and every 32-byte block of `held` in which a word differs
/// takes `title`'s bytes (the words of the tail that differ, one by one):
/// `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2(title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2(title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.is_empty() {
                runs.reserve(64);
            }
            runs.push((from, len));
        }
    };
    let n = title.len();
    let ones = _mm256_set1_epi32(-1);
    let mut i = 0;
    while i + 128 <= n {
        // SAFETY: inside both slices (`i + 128 <= n`).
        unsafe {
            let tp = title.as_ptr().add(i);
            let hp = held.as_mut_ptr().add(i);
            let now0 = _mm256_loadu_si256(tp.cast());
            let now1 = _mm256_loadu_si256(tp.add(32).cast());
            let now2 = _mm256_loadu_si256(tp.add(64).cast());
            let now3 = _mm256_loadu_si256(tp.add(96).cast());

            let eq0 = _mm256_cmpeq_epi32(now0, _mm256_loadu_si256(hp.cast()));
            let eq1 = _mm256_cmpeq_epi32(now1, _mm256_loadu_si256(hp.add(32).cast()));
            let eq2 = _mm256_cmpeq_epi32(now2, _mm256_loadu_si256(hp.add(64).cast()));
            let eq3 = _mm256_cmpeq_epi32(now3, _mm256_loadu_si256(hp.add(96).cast()));

            let all_eq = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
            if _mm256_testc_si256(all_eq, ones) == 0 {
                let m0 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq0)) as u8;
                let m1 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq1)) as u8;
                let m2 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq2)) as u8;
                let m3 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq3)) as u8;
                if m0 != 0 { _mm256_storeu_si256(hp.cast(), now0); }
                if m1 != 0 { _mm256_storeu_si256(hp.add(32).cast(), now1); }
                if m2 != 0 { _mm256_storeu_si256(hp.add(64).cast(), now2); }
                if m3 != 0 { _mm256_storeu_si256(hp.add(96).cast(), now3); }

                let mut differ = u32::from(m0)
                    | (u32::from(m1) << 8)
                    | (u32::from(m2) << 16)
                    | (u32::from(m3) << 24);
                while differ != 0 {
                    let first = differ.trailing_zeros();
                    let count = (differ >> first).trailing_ones();
                    push(i + 4 * first as usize, 4 * count as usize);
                    if first + count >= 32 {
                        break;
                    }
                    differ &= u32::MAX << (first + count);
                }
            }
        }
        i += 128;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PAGE, PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs, word_runs_put};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_put_finds_the_word_runs_and_puts_the_title_in() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..300 {
            let n = [PAGE, 4096, 256, 260, 4, 0, 1000][round % 7];
            let held: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut title = held.clone();
            // Sparse words, dense stretches, single bytes of words.
            let changes = (next() % 600) as usize;
            for _ in 0..changes.min(n) {
                let at = (next() as usize) % n.max(1);
                let len = [1, 3, 4, 40, 300][(next() % 5) as usize].min(n - at);
                for b in &mut title[at..at + len] {
                    *b = b.wrapping_add(1 + (next() % 255) as u8);
                }
            }
            let want = word_runs(0, &title, &held);
            let mut merged = held.clone();
            let runs = word_runs_put(0, &title, &mut merged);
            assert_eq!(runs, want, "round {round}");
            assert_eq!(merged, title, "round {round}");
            // At most this many runs of more than 256 bytes (the page's
            // copies of their own, `merge_page_under_writes`).
            assert!(runs.iter().filter(|r| r.1 > 256).count() <= n / 260 + 1, "round {round}");
        }
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn live_stats() -> (u64, u64, u64) {
    (
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        KEPT_BYTES.load(Ordering::Relaxed),
    )
}

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.clamped_to_hole.load(Ordering::Acquire) {
            CLAMPED_COUNT.fetch_sub(1, Ordering::Relaxed);
            clamped_cell_dec_span(self.start, self.len);
        }
        if self.rebar_direct {
            // Direct ReBAR regions are owned by `rebar_arena::REBAR_DIRECT_REGIONS`,
            // never counted in `LIVE` or `inplace::gone`.
            return;
        }
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if let Some(slice) = self.rebar_slice.take() {
            crate::rebar_arena::free_pool4_slice(slice);
        }
        if crate::census::on() {
            let owned = self.card_owned.get_mut().unwrap_or_else(|e| e.into_inner());
            for (from, to) in owned.iter() {
                crate::census::forget(from, to);
            }
        }
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if card.vram_counted {
                if window {
                    WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
                } else {
                    CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
                }
            }
            if card.by_address_vram {
                BY_ADDRESS_USED.fetch_sub(card.size, Ordering::Relaxed);
                BY_ADDRESS_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[AtomicU64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base).map(|v| v.load(Ordering::Acquire)) {
            None => false,
            Some(0) => true,
            Some(at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5].map(AtomicU64::new);
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }

    #[test]
    fn zero_byte_update_fast_skips_clean_and_pending_ranges() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        struct EndOnce;
        impl Drop for EndOnce {
            fn drop(&mut self) {
                crate::watch::ask_once_end();
            }
        }
        // SAFETY: fresh write-watched pages owned by this test.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // SAFETY: committed write-watched memory owned by this test. Pre-fault
        // all 4 KiB demand-zero pages before the initial copy so reading them
        // during the first `update` does not trigger new Windows write-watch bits.
        unsafe {
            std::ptr::write_bytes(p as *mut u8, 0, 2 * PAGE);
            (p as *mut u8).write_volatile(0xAA);
            ((p + PAGE) as *mut u8).write_volatile(0xBB);
        }
        let mut side = vec![0u8; 2 * PAGE];
        let copy = Shadow::unbacked(p as u64, side.as_mut_ptr(), (2 * PAGE) as u64, false);
        let initial = copy.update(p, 2 * PAGE);
        assert_eq!(initial, 2 * PAGE);
        assert_eq!(side[0], 0xAA);
        assert_eq!(side[PAGE], 0xBB);

        // No new CPU writes: second update fast-skips with 0 bytes copied.
        assert_eq!(copy.update(p, 2 * PAGE), 0);

        let _end = EndOnce;
        crate::watch::ask_once(&[(p, p + 2 * PAGE)]);
        assert!(copy.nothing_new(p, 2 * PAGE));

        // Mark page 0 as pending shader write and mutate title memory on page 0.
        copy.pending.lock().unwrap_or_else(|e| e.into_inner()).push((p, p + PAGE));
        copy.pending_count.store(1, Ordering::Release);
        // SAFETY: committed write-watched memory owned by this test.
        unsafe { (p as *mut u8).write_volatile(0xCC) };
        crate::watch::ask_once(&[(p, p + 2 * PAGE)]);

        // Fully covered by pending -> fast-skipped by nothing_new and 0-byte update.
        assert!(copy.nothing_new(p, PAGE));
        assert_eq!(copy.update(p, PAGE), 0);
        assert_eq!(side[0], 0xAA);

        // Partially covered by pending while uncovered page 1 is clean -> fast-skipped!
        assert!(copy.nothing_new(p, 2 * PAGE));

        // Write to uncovered page 1 -> must NOT skip and must copy only uncovered page 1.
        // SAFETY: committed write-watched memory owned by this test.
        unsafe { ((p + PAGE + 64) as *mut u8).write_volatile(0xDD) };
        crate::watch::ask_once(&[(p, p + 2 * PAGE)]);
        assert!(!copy.nothing_new(p, 2 * PAGE));
        let copied = copy.update(p, 2 * PAGE);
        assert!(copied > 0, "dirty uncovered gap must be copied");
        assert_eq!(side[PAGE + 64], 0xDD);
        assert_eq!(side[0], 0xAA, "pending shader-written page must not be overwritten");

        drop(_end);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let pages = s.copied.iter().filter(|at| at.load(Ordering::Relaxed) != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Optional byte cap for loose title-window copies, in MiB. Unset or `0`
/// keeps today's sweep. A positive value caps the copies only in the Watch
/// and High RAM bands; Calm is unchanged.
fn window_budget() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        let mb = crate::residency::env_override_u64("VICTORY_WINDOW_BUDGET_MB")
            .unwrap_or_else(|| crate::residency::vram_policy().window_budget_mb);
        (mb > 0).then(|| mb.saturating_mul(1 << 20))
    })
}

/// Oldest eligible copies to remove until their unique bytes fit `keep`.
/// Entries are `(last-used moment, bytes, unique copy identity)`, already
/// sorted oldest first; one copy standing under several keys counts once.
fn window_victims(entries: &[(u64, u64, usize)], keep: u64) -> Vec<usize> {
    let mut left = 0u64;
    let mut seen = std::collections::HashSet::new();
    for &(_, bytes, id) in entries {
        if seen.insert(id) {
            left = left.saturating_add(bytes);
        }
    }
    let mut out = Vec::new();
    for (i, &(_, bytes, id)) in entries.iter().enumerate() {
        if left <= keep {
            break;
        }
        if seen.remove(&id) {
            left = left.saturating_sub(bytes);
            out.push(i);
        }
    }
    out
}

/// The PC's memory was short at the last sweep ([`let_go_idle`]: RAM band
/// Watch or High, or the shared GPU memory 70 % used).
static RAM_TIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether windows of title memory come before new textures in the card's
/// memory now: the PC's memory is short ([`RAM_TIGHT`]) and
/// `VICTORY_RAM_TIGHT_WINDOWS` is not `0`. Then a window may go to the card
/// up to one point under the textures' line (not 89-90 %), textures are
/// made up to three points under their line (`crate::resource::room`), and
/// windows on the card are not let go to come back in the PC's memory. In
/// the user's drive of 2026-11-29 the card stood at 95-97 % of its budget,
/// every new window went into the PC's memory (1.4 -> 6.4 GB) and the PC
/// paged: frames of 100-400 ms.
/// Only on PCs with 20 GiB of RAM or less (`VICTORY_RAM_TIGHT_WINDOWS=1`:
/// any PC, `0`: none): on bigger ones the working set alone counted as tight
/// for the whole run (issue #15) and windows crowded textures off the card.
pub(crate) fn ram_tight() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_RAM_TIGHT_WINDOWS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => crate::residency::host_ram_bytes().is_some_and(|b| b <= 20 << 30),
    }) && RAM_TIGHT.load(Ordering::Relaxed)
}

#[inline]
fn vram_windows_warm() -> bool {
    crate::pool::texture_room() >= (256 << 20) && crate::resource::targets_room_kept() == 0
}

/// Pure helper for [`window_card_line`], capped strictly at
/// [`MAX_WINDOW_VRAM_PERCENT`] (`86%`) to stay below `pool.rs:82-89`'s `87%`
/// large-texture ceiling (`88/92` blocks).
fn window_card_line_for(base: u64, tight: bool, warm: bool, texture_room_pct: u64) -> u64 {
    let line = if tight {
        let target = if warm {
            MAX_WINDOW_VRAM_PERCENT
        } else {
            80.min(texture_room_pct.saturating_sub(4))
        };
        base.max(target)
    } else {
        base
    };
    line.min(MAX_WINDOW_VRAM_PERCENT)
}

/// The line (percent of the card's budget) under which a window may go into
/// the card's memory: `base`, or while [`ram_tight`] on a PC with 20 GiB of
/// RAM or less two-phase (`80%` during world warm-up so textures finish
/// loading, `86%` once warm so scattered windows stay in idle GDDR6 while
/// strictly respecting `pool.rs:82-89`'s `87%` texture ceiling).
fn window_card_line(base: u64) -> u64 {
    window_card_line_for(
        base,
        ram_tight(),
        vram_windows_warm(),
        crate::residency::vram_policy().texture_room_percent,
    )
}

/// Kept between sweeps so one sample near a watermark does not toggle the
/// policy on the next submission.
static WINDOW_BAND: std::sync::Mutex<crate::host::RamBand> =
    std::sync::Mutex::new(crate::host::RamBand::Calm);

/// How long a window nothing asked for is kept, in milliseconds, in place
/// of what free memory decides (`VICTORY_WINDOW_IDLE_MS`; unset, that; no
/// less than 2 s, `crate::texture::idle_ms`). With 12 GiB or more free that
/// is five minutes.
fn window_idle_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// How long a window in the card's memory nothing asked for is kept while
/// the card has room, in milliseconds (`VICTORY_CARD_WINDOW_IDLE_MS`; ten
/// minutes before). Each such byte is video memory and as much of the PC's
/// commit (the driver charges both): the beach save held ~1 GB of windows
/// not asked for in a minute.
fn card_window_idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOW_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(600_000)
            .max(2_000)
    })
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
/// Recently unmapped/remapped title ranges queued by `watch::title_memory_*`
/// so `let_go_idle` can detect idle `LOOSE` windows whose inner assets were
/// unmapped even when byte 0 of the 4 MiB cell stays mapped.
static UNMAPPED_LOOSE_RANGES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Records `[at, at + len)` as unmapped or remapped for idle `LOOSE` window sweeps.
pub(crate) fn note_unmapped_range(at: usize, len: usize) {
    if at == 0 || len == 0 {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    let mut q = UNMAPPED_LOOSE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() < 4096 {
        q.push((start, end));
    }
}

/// Clamps `[asked_lo, asked_hi)` to `[start, start + len)`, falling back to
/// `(start, start + 1)` when unset or empty.
fn asked_span(start: u64, len: u64, asked_lo: u64, asked_hi: u64) -> (u64, u64) {
    let win_end = start.saturating_add(len.max(1));
    if asked_lo == u64::MAX || asked_lo >= asked_hi {
        return (start, start.saturating_add(1));
    }
    let lo = asked_lo.clamp(start, win_end);
    let hi = asked_hi.clamp(lo, win_end);
    if lo >= hi {
        (start, start.saturating_add(1))
    } else {
        (lo, hi)
    }
}

/// Returns up to 4 representative addresses inside `[lo, hi)` for commitment checks.
fn sample_points(lo: u64, hi: u64) -> ([u64; 4], usize) {
    let mut pts = [lo, 0, 0, 0];
    let mut n = 1usize;
    let span = hi.saturating_sub(lo);
    if span > 65536 {
        pts[n] = lo + span / 3;
        n += 1;
        pts[n] = lo + (span * 2) / 3;
        n += 1;
    }
    if hi > lo.saturating_add(1) {
        pts[n] = hi - 1;
        n += 1;
    }
    (pts, n)
}

fn loose_asked_uncommitted(s: &Shadow) -> bool {
    let (lo, hi) = asked_span(
        s.start,
        s.len,
        s.asked[0].load(Ordering::Relaxed),
        s.asked[1].load(Ordering::Relaxed),
    );
    let (pts, n) = sample_points(lo, hi);
    pts[..n].iter().all(|&p| !crate::texture::committed(p as *const u8, 1))
}

fn span_covered_by_unmapped(lo: u64, hi: u64, merged: &[(u64, u64)]) -> bool {
    if merged.is_empty() || lo >= hi {
        return false;
    }
    let idx = merged.partition_point(|&(s, _)| s <= lo);
    idx > 0 && merged[idx - 1].1 >= hi
}

fn span_overlaps_unmapped(lo: u64, hi: u64, merged: &[(u64, u64)]) -> bool {
    if merged.is_empty() || lo >= hi {
        return false;
    }
    let idx = merged.partition_point(|&(_, e)| e <= lo);
    idx < merged.len() && merged[idx].0 < hi
}

fn drain_merged_unmapped_loose() -> Vec<(u64, u64)> {
    let mut raw = {
        let mut q = UNMAPPED_LOOSE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut *q)
    };
    raw.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(raw.len());
    for (s, e) in raw {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    merged
}

pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let merged_unmapped = drain_merged_unmapped_loose();
    let lazy_candidates: Vec<Arc<Shadow>> = {
        let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        carded.retain(|w| w.strong_count() > 0);
        let now_ms = crate::host::coarse_ms();
        carded
            .iter()
            .filter_map(|w| w.upgrade())
            .filter(|s| {
                s.pending_count.load(Ordering::Acquire) == 0
                    && matches!(
                        s.card.as_ref().map(|c| &c.cpu),
                        Some(CardCpu::LazyCpu(lp))
                            if !lp.is_empty()
                                && now_ms.saturating_sub(lp.last_used_ms.load(Ordering::Relaxed)) >= 10_000
                    )
            })
            .collect()
    };
    for s in lazy_candidates {
        if let Some(Card { cpu: CardCpu::LazyCpu(lp), .. }) = &s.card {
            // Lock hierarchy: `pending` -> `flights` -> `merging` -> `before`.
            let pending = s.pending.lock().unwrap_or_else(|e| e.into_inner());
            let flights = s.flights.lock().unwrap_or_else(|e| e.into_inner());
            if pending.is_empty() && flights.is_empty() {
                let _merging = s.merging.write().unwrap_or_else(|e| e.into_inner());
                let _before = s.before.lock().unwrap_or_else(|e| e.into_inner());
                let _ = lp.clear();
            }
        }
    }
    let budget = window_budget();
    // `VICTORY_WINDOW_IDLE_MS` replaces what free memory decides; the RAM
    // bands below can still shorten it.
    let mut idle_ms =
        crate::texture::idle_ms(window_idle_ms(), crate::host::ram_idle_ms(crate::host::available_physical_ram()));
    let mut keep = u64::MAX;
    let mut tight = false;
    let critical = crate::residency::critical_commit();
    if let Some((working, private, free, commit, total, limit)) = crate::host::ram_sample() {
        let mut band = WINDOW_BAND.lock().unwrap_or_else(|e| e.into_inner());
        *band = crate::host::ram_band(*band, working, private, free, commit, total, limit);
        tight = *band != crate::host::RamBand::Calm;
        match (*band, budget) {
            (crate::host::RamBand::Watch, Some(bytes)) => {
                idle_ms = idle_ms.min(10_000);
                keep = (bytes / 4).min(64 << 20);
            }
            (crate::host::RamBand::High, _) => {
                if critical {
                    idle_ms = idle_ms.min(2_000);
                    keep = 0;
                } else {
                    idle_ms = idle_ms.min(5_000);
                    keep = budget.map_or(64 << 20, |b| (b / 2).min(64 << 20));
                }
            }
            _ => {}
        }
    }
    let vmem = host().and_then(|h| h.video_memory());
    if let Some([_, _, shared_budget, shared_used]) = vmem
        && shared_budget > 0
        && u128::from(shared_used) * 100 >= u128::from(shared_budget) * 70
    {
        tight = true;
        if critical {
            idle_ms = idle_ms.min(2_000);
            keep = 0;
        } else {
            idle_ms = idle_ms.min(5_000);
            keep = keep.min(budget.map_or(64 << 20, |b| (b / 2).min(64 << 20)));
        }
    }
    RAM_TIGHT.store(tight, Ordering::Relaxed);
    // While the PC's memory is short a window let go from the card comes
    // back in the PC's memory ([`ram_tight`]): only a card past its budget
    // lets them go then.
    let card_over = vmem.is_some_and(|[v_budget, v_used, ..]| v_budget > 0 && u128::from(v_used) * 100 >= u128::from(v_budget) * 99);
    // When VRAM window quotas (`WINDOW_CARD_BYTES` / `WINDOW_MAPPED_BYTES`) are
    // already >=85% full with stale windows from prior districts, allow rotating
    // out idle (`card_window_idle_ms`) VRAM windows even under `ram_tight()` so
    // newly active windows fit in VRAM instead of spilling 2+ GB into 16 GB RAM.
    let vram_windows_bytes =
        WINDOW_CARD_BYTES.load(Ordering::Relaxed) + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    let card_quota_full = {
        let c_most = op2_window_card_most(window_card_most(), crate::port::no_op2());
        let m_most = window_mapped_most();
        (c_most > 0 && WINDOW_CARD_BYTES.load(Ordering::Relaxed) >= c_most / 100 * 85)
            || (m_most > 0 && WINDOW_MAPPED_BYTES.load(Ordering::Relaxed) >= m_most / 100 * 85)
    };
    // Separate VRAM-resident windows (direct card windows / BAR windows) from
    // NON_LOCAL Shared-RAM windows: the RAM window budget only governs
    // Shared-RAM windows, while VRAM windows stay resident until local VRAM
    // crosses the texture admission line and are then evicted incrementally so
    // there are zero burst-eviction frame spikes.
    let vram_critical = vmem.is_some_and(|[v_budget, v_used, ..]| {
        let base = crate::residency::vram_policy().texture_room_percent;
        let line = if ram_tight() {
            if vram_windows_warm() { MAX_WINDOW_VRAM_PERCENT } else { base.saturating_sub(5) }
        } else {
            base
        }
        .min(96);
        v_budget > 0 && u128::from(v_used) * 100 >= u128::from(v_budget) * u128::from(line)
    });
    let keep_card_windows = ram_tight() && !card_over && !card_quota_full && !vram_critical;
    let vram_emergency = vram_critical
        || vmem.is_some_and(|[v_budget, v_used, ..]| {
            let line = (crate::residency::vram_policy().texture_keep_percent + 4).min(96);
            v_budget > 0 && u128::from(v_used) * 100 >= u128::from(v_budget) * u128::from(line)
        });
    let vram_idle_ms = if vram_critical {
        if ram_tight() { 5_000 } else { 2_000 }
    } else if vram_emergency && !ram_tight() {
        5_000
    } else if card_quota_full {
        card_window_idle_ms().min(20_000)
    } else {
        card_window_idle_ms()
    };
    let max_vram_evict: usize = if vram_critical { 128 } else { 64 };
    let shared_pct: u64 = vmem
        .filter(|&[_, _, s_budget, _]| s_budget > 0)
        .map_or(0, |[_, _, s_budget, s_used]| {
            ((u128::from(s_used) * 100) / u128::from(s_budget)) as u64
        });
    let max_inplace_evict: usize = if critical || shared_pct >= 60 { 96 } else { max_vram_evict };
    if tight || vram_emergency || card_quota_full || vram_windows_bytes >= (1024 << 20) {
        crate::descriptor::host::request_ephemeral_views_drain_throttled(if vram_critical { 3_000 } else { 6_000 });
    }
    if tight || vram_emergency || card_quota_full {
        crate::descriptor::host::request_list_views_drain_throttled(if vram_critical { 4_000 } else { 8_000 });
    }
    let mut to_unpin: std::collections::HashSet<usize, std::hash::BuildHasherDefault<crate::host::AddressHash>> =
        Default::default();
    let mut hot_inplace_spans: Vec<(u64, u64)> = Vec::new();
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let mut eligible_shared: Vec<(u64, (u64, u64), usize, u64)> = Vec::new();
        let mut eligible_vram: Vec<(u64, (u64, u64))> = Vec::new();
        let mut eligible_rebar: Vec<(u64, (u64, u64))> = Vec::new();
        let mut eligible_inplace: Vec<(u64, (u64, u64))> = Vec::new();
        let mut gone_keys: Vec<(u64, u64)> = Vec::new();
        let mut unmapped_checks = 0usize;
        let pool4_pressure = vram_critical || card_over || crate::rebar_arena::pool4_is_pressured();
        let rebar_idle_ms = vram_idle_ms.max(60_000);
        let inplace_idle_ms = if critical || shared_pct >= 64 {
            8_000
        } else if shared_pct >= 58 {
            15_000
        } else {
            45_000
        };
        let inplace_pressure = critical || shared_pct >= 60;
        for (&key, s) in map.iter() {
            if s.demote_to_port1.load(Ordering::Acquire) {
                // Dynamically CPU-hot Pool-4 `LOOSE` window promoted back to Port 1:
                // retire from `LOOSE` immediately so the next draw opens it in place.
                gone_keys.push(key);
                continue;
            }
            if s.place.is_some()
                && s.start >= (1u64 << 32)
                && s.start < (0x9u64 << 32)
                && !crate::host::long_ago(s.used.load(Ordering::Relaxed), 5_000, 150)
            {
                hot_inplace_spans.push((s.start, s.len));
            }
            if Arc::strong_count(s) != 1 {
                continue;
            }
            let used = s.used.load(Ordering::Relaxed);
            let rebar_slice = s.rebar_slice.is_some();
            let vram_only = s.card_direct() || s.mapped;
            let in_place = s.place.is_some();
            // `RebarSlabPool` slices share a 256 MiB whole-slab `ID3D12Resource`,
            // so `references(&s.buffer)` is >= 2 across live slices. Never churn live
            // Pool-4 slices while VRAM is healthy: only retire slices whose backing
            // title span was unmapped/uncommitted, or drip-evict long-idle (>= 60s)
            // slices under genuine VRAM / Pool-4 pressure.
            if rebar_slice {
                let (lo, hi) = asked_span(
                    s.start,
                    s.len,
                    s.asked[0].load(Ordering::Relaxed),
                    s.asked[1].load(Ordering::Relaxed),
                );
                let dead = span_covered_by_unmapped(lo, hi, &merged_unmapped)
                    || (crate::host::long_ago(used, vram_idle_ms, IDLE_FRAMES)
                        && unmapped_checks < 256
                        && {
                            unmapped_checks += 1;
                            loose_asked_uncommitted(s)
                        });
                if dead {
                    gone_keys.push(key);
                } else if pool4_pressure && crate::host::long_ago(used, rebar_idle_ms, IDLE_FRAMES) {
                    eligible_rebar.push((used, key));
                }
                continue;
            }
            let refs = crate::host::references(&s.buffer);
            if refs != 1 {
                if refs > 1 && to_unpin.len() < 128 && (unmapped_checks < 256 || !merged_unmapped.is_empty()) {
                    let idle_here = if vram_only {
                        crate::host::long_ago(used, vram_idle_ms, IDLE_FRAMES)
                    } else if in_place {
                        crate::host::long_ago(used, inplace_idle_ms, IDLE_FRAMES)
                    } else {
                        crate::host::long_ago(used, idle_ms.max(8_000), IDLE_FRAMES)
                    };
                    // Only unpin `LOOSE` windows whose actually asked span was
                    // unmapped/remapped so live bindless buffers are never nulled out.
                    if idle_here || (in_place && !merged_unmapped.is_empty()) {
                        let (lo, hi) = asked_span(
                            s.start,
                            s.len,
                            s.asked[0].load(Ordering::Relaxed),
                            s.asked[1].load(Ordering::Relaxed),
                        );
                        let dead = (in_place
                            && (span_covered_by_unmapped(lo, hi, &merged_unmapped)
                                || (inplace_pressure && span_overlaps_unmapped(lo, hi, &merged_unmapped))))
                            || (idle_here
                                && (span_covered_by_unmapped(lo, hi, &merged_unmapped)
                                    || (unmapped_checks < 256 && {
                                        unmapped_checks += 1;
                                        loose_asked_uncommitted(s)
                                    })));
                        if dead {
                            use windows::core::Interface;
                            to_unpin.insert(s.buffer.as_raw() as usize);
                        }
                    }
                }
                continue;
            }
            if vram_only {
                let is_idle = crate::host::long_ago(used, vram_idle_ms, IDLE_FRAMES);
                if is_idle {
                    if !keep_card_windows {
                        eligible_vram.push((used, key));
                    } else {
                        let (lo, hi) = asked_span(
                            s.start,
                            s.len,
                            s.asked[0].load(Ordering::Relaxed),
                            s.asked[1].load(Ordering::Relaxed),
                        );
                        let dead = span_covered_by_unmapped(lo, hi, &merged_unmapped)
                            || (unmapped_checks < 256 && {
                                unmapped_checks += 1;
                                loose_asked_uncommitted(s)
                            });
                        if dead {
                            eligible_vram.push((used, key));
                        }
                    }
                }
            } else if in_place {
                let unmapped_now = !merged_unmapped.is_empty() && {
                    let (lo, hi) = asked_span(
                        s.start,
                        s.len,
                        s.asked[0].load(Ordering::Relaxed),
                        s.asked[1].load(Ordering::Relaxed),
                    );
                    span_covered_by_unmapped(lo, hi, &merged_unmapped)
                        || (inplace_pressure && span_overlaps_unmapped(lo, hi, &merged_unmapped))
                };
                if unmapped_now {
                    // Immediately evict unmapped in-place shadows (0 idle wait).
                    gone_keys.push(key);
                } else if crate::host::long_ago(used, inplace_idle_ms, IDLE_FRAMES)
                    || (s.start >= (1u64 << 32)
                        && s.start < (0x9u64 << 32)
                        && s.pending_count.load(Ordering::Acquire) == 0
                        && crate::host::long_ago(used, 15_000, IDLE_FRAMES)
                        && !crate::port::is_op2_hot_span(s.start, s.len))
                {
                    eligible_inplace.push((used, key));
                }
            } else if crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                eligible_shared.push((used, key, Arc::as_ptr(s) as usize, s.len));
            }
        }
        if !eligible_rebar.is_empty() {
            // Smooth drip eviction (`<= 8` per sweep) prevents ReBAR re-copy spikes.
            const MAX_REBAR_EVICT: usize = 8;
            eligible_rebar.sort_unstable_by_key(|&(used, _)| used);
            for (_, key) in eligible_rebar.into_iter().take(MAX_REBAR_EVICT) {
                gone_keys.push(key);
            }
        }
        if !eligible_vram.is_empty() {
            eligible_vram.sort_unstable_by_key(|&(used, _)| used);
            for (_, key) in eligible_vram.into_iter().take(max_vram_evict) {
                gone_keys.push(key);
            }
        }
        if !eligible_inplace.is_empty() {
            eligible_inplace.sort_unstable_by_key(|&(used, _)| used);
            for (_, key) in eligible_inplace.into_iter().take(max_inplace_evict) {
                gone_keys.push(key);
            }
        }
        eligible_shared.sort_unstable_by_key(|&(used, _, _, _)| used);
        let victims = if keep == u64::MAX {
            (0..eligible_shared.len()).collect()
        } else {
            let entries: Vec<(u64, u64, usize)> = eligible_shared
                .iter()
                .map(|&(used, _, id, len)| (used, len, id))
                .collect();
            window_victims(&entries, keep)
        };
        for i in victims {
            gone_keys.push(eligible_shared[i].1);
        }
        if !gone_keys.is_empty() {
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        }
        gone_keys.into_iter().filter_map(|k| map.remove(&k)).collect()
    };
    for (start, len) in hot_inplace_spans {
        crate::port::touch_op2_hot_span(start, len);
    }
    if !to_unpin.is_empty() {
        let unpinned = crate::descriptor::unpin_host_resources(&to_unpin);
        if unpinned > 0 {
            crate::resource::UNPINNED_SLOTS.fetch_add(unpinned as u64, Ordering::Relaxed);
            crate::host::trail(|| {
                format!("sweep: unpinned {unpinned} idle shadow window descriptor slots from HostHeap::kept")
            });
        }
    }
    static LAST_HELD_ROUND_MS: AtomicU64 = AtomicU64::new(0);
    let now_round_ms = crate::host::now_ms();
    let prev_round_ms = LAST_HELD_ROUND_MS.load(Ordering::Relaxed);
    let need_round = !gone.is_empty() || tight || vram_emergency || card_quota_full;
    if need_round
        && now_round_ms.saturating_sub(prev_round_ms) >= 2_000
        && LAST_HELD_ROUND_MS
            .compare_exchange(prev_round_ms, now_round_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        // Unconditionally flush per-worker `HELD.loose_cells` strong `Arc`s on
        // timer/pressure even when `gone.is_empty()` so circular pinning cannot deadlock eviction.
        HELD_ROUND.fetch_add(1, Ordering::Release);
    }
    if !gone.is_empty() {
        for shadow in &gone {
            shadow.mark_removed();
        }
        BUFFERS_REMOVED.fetch_add(1, Ordering::SeqCst);
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
    crate::port::trim_slabs();
    crate::rebar_arena::log_pool4_summary_if_due();
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Byte bias of `self.start` inside `self.buffer` (`place.bias` for in-place
    /// heaps or `rebar_slice.offset` for `RebarSlabPool` slices).
    #[inline]
    fn buffer_bias(&self) -> u64 {
        if let Some(place) = &self.place {
            place.1
        } else if let Some(slice) = &self.rebar_slice {
            slice.offset
        } else {
            0
        }
    }

    /// The host GPU address of byte 0 of `self.buffer` (before `place.bias` /
    /// `rebar_slice.offset`), matching `Shadow::offset()` and D3D12 `FirstElement` origins.
    #[inline]
    pub(crate) fn buffer_gpu(&self) -> u64 {
        self.gpu - self.buffer_bias()
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether the memory behind the copy is write-watched, by the kernel
    /// or the guards, as of its last refresh (not before the first).
    pub(crate) fn watched_known(&self) -> bool {
        matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
    }

    /// Like [`Shadow::watched_known`], but when `watched == 0` (unknown, e.g.
    /// Frame-1 before the first refresh) probes the first and last 64 KiB page
    /// of `[address, address + len)` (clamped to the copy) via `watch::writes`
    /// so write-combined `CardCpu::LazyCpu` buffers do not fall back to
    /// `Step::GpuWrite` and materialize hundreds of MiB of `LazyPieces`.
    pub(crate) fn probe_watched(&self, address: usize, len: usize) -> bool {
        match self.watched.load(Ordering::Relaxed) {
            1 | GUARDED => return true,
            NOT_WATCHED => return false,
            _ => {}
        }
        if self.in_place() || self.len == 0 {
            return false;
        }
        let (from, to) = self.inside(address, len);
        let (lo, hi) = if from < to {
            (self.start as usize + from, self.start as usize + to)
        } else {
            (self.start as usize, (self.start + self.len) as usize)
        };
        if lo >= hi {
            return false;
        }
        if crate::watch::writes(lo, lo.saturating_add(1), true).is_none() {
            if crate::texture::committed(lo as *const u8, 1) {
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
            return false;
        }
        let last = hi - 1;
        let check_last = last / PAGE != lo / PAGE;
        if check_last && crate::watch::writes(last, last.saturating_add(1), true).is_none() {
            if crate::texture::committed(last as *const u8, 1) {
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
            return false;
        }
        let guarded = crate::watch::guarded(lo, lo.saturating_add(1))
            || (check_last && crate::watch::guarded(last, last.saturating_add(1)))
            || self.watched.load(Ordering::Relaxed) == GUARDED;
        self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
        true
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`) or
    /// directly backed by a `GPU_UPLOAD` ReBAR region (`VICTORY_REBAR_SLOT2=1`).
    #[inline]
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some() || self.rebar_direct
    }

    /// Whether this shadow's `data_ptr()` points into CPU write-combined
    /// `D3D12_HEAP_TYPE_GPU_UPLOAD` ReBAR VRAM (`RebarSlabPool` slice, Slot-2
    /// direct ReBAR region, or legacy BAR-mapped window).
    /// CPU reads from WC BAR run at `5.6 MB/s` scalar (`24.6 MB/s` AVX2) and
    /// MUST never execute on hot landing/snapshot/compare paths.
    #[inline]
    pub(crate) fn is_rebar_wc(&self) -> bool {
        self.rebar_slice.is_some() || self.rebar_direct || self.mapped
    }

    #[inline]
    pub(crate) fn is_rebar_direct(&self) -> bool {
        self.rebar_direct
    }

    #[inline]
    pub(crate) fn is_rebar_slice(&self) -> bool {
        self.rebar_slice.is_some()
    }

    #[inline]
    pub(crate) fn is_mapped_bar(&self) -> bool {
        self.mapped
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.buffer_bias()
    }

    /// Zero-copy direct ReBAR shadow wrapping a whole-heap `GPU_UPLOAD` region
    /// (`VICTORY_REBAR_SLOT2=1`): zero `LIVE` count, zero `copied` arrays, zero
    /// `watch.rs` or `land.rs` involvement.
    fn rebar_direct_new(buffer: ID3D12Resource, cpu_base: u64, gpu_base: u64, size: u64) -> Shadow {
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            desc: Default::default(),
            buffer,
            data: std::sync::atomic::AtomicPtr::new(cpu_base as *mut u8),
            gpu: gpu_base,
            start: cpu_base,
            len: size,
            copied: Box::default(),
            copied_block_min: Box::default(),
            copied_write: Mutex::default(),
            ranged: Mutex::new([(0, 0, 0); 8]),
            ranged_seq: AtomicU64::new(0),
            ranged_slots: std::array::from_fn(|_| {
                (
                    std::sync::atomic::AtomicUsize::new(0),
                    std::sync::atomic::AtomicUsize::new(0),
                    AtomicU64::new(0),
                )
            }),
            watched: AtomicU8::new(NOT_WATCHED),
            pending: Mutex::default(),
            pending_count: std::sync::atomic::AtomicUsize::new(0),
            card_owned: Mutex::default(),
            card_owned_any: std::sync::atomic::AtomicBool::new(false),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            gpu_written_pages: Box::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            mapped: false,
            place: None,
            self_weak: std::sync::OnceLock::new(),
            removed: std::sync::atomic::AtomicBool::new(false),
            clamped_to_hole: std::sync::atomic::AtomicBool::new(false),
            direct_refresh_moment: AtomicU64::new(0),
            direct_refresh_frames: std::sync::atomic::AtomicU32::new(0),
            demote_to_port1: std::sync::atomic::AtomicBool::new(false),
            rebar_direct: true,
            rebar_slice: None,
        }
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias, placed.view_owner));
        shadow
    }

    #[cfg(test)]
    pub(crate) fn placed_for_test(placed: crate::inplace::Placed, start: u64, len: u64) -> Shadow {
        Self::placed(placed, start, len, false)
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if self.in_place() {
            if self.rebar_direct {
                crate::rebar_arena::sfence();
            }
            list.keep_in_place(self);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    #[inline]
    fn desc(&self) -> (u64, bool) {
        *self.desc.get_or_init(|| {
            // SAFETY: a live buffer.
            let d = unsafe { self.buffer.GetDesc() };
            (
                d.Width,
                d.Flags.0
                    & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0
                    != 0,
            )
        })
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        self.desc().0
    }

    /// Whether the host buffer was created with `ALLOW_UNORDERED_ACCESS`.
    #[inline]
    pub(crate) fn uav_capable(&self) -> bool {
        self.desc().1
    }

    #[inline]
    fn data_ptr(&self) -> *mut u8 {
        self.data.load(Ordering::Acquire)
    }

    #[inline]
    fn has_card_baseline(&self) -> bool {
        self.card.as_ref().is_some_and(|card| match &card.cpu {
            CardCpu::Gpu(_) => !self.data_ptr().is_null(),
            CardCpu::LazyCpu(_) => true,
            CardCpu::Direct => false,
        })
    }

    /// Returns a pointer to the CPU baseline for piece `piece` (covering copy
    /// offsets `[p_lo, p_hi)`), materializing ONLY that 64 KiB piece for
    /// [`CardCpu::LazyCpu`].
    #[inline]
    fn card_piece_baseline_ptr(&self, piece: usize, p_lo: usize, p_hi: usize) -> *mut u8 {
        let Some(card) = &self.card else {
            return std::ptr::null_mut();
        };
        match &card.cpu {
            CardCpu::Gpu(_) => {
                let p = self.data_ptr();
                if p.is_null() {
                    std::ptr::null_mut()
                } else {
                    // SAFETY: `p_lo <= self.len`, inside the mapped staging buffer.
                    unsafe { p.add(p_lo) }
                }
            }
            CardCpu::LazyCpu(lp) => lp.ensure_piece_ptr(piece, p_lo, p_hi, self.start as usize),
            CardCpu::Direct => std::ptr::null_mut(),
        }
    }

    /// If `self` is a `BUFFERS` entry (not a `LOOSE` window) with no duplicate-start
    /// sibling, returns `(self.start, safe_end, b_changed)` where `[self.start, safe_end)`
    /// has no nested/overlapping `BUFFERS` entry while `buffers_changed() == b_changed`.
    pub(crate) fn buffer_safe_span(&self) -> Option<(u64, u64, u64)> {
        if self.window {
            return None;
        }
        let map = buffers_read();
        let b_changed = BUFFERS_CHANGED.load(Ordering::Acquire);
        let entry_end = self.start.checked_add(self.len)?;
        let mut at_start = map.range((self.start, 0)..=(self.start, usize::MAX));
        let (_, first) = at_start.next()?;
        if at_start.next().is_some() {
            return None;
        }
        if first.end != entry_end
            || first
                .shadow
                .as_ref()
                .is_none_or(|s| !std::ptr::eq(Arc::as_ptr(s), self))
        {
            return None;
        }
        let next_start = map
            .range((std::ops::Bound::Excluded((self.start, usize::MAX)), std::ops::Bound::Unbounded))
            .next()
            .map_or(u64::MAX, |(&(s, _), _)| s);
        let safe_end = entry_end.min(next_start);
        (safe_end > self.start).then_some((self.start, safe_end, b_changed))
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            desc: Default::default(),
            buffer,
            data: std::sync::atomic::AtomicPtr::new(data),
            gpu,
            start,
            len,
            copied: (0..pages as usize)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            copied_block_min: (0..(pages as usize).div_ceil(crate::watch::COPIED_BLOCK_PAGES))
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            copied_write: Mutex::default(),
            ranged: Mutex::new([(0, 0, 0); 8]),
            ranged_seq: AtomicU64::new(0),
            ranged_slots: std::array::from_fn(|_| {
                (
                    std::sync::atomic::AtomicUsize::new(0),
                    std::sync::atomic::AtomicUsize::new(0),
                    AtomicU64::new(0),
                )
            }),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            pending_count: std::sync::atomic::AtomicUsize::new(0),
            card_owned: Mutex::default(),
            card_owned_any: std::sync::atomic::AtomicBool::new(false),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            gpu_written_pages: (0..(pages as usize).div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            mapped: false,
            place: None,
            self_weak: std::sync::OnceLock::new(),
            removed: std::sync::atomic::AtomicBool::new(false),
            clamped_to_hole: std::sync::atomic::AtomicBool::new(false),
            direct_refresh_moment: AtomicU64::new(0),
            direct_refresh_frames: std::sync::atomic::AtomicU32::new(0),
            demote_to_port1: std::sync::atomic::AtomicBool::new(false),
            rebar_direct: false,
            rebar_slice: None,
        }
    }

    #[inline]
    pub(crate) fn is_removed(&self) -> bool {
        self.removed.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_removed(&self) {
        self.removed.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn touch(&self) {
        self.used.store(crate::host::moment(), Ordering::Relaxed);
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    /// Marks all 64 KiB pages overlapping `[address, address + len)` as having
    /// been declared GPU-written by a shader.
    #[inline]
    pub(crate) fn mark_gpu_written_range(&self, address: u64, len: u64) {
        if len == 0 || self.gpu_written_pages.is_empty() {
            return;
        }
        let (from, to) = self.inside(address as usize, len as usize);
        if from >= to {
            return;
        }
        let first = from / PAGE;
        let last = (to - 1) / PAGE;
        for p in first..=last {
            if let Some(slot) = self.gpu_written_pages.get(p >> 6) {
                let bit = 1u64 << (p & 63);
                if slot.load(Ordering::Relaxed) & bit == 0 {
                    slot.fetch_or(bit, Ordering::Release);
                }
            }
        }
    }

    /// Whether any 64 KiB page overlapping `[address, address + len)` has ever
    /// been declared GPU-written by a shader.
    #[inline]
    pub(crate) fn is_gpu_written_in(&self, address: u64, len: u64) -> bool {
        if len == 0 || self.gpu_written_pages.is_empty() {
            return false;
        }
        let (from, to) = self.inside(address as usize, len as usize);
        if from >= to {
            return false;
        }
        let first = from / PAGE;
        let last = (to - 1) / PAGE;
        for p in first..=last {
            if let Some(slot) = self.gpu_written_pages.get(p >> 6)
                && (slot.load(Ordering::Acquire) & (1u64 << (p & 63))) != 0
            {
                return true;
            }
        }
        false
    }

    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.in_place() {
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        self.mark_gpu_written_range(address, len);
        if self.rebar_slice.is_some() {
            // Op-2 (`GPU_ARENA`-only) ReBAR slices MUST NEVER enter CPU WC-BAR
            // snapshot / copy-back (`5.6 MB/s`). Mark the cell GPU-written so any
            // future recreation stays off `RebarSlabPool` (goes to `CardCpu::Direct`
            // with GPU-side compare + `READBACK` staging), and mark range card-owned.
            note_rebar_gpu_written(self.start, self.len);
            crate::rebar_arena::note_cpu_read_guard_hit();
            self.card_owns(address as usize, len as usize);
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        self.writing_with_wc_no_back(address, len, crate::wc::no_back());
    }

    fn writing_with_wc_no_back(&self, address: usize, len: usize, wc_no_back: bool) {
        if self.in_place() || len == 0 {
            return;
        }
        if self.rebar_slice.is_some() {
            note_rebar_gpu_written(self.start, self.len);
            crate::rebar_arena::note_cpu_read_guard_hit();
            self.mark_gpu_written_range(address as u64, len as u64);
            self.card_owns(address, len);
            return;
        }
        // Defense-in-depth against Frame-1 `watched == 0` races: if this is a
        // carded or BAR-mapped copy and WC no-back is active, probe `watched`
        // before declaring a GPU write or materializing `LazyPieces` on qualifying WC memory.
        if wc_no_back && (self.card.is_some() || self.mapped) && self.probe_watched(address, len) {
            if crate::wc::no_back() {
                crate::wc::split_for_back(
                    address,
                    len,
                    true,
                    true,
                    |wc_at, wc_len| self.card_owns(wc_at, wc_len),
                    |back_at, back_len| self.writing_inner(back_at, back_len),
                );
                return;
            }
            #[cfg(test)]
            if crate::wc::is_pure_wc_gpu_rw(address, len)
                && (len >= (64 << 10)
                    || crate::wc::segment(address) == crate::wc::Segment::GpuTransientPool)
            {
                self.card_owns(address, len);
                return;
            }
        }
        self.writing_inner(address, len);
    }

    fn writing_inner(&self, address: usize, len: usize) {
        if self.in_place() {
            return;
        }
        if self.rebar_slice.is_some() {
            note_rebar_gpu_written(self.start, self.len);
            crate::rebar_arena::note_cpu_read_guard_hit();
            self.mark_gpu_written_range(address as u64, len as u64);
            self.card_owns(address, len);
            return;
        }
        self.mark_gpu_written_range(address as u64, len as u64);
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no full-buffer snapshot. What shaders wrote is
        // found on the card (`Host::card_before` reads the declared ranges from
        // the lists). For `CardCpu::LazyCpu`, seed only the 64 KiB pieces
        // overlapping this declared range from title memory before shaders run.
        if let Some(card) = &self.card {
            pending.push(range);
            self.pending_count.store(pending.len(), Ordering::Release);
            drop(pending);
            if let CardCpu::LazyCpu(lp) = &card.cpu {
                let (from, to) = self.inside(address, len);
                lp.ensure_range(self, from, to);
            }
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let parts = snapshot_parts(self.inside(address, len), &pending, |(a, e)| self.inside(a, e - a));
        pending.push(range);
        self.pending_count.store(pending.len(), Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        let wc_mapped = self.mapped;
        if wc_mapped {
            crate::rebar_arena::note_cpu_read_guard_hit();
        }
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            let data = self.data_ptr();
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        if wc_mapped {
                            crate::rebar_arena::read_wc_nt(snapshot.as_mut_ptr().add(lo), data.add(lo), hi - lo);
                        } else {
                            std::ptr::copy_nonoverlapping(data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                        }
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        let data_ptr = self.data_ptr();
        if wide_back() && !wc_mapped {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (data_ptr as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    if wc_mapped {
                        crate::rebar_arena::read_wc_nt(snapshot.as_mut_ptr().add(from), data_ptr.add(from), to - from);
                    } else {
                        copy_wide(data_ptr.add(from), snapshot.as_mut_ptr().add(from), to - from);
                    }
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.in_place() || self.rebar_slice.is_some() {
            if self.rebar_slice.is_some() {
                crate::rebar_arena::note_cpu_read_guard_hit();
            }
            return 0;
        }
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
        if from >= to {
            return 0;
        }
        // `find_all` already proved no pieces differ: skip the snapshot lock
        // and title-memory reads. Many declared ranges are clean each frame.
        if matches!(found.as_ref(), Some(f) if f.is_empty()) {
            return 0;
        }
        let data = self.data_ptr();
        let wc_mapped = self.mapped;
        if wc_mapped {
            crate::rebar_arena::note_cpu_read_guard_hit();
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let start = self.start as usize;
        if let Some(before) = &*snapshot {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs, mut wc_stage) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let res = if wc_mapped {
                    wc_stage.resize(n, 0);
                    // SAFETY: inside the WC mapping; staged via `vmovntdqa` (`454 MB/s`).
                    unsafe {
                        crate::rebar_arena::read_wc_nt(wc_stage.as_mut_ptr(), data.add(at), n);
                    }
                    let res = back_piece(&mut wc_stage[..n], old, &mut title, &mut mask, &mut runs, read);
                    if res.is_some() {
                        // Write merged bytes back to WC BAR and flush WC buffers.
                        // SAFETY: inside the WC mapping.
                        unsafe {
                            std::ptr::copy_nonoverlapping(wc_stage.as_ptr(), data.add(at), n);
                        }
                        crate::rebar_arena::sfence();
                    }
                    res
                } else {
                    // SAFETY: inside the mapping; only the submitting thread
                    // writes it.
                    let host = unsafe { std::slice::from_raw_parts_mut(data.add(at), n) };
                    back_piece(host, old, &mut title, &mut mask, &mut runs, read)
                };
                let Some((first, n)) = res else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.in_place() || self.rebar_slice.is_some() || self.card.is_some() || n == 0 || at + n > self.len as usize {
            if self.rebar_slice.is_some() {
                crate::rebar_arena::note_cpu_read_guard_hit();
            }
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            if self.mapped {
                crate::rebar_arena::note_cpu_read_guard_hit();
                crate::rebar_arena::read_wc_nt(now.as_mut_ptr(), self.data_ptr().add(at), n);
            } else {
                std::ptr::copy_nonoverlapping(self.data_ptr().add(at), now.as_mut_ptr(), n);
            }
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        if self.in_place() || self.rebar_slice.is_some() {
            if self.rebar_slice.is_some() {
                crate::rebar_arena::note_cpu_read_guard_hit();
            }
            return Vec::new();
        }
        let wc_mapped = self.mapped;
        let (start, data) = (self.start as usize, self.data_ptr() as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut wc_stage = if wc_mapped { vec![0u8; PIECE] } else { Vec::new() };
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                let differs = if wc_mapped {
                    // SAFETY: inside the WC mapping; staged via `vmovntdqa` (`454 MB/s`).
                    unsafe {
                        crate::rebar_arena::read_wc_nt(wc_stage.as_mut_ptr(), (data + at) as *const u8, n);
                    }
                    &wc_stage[..n] != &before[at - from..at - from + n]
                } else {
                    // SAFETY: inside the mapping, which nothing writes while a
                    // submission's results are compared.
                    let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                    host != &before[at - from..at - from + n]
                };
                if differs {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.in_place() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.pending_count.store(pending.len(), Ordering::Release);
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.pending_count.load(Ordering::Acquire) != 0
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        if self.pending_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        if self.in_place() || self.rebar_slice.is_some() {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &self.copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        if self.in_place() || self.rebar_slice.is_some() {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        UNDER_NS[9].fetch_add(1, Ordering::Relaxed);
        for (a, e) in busy {
            let t = std::time::Instant::now();
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let t = under_ns(0, t);
            let stale: Vec<usize> = stale_pages_in(base, &self.copied, a, e, &written);
            UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
            let t = under_ns(1, t);
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let held_ptrs: Vec<usize> = if self.card.is_some() {
                if !self.has_card_baseline() {
                    note_stale(3);
                    return true;
                }
                let mut ptrs = Vec::with_capacity(stale.len());
                for i in 0..stale.len() {
                    let (lo, hi) = page_of(i);
                    if lo < hi {
                        let at = lo - start;
                        let piece = self.pieces(at, hi - start).start;
                        let (p_lo, p_hi) = self.piece(piece);
                        let base = self.card_piece_baseline_ptr(piece, p_lo, p_hi);
                        if base.is_null() {
                            note_stale(3);
                            return true;
                        }
                        // SAFETY: `[at, hi - start)` lies within piece `[p_lo, p_hi)`.
                        ptrs.push(unsafe { base.add(at - p_lo) } as usize);
                    } else {
                        ptrs.push(0);
                    }
                }
                ptrs
            } else {
                let Some(snap_ptr) = before.as_mut().map(Vec::as_mut_ptr) else {
                    note_stale(3);
                    return true;
                };
                (0..stale.len())
                    .map(|i| {
                        let (lo, hi) = page_of(i);
                        if lo < hi {
                            // SAFETY: `lo - start < self.len`, inside snapshot allocation.
                            unsafe { snap_ptr.add(lo - start) as usize }
                        } else {
                            0
                        }
                    })
                    .collect()
            };
            let t = under_ns(2, t);
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: `held_ptrs[i]` points to the reference slice for `[lo, hi)`,
                    // inside a declared range; the locks held above keep out concurrent
                    // writers, and no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held_ptrs[i] as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            let t = under_ns(3, t);
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            // The runs of all the pages, noted at once (`card.dirty` is
            // sorted and joined when it is taken).
            let mut changed: Vec<(usize, usize)> = Vec::new();
            let (mut runs_in, mut bytes_in) = (0u64, 0u64);
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                runs_in += runs.len() as u64;
                bytes_in += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                if self.card.is_some() {
                    changed.extend(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            MERGED[1].fetch_add(runs_in, Ordering::Relaxed);
            MERGED[2].fetch_add(bytes_in, Ordering::Relaxed);
            self.card_changed_runs(changed.into_iter());
            drop(before);
            drop(merging);
            {
                let _guard = self.copied_write.lock().unwrap_or_else(|e| e.into_inner());
                let mut dirty_blocks = Vec::new();
                for page in taken {
                    let idx = page - base;
                    if let Some(at) = self.copied.get(idx) {
                        at.store(now, Ordering::Release);
                        let b = idx / crate::watch::COPIED_BLOCK_PAGES;
                        if dirty_blocks.last().copied() != Some(b) {
                            dirty_blocks.push(b);
                        }
                    }
                }
                self.refresh_copied_block_mins(dirty_blocks);
            }
            under_ns(4, t);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference slice at `held_at`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// `held_at` points to `n` valid bytes for `[lo, lo + n)`, and nothing else
    /// writes these bytes during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held_at: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            let t = std::time::Instant::now();
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            let t = under_ns(5, t);
            let _compared = Compared(t);
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held_at, n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                // Compared and put in, in one pass ([`under_fused`]), where
                // the most copies of their own the page can have are left
                // to take: they are taken first, and what is not used is
                // given back. (Whole words at word offsets of the copy: a
                // copy of its own is a run of more than 256 bytes.)
                let most = (n / 260 + 1) as i64;
                let fused = crate::host::words_under()
                    && under_fused()
                    && !crate::host::upcheck::on()
                    && at.is_multiple_of(4)
                    && lo.is_multiple_of(4)
                    && n.is_multiple_of(4)
                    && {
                        if left.fetch_sub(most, Ordering::Relaxed) >= most {
                            true
                        } else {
                            left.fetch_add(most, Ordering::Relaxed);
                            false
                        }
                    };
                let runs = if fused {
                    word_runs_put(lo, title, held)
                } else if crate::host::words_under() {
                    word_runs(lo, title, held)
                } else {
                    changed_runs(title, held)
                };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if fused {
                    debug_assert!(copies <= most);
                    left.fetch_add(most - copies, Ordering::Relaxed);
                    return Ok(Some(runs));
                }
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                if !fused {
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            let data = self.data_ptr();
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            if !runs.is_empty() && self.is_rebar_wc() {
                crate::rebar_arena::sfence();
            }
            Ok(Some(runs))
        })
    }

    /// Shaders write `[address, address + len)` and it is not copied back
    /// (`VICTORY_WC_NO_BACK`, [`crate::wc::skip_back`]): the copy holds the
    /// newest bytes there from now on (see [`Shadow::update`]).
    pub(crate) fn card_owns(&self, address: usize, len: usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return;
        }
        self.card_owned.lock().unwrap_or_else(|e| e.into_inner()).add(from, to);
        self.card_owned_any.store(true, Ordering::Release);
        crate::census::note(from, to);
        // Title memory there holds older bytes than the card: a refresh of a
        // part the CPU wrote sends up only the dwords it changed, not the
        // part whole over what shaders wrote beside them ([`send_changed`]:
        // the CPU's side holds what title memory held, as nothing comes back).
        if self.card.is_some() {
            if crate::wc::keep_stores() {
                self.keep_stores();
            }
        } else {
            crate::wc::uncarded((to - from) as u64);
        }
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let _census = crate::census::tag();
        // In place or direct ReBAR: the card reads title memory itself.
        if self.in_place() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let watched = self.watched.load(Ordering::Relaxed);
        let mut busy: Vec<(usize, usize)> = if self.pending_count.load(Ordering::Acquire) == 0 {
            Vec::new()
        } else {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for &(a, e) in pending.iter() {
                if a < to && e > from {
                    if a <= from && e >= to && matches!(watched, 1 | GUARDED) {
                        // Entire range is covered by pending shader writes: 0 bytes to copy.
                        return 0;
                    }
                    out.push((a, e));
                }
            }
            out
        };
        // Ranges the card keeps (`VICTORY_WC_NO_BACK`): left out where the
        // write watch cannot say which pages the CPU wrote, so a whole copy
        // would put the title's old bytes over what shaders wrote.
        if !matches!(watched, 1 | GUARDED) {
            let owned = self.card_owned.lock().unwrap_or_else(|e| e.into_inner());
            if !owned.is_empty() {
                let before = busy.len();
                busy.extend(owned.overlapping(from, to));
                let left: usize = busy[before..].iter().map(|&(a, e)| e.min(to) - a.max(from)).sum();
                if left != 0 {
                    crate::wc::unwatched(left as u64);
                }
            }
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        self.nothing_new_impl(None, address, len)
    }

    /// Batched variant of [`Shadow::nothing_new`] using a caller-held
    /// [`crate::watch::NothingNewGuard`] to avoid per-span `JOURNAL.read()` lock bouncing.
    #[inline]
    pub(crate) fn nothing_new_with(
        &self,
        guard: &crate::watch::NothingNewGuard,
        address: usize,
        len: usize,
    ) -> bool {
        self.nothing_new_impl(Some(guard), address, len)
    }

    #[inline]
    fn gap_nothing_new(
        &self,
        guard: Option<&crate::watch::NothingNewGuard>,
        from: usize,
        to: usize,
        start: usize,
        watched: u8,
    ) -> bool {
        let ranged = self.ranged(from, to);
        match guard {
            Some(g) => crate::watch::nothing_new_with(
                g,
                from,
                to,
                start / PAGE,
                &self.copied,
                &self.copied_block_min,
                ranged,
                watched == GUARDED,
            ),
            None => crate::watch::nothing_new(
                from,
                to,
                start / PAGE,
                &self.copied,
                &self.copied_block_min,
                ranged,
                watched == GUARDED,
            ),
        }
    }

    #[inline]
    fn nothing_new_impl(
        &self,
        guard: Option<&crate::watch::NothingNewGuard>,
        address: usize,
        len: usize,
    ) -> bool {
        if self.in_place() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        let watched = self.watched.load(Ordering::Relaxed);
        if !matches!(watched, 1 | GUARDED) {
            return false;
        }
        // Around ranges shaders are writing the refresh skips pending spans
        // and updates only uncovered gaps: fast-skip when pending covers all
        // of `[from, to)` or every uncovered gap is already clean.
        if self.pending_count.load(Ordering::Acquire) != 0 {
            let mut busy: Vec<(usize, usize)> = {
                let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                let mut out = Vec::new();
                for &(a, e) in pending.iter() {
                    if a < to && e > from {
                        if a <= from && e >= to {
                            return true;
                        }
                        out.push((a, e));
                    }
                }
                out
            };
            if !busy.is_empty() {
                busy.sort_unstable();
                let mut at = from;
                for (a, e) in busy {
                    if a > at && !self.gap_nothing_new(guard, at, a, start, watched) {
                        return false;
                    }
                    at = at.max(e);
                    if at >= to {
                        break;
                    }
                }
                if at < to && !self.gap_nothing_new(guard, at, to, start, watched) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from) as u64);
                }
                return true;
            }
        }
        let same = self.gap_nothing_new(guard, from, to, start, watched);
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// Recomputes `copied_block_min[block]` from `self.copied` under `self.copied_write`.
    fn refresh_copied_block_min_block(&self, b: usize) {
        let p0 = b * crate::watch::COPIED_BLOCK_PAGES;
        let Some(slice) = self.copied.get(p0..) else {
            return;
        };
        let end = slice.len().min(crate::watch::COPIED_BLOCK_PAGES);
        let mut min_v = u64::MAX;
        for at in &slice[..end] {
            let v = at.load(Ordering::Relaxed);
            if v == 0 {
                min_v = 0;
                break;
            }
            min_v = min_v.min(v);
        }
        if min_v == u64::MAX {
            min_v = 0;
        }
        if let Some(slot) = self.copied_block_min.get(b) {
            slot.store(min_v, Ordering::Release);
        }
    }

    fn refresh_copied_block_mins(&self, mut blocks: Vec<usize>) {
        if blocks.is_empty() {
            return;
        }
        if blocks.len() > 1 {
            blocks.sort_unstable();
            blocks.dedup();
        }
        for b in blocks {
            self.refresh_copied_block_min_block(b);
        }
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). Lock-free seqlock read so concurrent
    /// `nothing_new` calls never contend on a mutex or dirty a shared cache
    /// line.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        loop {
            let s0 = self.ranged_seq.load(Ordering::Acquire);
            if s0 == 0 {
                return 0;
            }
            if s0 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let mut best = 0u64;
            for slot in &self.ranged_slots {
                let a = slot.0.load(Ordering::Relaxed);
                let b = slot.1.load(Ordering::Relaxed);
                let now = slot.2.load(Ordering::Relaxed);
                if a <= from && to <= b && now > best {
                    best = now;
                }
            }
            std::sync::atomic::fence(Ordering::Acquire);
            if self.ranged_seq.load(Ordering::Relaxed) == s0 {
                return best;
            }
        }
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        let prev_watched = self.watched.load(Ordering::Relaxed);
        if prev_watched != NOT_WATCHED {
            if let Some((now, written)) = crate::watch::writes(from, to, true) {
                // (A range whose blocks rest after a write has no guard now.)
                let guarded = crate::watch::guarded(from, to) || prev_watched == GUARDED;
                let next_watched = if guarded { GUARDED } else { 1 };
                if prev_watched != next_watched {
                    self.watched.store(next_watched, Ordering::Relaxed);
                }
                let copied = self.copy_stale(from, to, now, &written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let data = self.data_ptr();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1"))
            || data.is_null()
            || self.is_rebar_wc()
        {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        if from >= to {
            return 0;
        }
        let base = self.start as usize / PAGE;
        let first_page = from / PAGE;
        let last = (to - 1) / PAGE;
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() { self.ranged(from, to) } else { 0 };
        // Lock-free zero-byte fast-skip before taking `copied_write` or `ranged`:
        // `self.copied` is monotonically non-decreasing, so if every page in
        // `[from, to)` was already copied at or after its latest write, 0 bytes
        // would be copied.
        if ranged != 0 {
            if written.is_empty()
                || written
                    .iter()
                    .filter(|&&(p, _)| p >= first_page && p <= last)
                    .all(|&(p, w)| w <= self.copied[p - base].load(Ordering::Acquire).max(ranged))
            {
                return 0;
            }
        } else {
            let mut any_stale = false;
            let mut writes = written.iter().peekable();
            for page in first_page..=last {
                let write = match writes.peek() {
                    Some(&&(p, w)) if p == page => {
                        writes.next();
                        w
                    }
                    _ => 0,
                };
                let taken = self.copied[page - base].load(Ordering::Acquire);
                if taken == 0 || write > taken {
                    any_stale = true;
                    break;
                }
            }
            if !any_stale {
                return 0;
            }
        }
        let _guard = self.copied_write.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
        // Pages taken before and written since: in the order of their runs.
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        // Whole pages to publish in `self.copied` AFTER `self.take_all(runs)`
        // finishes so lock-free `nothing_new` never observes `now` before the
        // bytes are copied.
        let mut publish_pages: Vec<usize> = Vec::new();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        for page in first_page..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let prev = self.copied[page - base].load(Ordering::Relaxed);
            let taken = prev.max(ranged);
            if taken == 0 || write > taken {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    publish_pages.push(page - base);
                }
                // Cut where pages taken before meet pages never taken.
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        if runs.is_empty() {
            return 0;
        }
        let runs = by_parts(runs, &again_at, &crate::watch::parts_written(&again_at));
        let bytes = if runs.is_empty() { 0 } else { self.take_all(runs) };
        let mut dirty_blocks = Vec::new();
        for idx in publish_pages {
            self.copied[idx].store(now, Ordering::Release);
            let b = idx / crate::watch::COPIED_BLOCK_PAGES;
            if dirty_blocks.last().copied() != Some(b) {
                dirty_blocks.push(b);
            }
        }
        self.refresh_copied_block_mins(dirty_blocks);
        if crate::watch::light() {
            // All of the range is in the copy as of this asking: keep 7 most
            // recent ranges in [0..=6] and the longest overall in [7].
            let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            ranged.copy_within(0..7, 1);
            ranged[0] = (from, to, now);
            let update_longest = to - from >= ranged[7].1 - ranged[7].0;
            if update_longest {
                ranged[7] = (from, to, now);
            }
            let seq = self.ranged_seq.load(Ordering::Relaxed);
            self.ranged_seq.store(seq + 1, Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Release);
            for (slot, &(s_from, s_to, s_at)) in self.ranged_slots[..7].iter().zip(&ranged[..7]) {
                slot.0.store(s_from, Ordering::Relaxed);
                slot.1.store(s_to, Ordering::Relaxed);
                slot.2.store(s_at, Ordering::Relaxed);
            }
            if update_longest {
                self.ranged_slots[7].0.store(from, Ordering::Relaxed);
                self.ranged_slots[7].1.store(to, Ordering::Relaxed);
                self.ranged_slots[7].2.store(now, Ordering::Relaxed);
            }
            self.ranged_seq.store(seq + 2, Ordering::Release);
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 256 << 10;
        const PART: usize = 64 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                let data = self.data_ptr();
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(data.add(at - start), next - at) };
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_changed(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let data = self.data_ptr();
        let Some(card) = self.card.as_ref().filter(|_| !data.is_null() && (self.changes_only.load(Ordering::Relaxed) || send_changed())) else {
            if known && self.card.is_some() && !data.is_null() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let start = self.start as usize;
        let mut batched_card_runs: Vec<(usize, usize)> = Vec::new();
        let mut stats_total = 0u64;
        let mut stats_same = 0u64;
        let mut stats_changed = 0u64;
        let mut stats_runs = 0u64;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(data.add(at - start), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                stats_total += n as u64;
                if whole {
                    held.copy_from_slice(title);
                    self.changed(at - start, at - start + n);
                    batched_card_runs.push((at - start, at - start + n));
                    stats_changed += n as u64;
                    stats_runs += 1;
                } else {
                    // Single fused AVX2 compare-and-copy pass (falls back to
                    // `dword_runs` + copy for unaligned slices); unchanged
                    // pages allocate nothing and skip `changed` + `card.dirty`.
                    let runs = word_runs_put(at, title, held);
                    if runs.is_empty() {
                        stats_same += n as u64;
                    } else {
                        for &(a, len) in &runs {
                            self.changed(at - start + a, at - start + a + len);
                            batched_card_runs.push((at - start + a, at - start + a + len));
                            stats_changed += len as u64;
                        }
                        stats_runs += runs.len() as u64;
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                at += n;
            }
        });
        if !batched_card_runs.is_empty() {
            self.card_changed_runs(batched_card_runs.into_iter());
        }
        SEND[0].fetch_add(stats_total, Ordering::Relaxed);
        if stats_same > 0 {
            SEND[1].fetch_add(stats_same, Ordering::Relaxed);
        }
        if stats_changed > 0 {
            SEND[2].fetch_add(stats_changed, Ordering::Relaxed);
        }
        if stats_runs > 0 {
            SEND[3].fetch_add(stats_runs, Ordering::Relaxed);
        }
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let _census = crate::census::tag();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        if self.card_direct() {
            // Direct VRAM window or sparse `LazyCpu`: keep any already-materialized
            // 64 KiB baseline pieces synced with CPU writes (skipping permanently
            // `card_owned` WC ranges so we never double-copy unused baseline bytes);
            // `send::take` reads dirty ranges safely from title memory via `copy_mapped`.
            if let Some(Card { cpu: CardCpu::LazyCpu(lp), .. }) = &self.card
                && !lp.is_empty()
            {
                if self.card_owned_any.load(Ordering::Acquire) {
                    let owned = self.card_owned.lock().unwrap_or_else(|e| e.into_inner());
                    let mut cursor = from;
                    for (oa, oe) in owned.overlapping(from, to) {
                        let gap_end = oa.min(to);
                        if cursor < gap_end {
                            lp.update_existing_from_title(self, cursor - start, gap_end - start);
                        }
                        cursor = cursor.max(oe);
                        if cursor >= to {
                            break;
                        }
                    }
                    if cursor < to {
                        lp.update_existing_from_title(self, cursor - start, to - start);
                    }
                } else {
                    lp.update_existing_from_title(self, from - start, to - start);
                }
            }
            if self.window
                && self.start >= (1u64 << 32)
                && self.start < (0x9u64 << 32)
                && crate::port::no_op2()
            {
                try_promote_op2_direct(
                    &self.direct_refresh_moment,
                    &self.direct_refresh_frames,
                    &self.demote_to_port1,
                    crate::host::moment(),
                    || crate::port::note_op2_hot(self.start, self.len),
                );
            }
            self.card_changed(from - start, to - start);
            return to - from;
        }
        let data = self.data_ptr();
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { data.add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
            if self.rebar_slice.is_some() || self.mapped {
                crate::rebar_arena::sfence();
            }
            if self.rebar_slice.is_some()
                && self.window
                && self.start >= (1u64 << 32)
                && self.start < (0x9u64 << 32)
                && crate::port::no_op2()
            {
                try_promote_op2_direct(
                    &self.direct_refresh_moment,
                    &self.direct_refresh_frames,
                    &self.demote_to_port1,
                    crate::host::moment(),
                    || crate::port::note_op2_hot(self.start, self.len),
                );
            }
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Whether this shadow may back a direct raw-twin CBV under `smode`
    /// (`VICTORY_PORT_CBV_SHADOW`: 1 = carded or BAR-mapped, 2 = any
    /// non-GPU-written shadow).
    #[inline]
    pub(crate) fn cbv_shadow_ok(&self, smode: u8, address: u64, size: u64) -> bool {
        if !(self.carded() || self.mapped || self.rebar_slice.is_some()) {
            return false;
        }
        match smode {
            1 => true,
            2 => !self.is_gpu_written_in(address, size),
            _ => false,
        }
    }

    /// Whether shaders store in it by address what is not declared
    /// ([`Shadow::keep_stores`]).
    pub(crate) fn stores_kept(&self) -> bool {
        self.changes_only.load(Ordering::Relaxed)
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let most = runs.size_hint().0;
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.reserve(most);
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // Under `card.dirty` lock (same lock `card_dirty` takes before clearing
        // `touched`): enqueue into `DIRTY_CARDED` exactly once on false -> true.
        let enroll = !card.touched.swap(true, Ordering::AcqRel);
        drop(dirty);
        if enroll && let Some(weak) = self.self_weak.get() {
            DIRTY_CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(weak.clone());
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.in_place() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if let Some(card) = &self.card {
            let data = self.data_ptr();
            if !data.is_null() {
                // SAFETY: inside the mapping of the CPU's side, in a range no
                // refresh writes; the lock keeps the landing out.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.add(from), bytes.len()) };
            } else if let CardCpu::LazyCpu(lp) = &card.cpu {
                lp.update_existing_from_slice(self, from, bytes);
            }
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Whether this card copy uses zero-staging direct VRAM mode (no CPU-side
    /// duplicate buffer; `send::take` reads title memory safely via `copy_mapped`).
    pub(crate) fn card_direct(&self) -> bool {
        self.card.is_some() && self.data_ptr().is_null()
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data_ptr()
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        let data = self.data_ptr();
        if data.is_null() {
            let mut out = vec![0u8; to - at];
            crate::host::copy_mapped(out.as_mut_ptr(), (self.start as usize + at) as *const u8, to - at, false);
            return out;
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory, or `&self.buffer`
    /// when `VICTORY_SEND_OWN` uses host-heap/direct backing), the card side's
    /// bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let staging = match &card.cpu {
            CardCpu::Gpu(res) => res,
            CardCpu::LazyCpu(_) | CardCpu::Direct => &self.buffer,
        };
        Some((staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if !self.has_card_baseline() || gpu.is_empty() || at + gpu.len() > self.len as usize {
            return 0;
        }
        let mut total_written = 0;
        for piece in self.pieces(at, at + gpu.len()) {
            let (p_lo, p_hi) = self.piece(piece);
            let (sub_lo, sub_hi) = (at.max(p_lo), (at + gpu.len()).min(p_hi));
            if sub_lo >= sub_hi {
                continue;
            }
            let base = self.card_piece_baseline_ptr(piece, p_lo, p_hi);
            if base.is_null() {
                continue;
            }
            let sub_gpu = &gpu[sub_lo - at..sub_hi - at];
            // SAFETY: inside the piece baseline (checked above); only the
            // submitting thread writes it.
            let old = unsafe { std::slice::from_raw_parts_mut(base.add(sub_lo - p_lo), sub_hi - sub_lo) };
            let Some(first) = first_difference(sub_gpu, old) else {
                continue;
            };
            let last = last_difference(sub_gpu, old).unwrap_or(first);
            let (at_sub, n) = (sub_lo + first, last + 1 - first);
            let (gpu_s, old) = (&sub_gpu[first..=last], &mut old[first..=last]);
            title.clear();
            title.resize(n, 0);
            let mut written = 0;
            let mapped = crate::host::read_into((start + at_sub) as *const u8, title);
            if mapped {
                // The stretch as read: what the card did not change is the
                // title's, and may have been written again since.
                // As in `copy_back`: the card's byte where it is not what it
                // was before the submission, else the title's.
                let mut differs = 0u8;
                let was = title.clone();
                for ((t, g), o) in title.iter_mut().zip(gpu_s).zip(old.iter_mut()) {
                    let wrote = if *g != *o { 0xffu8 } else { 0 };
                    let merged = (*t & !wrote) | (*g & wrote);
                    differs |= merged ^ *t;
                    *t = merged;
                    *o = merged;
                }
                if differs != 0 {
                    written = put_changed(start + at_sub, &was, title);
                }
            } else {
                // Title memory is not mapped there: the copy keeps what the
                // card wrote, as before.
                old.copy_from_slice(gpu_s);
            }
            // The card's side and its "before" take the result (skip re-upload
            // from unmapped title memory when `card_direct()`).
            if mapped || !self.card_direct() {
                self.card_changed(at_sub, at_sub + n);
            }
            total_written += written;
        }
        total_written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if !self.has_card_baseline() || gpu.is_empty() || at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut total_written = 0;
        for piece in self.pieces(at, at + gpu.len()) {
            let (p_lo, p_hi) = self.piece(piece);
            let (sub_lo, sub_hi) = (at.max(p_lo), (at + gpu.len()).min(p_hi));
            if sub_lo >= sub_hi {
                continue;
            }
            let base = self.card_piece_baseline_ptr(piece, p_lo, p_hi);
            if base.is_null() {
                continue;
            }
            let sub_gpu = &gpu[sub_lo - at..sub_hi - at];
            // SAFETY: inside the piece baseline (checked above). The offsets
            // are in a range declared and not done with, which no refresh
            // writes; what does write it (the title's bytes put in under shader
            // writes) holds the lock held here.
            let held = unsafe { std::slice::from_raw_parts_mut(base.add(sub_lo - p_lo), sub_hi - sub_lo) };
            let Some(first) = first_difference(sub_gpu, held) else {
                continue;
            };
            let last = last_difference(sub_gpu, held).unwrap_or(first);
            let (at_sub, n) = (sub_lo + first, last + 1 - first);
            let (gpu_s, held) = (&sub_gpu[first..=last], &mut held[first..=last]);
            let skip: Vec<(usize, usize)> = {
                let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
                let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at_sub + n && b > at_sub).collect();
                sent.near(fetched_after, at_sub, at_sub + n, &mut skip);
                skip
            };
            title.clear();
            title.resize(n, 0);
            let mapped = crate::host::read_into((start + at_sub) as *const u8, title);
            let was = title.clone();
            let mut changed = false;
            for (a, b) in outside(at_sub, at_sub + n, skip) {
                let (a, b) = (a - at_sub, b - at_sub);
                // Title memory that is not mapped: the CPU's side keeps what
                // the card wrote, as before; `title` is scratch then.
                changed |= merge_piece(&gpu_s[a..b], &mut held[a..b], &mut title[a..b]);
            }
            if mapped && changed {
                total_written += put_changed(start + at_sub, &was, title);
            }
        }
        total_written
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                cpu: CardCpu::Gpu(none()),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
                vram_counted: false,
                by_address_vram: false,
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// Test helper: unbacked `Shadow` configured as a `RebarSlabPool` slice,
    /// Slot-2 direct ReBAR region, or legacy BAR-mapped window. Never dropped
    /// (dummy COM handles are forgotten).
    pub(crate) fn unbacked_rebar(start: u64, data: *mut u8, len: u64, mode: u8) -> Arc<Shadow> {
        // SAFETY: dummy interface pointer never invoked; shadow is leaked via `forget`.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = match mode {
            // 0 = Slot-2 direct ReBAR (`rebar_direct = true`)
            0 => Shadow::rebar_direct_new(none(), start, 0x1_0000_0000, len),
            // 1 = Pool-4 Op-2 `RebarSlabPool` slice (`rebar_slice = Some(...)`)
            1 => {
                let mut s = Shadow::new(none(), data, 0x2_0000_0000, start, len);
                s.window = true;
                s.rebar_slice = Some(crate::rebar_arena::RebarSlice {
                    slab_index: 0,
                    offset: 0,
                    size: len,
                    requested_size: len,
                    cpu_ptr: data,
                    gpu_va: 0x2_0000_0000,
                    buffer: none(),
                });
                s
            }
            // 2 = Legacy BAR-mapped window (`mapped = true`)
            _ => {
                let mut s = Shadow::new(none(), data, 0x3_0000_0000, start, len);
                s.window = true;
                s.mapped = true;
                s
            }
        };
        let _ = &mut shadow;
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken (sorted and coalesced across parallel workers).
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        let mut dirty = std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap());
        dirty.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(dirty.len());
        for (from, to) in dirty {
            match merged.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => merged.push((from, to)),
            }
        }
        merged
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        if !self.has_card_baseline() {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            for piece in self.pieces(lo, hi) {
                let (p_lo, p_hi) = self.piece(piece);
                let (sub_lo, sub_hi) = (lo.max(p_lo), hi.min(p_hi));
                if sub_lo >= sub_hi {
                    continue;
                }
                let base = self.card_piece_baseline_ptr(piece, p_lo, p_hi);
                if base.is_null() {
                    continue;
                }
                let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < sub_hi && b > sub_lo).collect();
                let parts: Vec<(usize, usize)> = outside(sub_lo, sub_hi, near).into_iter().map(|(a, b)| (a - sub_lo, b - sub_lo)).collect();
                // SAFETY: inside the piece baseline (checked above), in a range
                // declared and not done with, which no refresh writes; the
                // title's bytes are kept out by the lock; the caller's.
                // Where title memory is not mapped the CPU's side keeps what
                // the card wrote, as before.
                let merged = unsafe {
                    crate::land::piece(
                        self.start as usize + sub_lo,
                        (now + (sub_lo - lo)) as *const u8,
                        base.add(sub_lo - p_lo),
                        &parts,
                        true,
                        notes,
                        self,
                    )
                };
                self.walls_merged(sub_hi - sub_lo, merged as usize);
                if merged > 0 {
                    self.note_landing(sub_lo, sub_hi);
                }
                put += merged;
            }
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.in_place() || self.rebar_slice.is_some() || self.card.is_some() || n == 0 || at + n > self.len as usize {
            if self.rebar_slice.is_some() {
                crate::rebar_arena::note_cpu_read_guard_hit();
            }
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        if self.mapped {
            // Stage WC BAR via `vmovntdqa` (`454 MB/s`) into WB RAM so `land::piece`
            // never issues scalar/AVX2 WC reads on `buffer_mapped`.
            crate::rebar_arena::note_cpu_read_guard_hit();
            thread_local! {
                static WC_LAND_STAGE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            return WC_LAND_STAGE.with_borrow_mut(|stage| {
                stage.resize(n, 0);
                // SAFETY: `at + n <= self.len`, inside WC BAR mapping.
                unsafe {
                    crate::rebar_arena::read_wc_nt(stage.as_mut_ptr(), self.data_ptr().add(at), n);
                    crate::land::piece(self.start as usize + at, stage.as_ptr(), held.add(at), &[(0, n)], false, notes, std::ptr::null())
                }
            });
        }
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.data_ptr().add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let _guard = self.copied_write.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = self.copied.get(page) else {
            return false;
        };
        let cur = at.load(Ordering::Relaxed);
        let held = cur != 0 && cur >= before && crate::watch::block_published(block);
        if held && now > cur {
            at.store(now, Ordering::Release);
            self.refresh_copied_block_min_block(page / crate::watch::COPIED_BLOCK_PAGES);
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, CardCpu, LazyPieces, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            cpu: CardCpu::Gpu(buffer),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size: len as u64,
            vram_counted: false,
            by_address_vram: false,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data_ptr() as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data_ptr() as usize) == bytes(many.data_ptr() as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.pending_count.store(1, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }

    #[test]
    fn lazy_card_cpu_starts_direct_and_materializes_on_gpu_write() {
        assert!(crate::safecopy::on());
        let Some(host) = crate::host::host() else {
            return;
        };
        const LEN: usize = PIECE * 4;
        let title = memory(LEN, false);
        // SAFETY: `LEN` bytes just committed by `memory(LEN, false)`.
        unsafe {
            for i in 0..LEN / 4 {
                ((title + i * 4) as *mut u32).write(0xA500_0000 | i as u32);
            }
        }
        let Some((buffer, _)) = host.shared_buffer(LEN as u64) else {
            return;
        };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), 0, title as u64, LEN as u64);
        shadow.card = Some(Card {
            cpu: CardCpu::LazyCpu(LazyPieces::new()),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size: LEN as u64,
            vram_counted: false,
            by_address_vram: false,
        });
        assert!(shadow.card_direct());
        assert!(shadow.card_data().is_null());

        // `card_make_before` must NOT allocate full-buffer host RAM.
        let _ = shadow.card_make_before(|_| None);
        if let Some(Card { cpu: CardCpu::LazyCpu(lp), .. }) = &shadow.card {
            assert_eq!(lp.allocated_bytes(), 0);
        }

        // Declaring a `<64 KiB` write materializes ONLY that 1 piece (`64 KiB`), not all `4 * 64 KiB`.
        shadow.writing(title, 4096);
        assert!(shadow.card_direct(), "sparse LazyCpu keeps card_direct() true");
        if let Some(Card { cpu: CardCpu::LazyCpu(lp), .. }) = &shadow.card {
            assert_eq!(lp.allocated_bytes(), PIECE as u64);
        }

        let (p_lo, p_hi) = shadow.piece(0);
        let ptr = shadow.card_piece_baseline_ptr(0, p_lo, p_hi);
        assert!(!ptr.is_null());
        // Verify seeded bytes match title memory.
        let seeded0 = unsafe { (ptr as *const u32).read() };
        assert_eq!(seeded0, 0xA500_0000);
        // Idempotent second call returns same pointer.
        assert_eq!(shadow.card_piece_baseline_ptr(0, p_lo, p_hi), ptr);
    }

    #[test]
    fn placed_copy_does_not_materialize_lazy_card_cpu() {
        let Some(host) = crate::host::host() else {
            return;
        };
        const LEN: usize = PIECE;
        let title = memory(LEN, false);
        let Some((buffer, _)) = host.shared_buffer(LEN as u64) else {
            return;
        };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), 0, title as u64, LEN as u64);
        shadow.card = Some(Card {
            cpu: CardCpu::LazyCpu(LazyPieces::new()),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size: LEN as u64,
            vram_counted: false,
            by_address_vram: false,
        });
        assert!(shadow.card_direct());
        let src = [0x42u8; 64];
        shadow.placed_copy(title, &src);
        assert!(shadow.card_direct(), "placed_copy must keep LazyCpu unmaterialized");
        assert!(shadow.data_ptr().is_null());
        if let Some(Card { cpu: CardCpu::LazyCpu(lp), .. }) = &shadow.card {
            assert_eq!(lp.allocated_bytes(), 0);
        }
        // Verify subsequent GPU-write materialization still works.
        unsafe { (title as *mut u32).write(0x1234_5678) };
        let (p_lo, p_hi) = shadow.piece(0);
        let ptr = shadow.card_piece_baseline_ptr(0, p_lo, p_hi);
        assert!(!ptr.is_null());
        assert_eq!(unsafe { (ptr as *const u32).read() }, 0x1234_5678);
        // And `placed_copy` updates an already-materialized piece in place.
        shadow.placed_copy(title, &src);
        assert_eq!(unsafe { (ptr as *const u32).read() }, 0x4242_4242);
    }

    #[test]
    fn frame1_wc_lazy_card_cpu_watched_zero_stays_unmaterialized() {
        use windows_sys::Win32::System::Memory as mem;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let Some(host) = crate::host::host() else {
            return;
        };
        const LEN: usize = PIECE * 4;
        // SAFETY: plain write-watched allocation owned and freed by this test.
        let title = unsafe {
            mem::VirtualAlloc(
                std::ptr::null(),
                LEN,
                mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH,
                mem::PAGE_READWRITE,
            ) as usize
        };
        assert_ne!(title, 0);
        let Some((buffer, _)) = host.shared_buffer(LEN as u64) else {
            unsafe { mem::VirtualFree(title as *mut _, 0, mem::MEM_RELEASE) };
            return;
        };
        // Register `[title, title + LEN)` as Xbox `0x2404` GPU write-combined memory.
        crate::wc::title_memory_protection_tagged(title, LEN, 0x2404, 0x283);

        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), 0, title as u64, LEN as u64);
        shadow.card = Some(Card {
            cpu: CardCpu::LazyCpu(LazyPieces::new()),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size: LEN as u64,
            vram_counted: false,
            by_address_vram: false,
        });
        // Starts with `watched == 0` (Frame-1 before first `Shadow::update`).
        assert!(!shadow.watched_known());
        assert!(shadow.probe_watched(title, LEN));
        assert!(shadow.watched_known());

        // Reset to `watched == 0` and exercise the full Frame-1 WC GPU-write path:
        // `probe_watched` must resolve `watched`, route to `card_owns`, leave
        // `pending` empty, and materialize 0 bytes in `LazyPieces`.
        shadow.watched.store(0, Ordering::Relaxed);
        shadow.writing_with_wc_no_back(title, LEN, true);
        assert!(shadow.watched_known(), "probe_watched must resolve Frame-1 watched==0");
        assert!(!shadow.writes_pending(), "WC write must not enqueue pending copy-back");
        assert!(
            shadow.card_owned.lock().unwrap_or_else(|e| e.into_inner()).covers(title, title + LEN),
            "WC write must be recorded in card_owned"
        );
        if let Some(Card { cpu: CardCpu::LazyCpu(lp), .. }) = &shadow.card {
            assert_eq!(lp.allocated_bytes(), 0, "Frame-1 WC write must not materialize LazyPieces");
        }

        // Also verify committed unwatched memory probes `false` and latches `NOT_WATCHED`.
        let unwatched_mem = memory(PIECE, false);
        let Some((buf2, _)) = host.shared_buffer(PIECE as u64) else {
            crate::wc::forget(title, LEN);
            unsafe {
                mem::VirtualFree(unwatched_mem as *mut _, 0, mem::MEM_RELEASE);
                mem::VirtualFree(title as *mut _, 0, mem::MEM_RELEASE);
            }
            return;
        };
        let shadow2 = Shadow::new(buf2, std::ptr::null_mut(), 0, unwatched_mem as u64, PIECE as u64);
        assert!(!shadow2.probe_watched(unwatched_mem, PIECE));
        assert!(shadow2.unwatched());

        crate::wc::forget(title, LEN);
        unsafe {
            mem::VirtualFree(unwatched_mem as *mut _, 0, mem::MEM_RELEASE);
            mem::VirtualFree(title as *mut _, 0, mem::MEM_RELEASE);
        }
    }

    #[test]
    fn lazy_pieces_idle_eviction_and_card_owned_copy_skip() {
        let Some(host) = crate::host::host() else {
            return;
        };
        const LEN: usize = PIECE * 2;
        let title = memory(LEN, false);
        // SAFETY: `LEN` bytes just committed by `memory(LEN, false)`.
        unsafe {
            (title as *mut u32).write(0x1111_2222);
            ((title + PIECE) as *mut u32).write(0x3333_4444);
        }
        let Some((buffer, _)) = host.shared_buffer(LEN as u64) else {
            return;
        };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), 0, title as u64, LEN as u64);
        shadow.card = Some(Card {
            cpu: CardCpu::LazyCpu(LazyPieces::new()),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size: LEN as u64,
            vram_counted: false,
            by_address_vram: false,
        });
        // Materialize both pieces via non-WC write.
        shadow.writing_inner(title, LEN);
        if let Some(Card { cpu: CardCpu::LazyCpu(lp), .. }) = &shadow.card {
            assert_eq!(lp.allocated_bytes(), LEN as u64);
        }
        // Mark piece 0 as `card_owned`, mutate title memory in both pieces, and run `Shadow::copy`.
        // Piece 0 (`card_owned`) must be skipped (no double-copy); piece 1 must update.
        shadow.card_owns(title, PIECE);
        unsafe {
            (title as *mut u32).write(0xAAAA_BBBB);
            ((title + PIECE) as *mut u32).write(0xCCCC_DDDD);
        }
        shadow.copy(title, title + LEN);
        let (p0_lo, p0_hi) = shadow.piece(0);
        let (p1_lo, p1_hi) = shadow.piece(1);
        let ptr0 = shadow.card_piece_baseline_ptr(0, p0_lo, p0_hi);
        let ptr1 = shadow.card_piece_baseline_ptr(1, p1_lo, p1_hi);
        assert_eq!(unsafe { (ptr0 as *const u32).read() }, 0x1111_2222, "card_owned piece skipped in Shadow::copy");
        assert_eq!(unsafe { (ptr1 as *const u32).read() }, 0xCCCC_DDDD, "non-card_owned piece synced in Shadow::copy");

        // Complete pending writes and verify idle eviction frees all LazyPieces bytes back to 0.
        shadow.copy_back_done(&[(title, title + LEN)]);
        assert!(!shadow.writes_pending());
        if let Some(Card { cpu: CardCpu::LazyCpu(lp), .. }) = &shadow.card {
            let freed = lp.clear();
            assert_eq!(freed, LEN as u64);
            assert_eq!(lp.allocated_bytes(), 0);
            assert!(lp.is_empty());
        }
    }

    #[test]
    fn bar_budget_and_window_vram_percent_caps() {
        const MIB: u64 = 1 << 20;
        // `VICTORY_WINDOWS_BAR_MB` strictly clamped <= 1024 MiB (960 MiB when send BAR is on).
        assert_eq!(super::clamp_window_bar_bytes(1024, false), 1024 * MIB);
        assert_eq!(super::clamp_window_bar_bytes(2048, false), super::MAX_BAR_BYTES);
        assert_eq!(super::clamp_window_bar_bytes(1024, true), 960 * MIB);
        assert_eq!(super::clamp_window_bar_bytes(512, true), 512 * MIB);

        // `window_room_for` VRAM line strictly <= 86% (never 89% or 93%, respects pool.rs 88/92).
        assert_eq!(super::window_card_line_for(80, false, true, 92), 80);
        assert_eq!(super::window_card_line_for(93, false, true, 92), 86);
        assert_eq!(super::window_card_line_for(80, true, true, 92), 86);
        assert_eq!(super::window_card_line_for(80, true, false, 92), 80);
        assert_eq!(super::window_card_line_for(75, true, false, 78), 75);

        // `send::Memory` BAR reserve strictly enforces <= 64 MiB and combined <= 1024 MiB.
        assert!(super::try_reserve_send_bar(16 * MIB));
        assert!(!super::try_reserve_send_bar(64 * MIB));
        super::release_send_bar(16 * MIB);
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers_write() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_BUFFERS_W, &BUFFERS)
}

#[inline]
fn bump_buffers_changed() {
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    BUFFERS_CHANGED_PROBE.fetch_add(1, Ordering::Relaxed);
}

/// How often [`BUFFERS`] actually mutated since startup.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);
static BUFFERS_CHANGED_PROBE: AtomicU64 = AtomicU64::new(0);
static BUFFERS_REMOVED: AtomicU64 = AtomicU64::new(1);

const BUF_CELL_BUCKETS: usize = 4096;
/// Lock-free per-4-MiB-cell refcount of registered `BUFFERS` spanning each cell.
/// Mutated exclusively under `BUFFERS.write()`: incremented BEFORE `bump_buffers_changed()`
/// in `register()` and decremented AFTER `bump_buffers_changed()` in `unregister()`.
static BUF_CELL_REFS: [std::sync::atomic::AtomicU16; BUF_CELL_BUCKETS] =
    [const { std::sync::atomic::AtomicU16::new(0) }; BUF_CELL_BUCKETS];
/// Fallback count for buffers spanning >= `BUF_CELL_BUCKETS` cells (>= 16 GiB) or saturating a bucket.
static BUF_CELL_OVERFLOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[inline]
fn buf_cell_bucket(cell_idx: u64) -> usize {
    (cell_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize & (BUF_CELL_BUCKETS - 1)
}

#[inline]
fn buf_cell_refs_add(start: u64, end: u64) {
    if end <= start {
        return;
    }
    let c0 = start >> 22;
    let c1 = (end - 1) >> 22;
    if c1 - c0 >= BUF_CELL_BUCKETS as u64 {
        BUF_CELL_OVERFLOW.fetch_add(1, Ordering::Release);
        return;
    }
    for c in c0..=c1 {
        let slot = &BUF_CELL_REFS[buf_cell_bucket(c)];
        let prev = slot.load(Ordering::Relaxed);
        if prev < u16::MAX {
            slot.store(prev + 1, Ordering::Release);
        } else {
            BUF_CELL_OVERFLOW.fetch_add(1, Ordering::Release);
        }
    }
}

#[inline]
fn buf_cell_refs_sub(start: u64, end: u64) {
    if end <= start {
        return;
    }
    let c0 = start >> 22;
    let c1 = (end - 1) >> 22;
    if c1 - c0 >= BUF_CELL_BUCKETS as u64 {
        BUF_CELL_OVERFLOW.fetch_sub(1, Ordering::Release);
        return;
    }
    for c in c0..=c1 {
        let slot = &BUF_CELL_REFS[buf_cell_bucket(c)];
        let prev = slot.load(Ordering::Relaxed);
        if prev > 0 && prev < u16::MAX {
            slot.store(prev - 1, Ordering::Release);
        } else if prev == u16::MAX {
            BUF_CELL_OVERFLOW.fetch_sub(1, Ordering::Release);
        }
    }
}

#[inline]
fn buf_cell_empty(cell_addr: u64) -> bool {
    BUF_CELL_OVERFLOW.load(Ordering::Acquire) == 0
        && BUF_CELL_REFS[buf_cell_bucket(cell_addr >> 22)].load(Ordering::Acquire) == 0
}

pub(crate) fn take_buffers_changed_delta() -> u64 {
    BUFFERS_CHANGED_PROBE.swap(0, Ordering::Relaxed)
}

/// Monotonic generation bumped only when a shadow buffer/window is removed or evicted.
#[inline]
pub(crate) fn buffers_removed() -> u64 {
    BUFFERS_REMOVED.load(Ordering::Acquire)
}

/// Monotonic generation bumped on every `BUFFERS` insert or removal.
#[inline]
pub(crate) fn buffers_changed() -> u64 {
    BUFFERS_CHANGED.load(Ordering::Acquire)
}

/// Answers a thread remembers.
const FOUND_MOST: usize = 4096;
const FOUND_SPANS: usize = 32;

const SPAN_SIZED: u8 = 1;
const SPAN_UNSIZED: u8 = 2;
const SPAN_BOTH: u8 = SPAN_SIZED | SPAN_UNSIZED;

/// An ask (address, bytes), the `(BUFFERS_CHANGED, LOOSE_CHANGED)` epoch it
/// was answered at, span eligibility flags (`SPAN_SIZED | SPAN_UNSIZED`), and the answer.
type Found = (u64, u64, u64, u64, u8, std::sync::Weak<Shadow>);

struct FoundCache {
    /// Non-overlapping safe sub-spans `(start, safe_end, b_chg, l_chg, flags, shadow)`
    /// proven to have no inner registered buffer in `[start, safe_end)`.
    /// Eliminates BTreeMap walks for tens of thousands of per-frame CBVs
    /// at distinct offsets inside the same large graphics heaps.
    spans: [Found; FOUND_SPANS],
    last_span: std::cell::Cell<usize>,
    span_next: usize,
    loose_cells: Vec<Found>,
    exact: Vec<Found>,
}

impl FoundCache {
    const fn new() -> Self {
        Self {
            spans: [const { (0, 0, 0, 0, 0, std::sync::Weak::new()) }; FOUND_SPANS],
            last_span: std::cell::Cell::new(0),
            span_next: 0,
            loose_cells: Vec::new(),
            exact: Vec::new(),
        }
    }
}

/// Monotonic round bumped whenever buffers/windows are removed so translating
/// threads' strong TLS [`HELD`] caches drop stale references promptly.
static HELD_ROUND: AtomicU64 = AtomicU64::new(1);

/// Strong-`Arc` TLS cache entry for translating threads (`VICTORY_FOUND_HELD`,
/// on by default): avoids `Weak::upgrade()` CAS loops and `fence(SeqCst)` on
/// the 100k+ `shadow::lookup` hits per frame.
type HeldEntry = (u64, u64, u64, u64, u8, Option<Arc<Shadow>>);

const LOOSE_CELLS: usize = 512;

#[inline]
fn loose_cell_slot(address: u64) -> usize {
    ((address >> 19).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize & (LOOSE_CELLS - 1)
}

struct HeldCache {
    frame: std::cell::Cell<u64>,
    round: u64,
    checks: std::cell::Cell<u32>,
    kept: bool,
    spans: [HeldEntry; FOUND_SPANS],
    last_span: std::cell::Cell<usize>,
    span_next: usize,
    loose_cells: Vec<HeldEntry>,
    exact: Vec<HeldEntry>,
}

impl HeldCache {
    const fn new() -> Self {
        Self {
            frame: std::cell::Cell::new(0),
            round: 0,
            checks: std::cell::Cell::new(0),
            kept: false,
            spans: [const { (0, 0, 0, 0, 0, None) }; FOUND_SPANS],
            last_span: std::cell::Cell::new(0),
            span_next: 0,
            loose_cells: Vec::new(),
            exact: Vec::new(),
        }
    }

    #[inline]
    fn fresh(&mut self) {
        let frame = crate::frame::current();
        let round = HELD_ROUND.load(Ordering::Acquire);
        if self.kept && (round != self.round || frame.saturating_sub(self.frame.get()) >= 8) {
            self.clear();
        }
        self.frame.set(frame);
        self.round = round;
    }

    #[cold]
    #[inline(never)]
    fn clear(&mut self) {
        if !std::mem::take(&mut self.kept) {
            return;
        }
        self.checks.set(0);
        self.last_span.set(0);
        for slot in &mut self.spans {
            *slot = (0, 0, 0, 0, 0, None);
        }
        for slot in &mut self.loose_cells {
            *slot = (0, 0, 0, 0, 0, None);
        }
        for slot in &mut self.exact {
            slot.5 = None;
            slot.2 = 0;
        }
    }
}

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`] and [`LOOSE`], by safe
    /// span and by exact ask: the same buffers and windows are asked about draw
    /// after draw, from six threads, each time through the maps' locks and nodes.
    static FOUND: std::cell::RefCell<FoundCache> = const { std::cell::RefCell::new(FoundCache::new()) };
    /// Strong-`Arc` mirror of [`FOUND`] used exclusively by `victory-list-*`
    /// translation threads (and flushed whenever they park via [`let_go_held`]).
    static HELD: std::cell::RefCell<HeldCache> = const { std::cell::RefCell::new(HeldCache::new()) };
}

/// Drops any strong `Arc<Shadow>` entries cached on the current thread so
/// idle windows can be evicted while the thread is parked.
pub(crate) fn let_go_held() {
    let _ = HELD.try_with(|h| h.borrow_mut().clear());
}

#[inline]
fn held_here() -> bool {
    crate::list::thin::translating() && crate::toggled!("VICTORY_FOUND_HELD")
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

#[inline]
fn exact_key_len(len: u64, any: bool) -> u64 {
    (len & ((1u64 << 63) - 1)) | (u64::from(any) << 63)
}

#[inline]
fn found_at(address: u64, key_len: u64) -> usize {
    let h = (address ^ key_len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 52) as usize & (FOUND_MOST - 1)
}

#[inline]
fn touch_window(shadow: &Shadow, address: u64, end: u64, len: u64) {
    let now = crate::host::moment();
    if shadow.used.load(Ordering::Relaxed) != now {
        shadow.used.store(now, Ordering::Relaxed);
    }
    if shadow.asked[0].load(Ordering::Relaxed) > address {
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
    }
    if shadow.asked[1].load(Ordering::Relaxed) < end {
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    }
    if len <= 1 && shadow.unsized_asks.load(Ordering::Relaxed) == 0 {
        shadow.unsized_asks.store(1, Ordering::Relaxed);
    }
}

/// What this thread remembers of an ask, if nothing changed since.
fn found_map<R>(address: u64, len: u64, any: bool, f: impl FnOnce(&Arc<Shadow>) -> R) -> Option<R> {
    let end = address.checked_add(len.max(1))?;
    let b_changed = BUFFERS_CHANGED.load(Ordering::Acquire);
    let l_changed = LOOSE_CHANGED.load(Ordering::Acquire);
    let need_flag = if len <= 1 { SPAN_UNSIZED } else { SPAN_SIZED };
    let key_len = exact_key_len(len, any);
    if held_here() {
        let round = HELD_ROUND.load(Ordering::Acquire);
        let (out, move_idx, restamp_cell) = HELD.with(|h| {
            let h_ref = h.borrow();
            let c = h_ref.checks.get().wrapping_add(1);
            h_ref.checks.set(c);
            let now_frame = if c & 63 == 0 { Some(crate::frame::current()) } else { None };
            let expired = round != h_ref.round
                || now_frame.is_some_and(|f_now| f_now.saturating_sub(h_ref.frame.get()) >= 8);
            if h_ref.kept && expired {
                drop(h_ref);
                h.borrow_mut().fresh();
                return (None, None, None);
            }
            fn entry_shadow(
                &(start, safe_end, b_at, l_at, flags, ref shadow): &HeldEntry,
                address: u64,
                end: u64,
                b_changed: u64,
                l_changed: u64,
                need_flag: u8,
            ) -> Option<&Arc<Shadow>> {
                (b_at == b_changed
                    && (l_at == 0 || (l_at == l_changed && (flags & need_flag) != 0))
                    && address >= start
                    && end <= safe_end)
                    .then_some(shadow.as_ref())
                    .flatten()
            }
            let mut move_idx = None;
            let mut restamp_cell = None;
            let last = h_ref.last_span.get();
            let mut hit = entry_shadow(&h_ref.spans[last], address, end, b_changed, l_changed, need_flag);
            if hit.is_none() && !h_ref.loose_cells.is_empty() {
                let ci = loose_cell_slot(address);
                let e = &h_ref.loose_cells[ci];
                hit = entry_shadow(e, address, end, b_changed, l_changed, need_flag);
                if hit.is_none()
                    && e.3 != 0
                    && e.3 == l_changed
                    && e.2 != b_changed
                    && (e.4 & need_flag) != 0
                    && address >= e.0
                    && end <= e.1
                    && buf_cell_empty(e.0)
                    && let Some(s) = e.5.as_ref()
                {
                    hit = Some(s);
                    restamp_cell = Some(ci);
                }
            }
            if hit.is_none() {
                for i in 0..h_ref.spans.len() {
                    if i != last
                        && let Some(s) = entry_shadow(&h_ref.spans[i], address, end, b_changed, l_changed, need_flag)
                    {
                        h_ref.last_span.set(i);
                        if i >= 4 {
                            move_idx = Some(i);
                        }
                        hit = Some(s);
                        break;
                    }
                }
            }
            if hit.is_none() {
                hit = h_ref.exact.get(found_at(address, key_len)).and_then(|(a, n, b_at, l_at, _, shadow)| {
                    ((*a, *n, *b_at) == (address, key_len, b_changed) && (*l_at == 0 || *l_at == l_changed))
                        .then_some(shadow.as_ref())
                        .flatten()
                });
            }
            let out = hit.map(|shadow| {
                if let Some(f_now) = now_frame {
                    h_ref.frame.set(f_now);
                }
                if shadow.window {
                    touch_window(shadow, address, end, len);
                }
                f(shadow)
            });
            (out, move_idx, restamp_cell)
        });
        if move_idx.is_some() || restamp_cell.is_some() {
            HELD.with(|h| {
                let mut h = h.borrow_mut();
                if let Some(i) = move_idx {
                    h.spans.swap(0, i);
                    h.last_span.set(0);
                }
                if let Some(ci) = restamp_cell
                    && let Some(slot) = h.loose_cells.get_mut(ci)
                    && slot.3 == l_changed
                {
                    slot.2 = b_changed;
                }
            });
        }
        return out;
    }
    let (shadow, restamp_found_cell) = FOUND.with(|found| {
        let found = found.borrow();
        let last = found.last_span.get();
        let check = |(start, safe_end, b_at, l_at, flags, shadow): &Found| -> Option<Arc<Shadow>> {
            (*b_at == b_changed
                && (*l_at == 0 || (*l_at == l_changed && (*flags & need_flag) != 0))
                && address >= *start
                && end <= *safe_end)
                .then(|| shadow.upgrade())
                .flatten()
        };
        if let Some(s) = check(&found.spans[last]) {
            return (Some(s), None);
        }
        if !found.loose_cells.is_empty() {
            let ci = loose_cell_slot(address);
            let e = &found.loose_cells[ci];
            if let Some(s) = check(e) {
                return (Some(s), None);
            }
            if e.3 != 0
                && e.3 == l_changed
                && e.2 != b_changed
                && (e.4 & need_flag) != 0
                && address >= e.0
                && end <= e.1
                && buf_cell_empty(e.0)
                && let Some(s) = e.5.upgrade()
            {
                return (Some(s), Some(ci));
            }
        }
        for i in 0..found.spans.len() {
            if i != last
                && let Some(s) = check(&found.spans[i])
            {
                found.last_span.set(i);
                return (Some(s), None);
            }
        }
        let exact_hit = found
            .exact
            .get(found_at(address, key_len))
            .and_then(|(a, n, b_at, l_at, _, shadow)| {
                ((*a, *n, *b_at) == (address, key_len, b_changed) && (*l_at == 0 || *l_at == l_changed))
                    .then(|| shadow.upgrade())
                    .flatten()
            });
        (exact_hit, None)
    });
    let shadow = shadow?;
    // `Weak::upgrade()` on x86-64 executes `lock cmpxchg` (full barrier),
    // ordering the strong count increment before the generation recheck below.
    if BUFFERS_CHANGED.load(Ordering::Acquire) != b_changed {
        return None;
    }
    if shadow.window {
        if LOOSE_CHANGED.load(Ordering::Acquire) != l_changed {
            return None;
        }
        touch_window(&shadow, address, end, len);
    }
    if let Some(ci) = restamp_found_cell {
        FOUND.with(|f| {
            let mut f = f.borrow_mut();
            if let Some(slot) = f.loose_cells.get_mut(ci)
                && slot.3 == l_changed
            {
                slot.2 = b_changed;
            }
        });
    }
    Some(f(&shadow))
}

fn found(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    found_map(address, len, any, Arc::clone)
}

/// Remembers an answer given while `(b_changed, l_changed)` were the counts.
/// Pass `l_changed = 0` for `BUFFERS` entries (immune to `LOOSE` changes).
fn remember(address: u64, len: u64, any: bool, b_changed: u64, l_changed: u64, shadow: &Arc<Shadow>) {
    let key_len = exact_key_len(len, any);
    if held_here() {
        HELD.with(|h| {
            let mut h = h.borrow_mut();
            h.fresh();
            if h.exact.is_empty() {
                h.exact.resize_with(FOUND_MOST, || (0, 0, 0, 0, 0, None));
            }
            h.exact[found_at(address, key_len)] = (address, key_len, b_changed, l_changed, SPAN_BOTH, Some(shadow.clone()));
            h.kept = true;
        });
        return;
    }
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.exact.is_empty() {
            f.exact.resize_with(FOUND_MOST, || (0, 0, 0, 0, 0, std::sync::Weak::new()));
        }
        f.exact[found_at(address, key_len)] = (address, key_len, b_changed, l_changed, SPAN_BOTH, Arc::downgrade(shadow));
    });
}

/// Remembers a safe non-overlapping sub-span `[start, safe_end)` that is
/// guaranteed to resolve to `shadow` for every query matching `flags` while
/// `BUFFERS_CHANGED == changed` (and `LOOSE_CHANGED == l_changed` when `l_changed != 0`).
fn remember_span(address: u64, start: u64, safe_end: u64, changed: u64, l_changed: u64, flags: u8, shadow: &Arc<Shadow>) {
    if held_here() {
        HELD.with(|h| {
            let mut h = h.borrow_mut();
            h.fresh();
            h.kept = true;
            if l_changed != 0
                && safe_end > start
                && (start & !(WINDOW - 1)) == ((safe_end - 1) & !(WINDOW - 1))
            {
                if h.loose_cells.is_empty() {
                    h.loose_cells.resize_with(LOOSE_CELLS, || (0, 0, 0, 0, 0, None));
                }
                h.loose_cells[loose_cell_slot(address)] =
                    (start, safe_end, changed, l_changed, flags, Some(shadow.clone()));
                return;
            }
            for slot in &mut h.spans {
                if slot.0 == start && slot.1 == safe_end && slot.4 == flags {
                    slot.2 = changed;
                    slot.3 = l_changed;
                    slot.5 = Some(shadow.clone());
                    return;
                }
            }
            let i = h.span_next;
            h.span_next = (i + 1) & (FOUND_SPANS - 1);
            h.spans[i] = (start, safe_end, changed, l_changed, flags, Some(shadow.clone()));
        });
        return;
    }
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if l_changed != 0
            && safe_end > start
            && (start & !(WINDOW - 1)) == ((safe_end - 1) & !(WINDOW - 1))
        {
            if f.loose_cells.is_empty() {
                f.loose_cells
                    .resize_with(LOOSE_CELLS, || (0, 0, 0, 0, 0, std::sync::Weak::new()));
            }
            f.loose_cells[loose_cell_slot(address)] =
                (start, safe_end, changed, l_changed, flags, Arc::downgrade(shadow));
            return;
        }
        for slot in &mut f.spans {
            if slot.0 == start && slot.1 == safe_end && slot.4 == flags {
                slot.2 = changed;
                slot.3 = l_changed;
                slot.5 = Arc::downgrade(shadow);
                return;
            }
        }
        let i = f.span_next;
        f.span_next = (i + 1) & (FOUND_SPANS - 1);
        f.spans[i] = (start, safe_end, changed, l_changed, flags, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_BUFFERS_R, &BUFFERS)
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers_write();
    let prev = map.insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
    if len > 0 {
        buf_cell_refs_add(start, start + len);
    }
    bump_buffers_changed();
    if let Some(old) = prev
        && old.end > start
    {
        buf_cell_refs_sub(start, old.end);
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let removed = {
        let mut map = buffers_write();
        let entry = map.remove(&(start, resource));
        if let Some(ref e) = entry {
            bump_buffers_changed();
            if e.end > start {
                buf_cell_refs_sub(start, e.end);
            }
        }
        entry
    };
    if let Some(entry) = removed {
        if let Some(shadow) = entry.shadow {
            shadow.mark_removed();
            HELD_ROUND.fetch_add(1, Ordering::Release);
        }
        BUFFERS_REMOVED.fetch_add(1, Ordering::SeqCst);
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers_read()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
/// Retires any `clamped_to_hole` `LOOSE` window whose 4 MiB cell overlaps `[at, at + len)`
/// so newly mapped memory in that cell becomes visible to subsequent `unsized_ask` queries.
pub(crate) fn clamped_let_go(at: u64, len: u64) -> u64 {
    if len == 0 || CLAMPED_COUNT.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    let end = at.saturating_add(len);
    let cell_lo = at & !(WINDOW - 1);
    let cell_hi = end.saturating_add(WINDOW - 1) & !(WINDOW - 1);
    if CLAMPED_CELL_OVERFLOW.load(Ordering::Acquire) == 0 {
        let mut c = cell_lo;
        let mut any_cell = false;
        while c < cell_hi {
            if cell_has_clamped(c) {
                any_cell = true;
                break;
            }
            match c.checked_add(WINDOW) {
                Some(next) => c = next,
                None => break,
            }
        }
        if !any_cell {
            return 0;
        }
    }
    let matches = |k_start: u64, k_len: u64, shadow: &Shadow| -> bool {
        if !shadow.clamped_to_hole.load(Ordering::Acquire) {
            return false;
        }
        // Only retire a hole-clamped window if `[at, end)` overlaps or directly
        // adjoins `[k_start, k_start + k_len]`; unrelated assets mapped across
        // an unmapped hole elsewhere in the same 4 MiB cell stay valid.
        k_start <= end && at <= k_start.saturating_add(k_len)
    };
    // Fast read-only pre-check so 99% of `title_memory_view` calls never take
    // exclusive `LOOSE.write()` and never stall concurrent `victory-list` workers.
    {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let any = map
            .range((cell_lo, 0)..(cell_hi, 0))
            .any(|((k_start, k_len), shadow)| matches(*k_start, *k_len, shadow));
        if !any {
            return 0;
        }
    }
    let gone: Vec<Arc<Shadow>> = {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((cell_lo, 0)..(cell_hi, 0))
            .filter(|((k_start, k_len), shadow)| matches(*k_start, *k_len, shadow))
            .map(|(key, _)| *key)
            .collect();
        if keys.is_empty() {
            return 0;
        }
        LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        keys.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    let n = gone.len() as u64;
    for shadow in &gone {
        shadow.mark_removed();
    }
    BUFFERS_REMOVED.fetch_add(1, Ordering::SeqCst);
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        if !keys.is_empty() {
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        }
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // Fast read-only pre-check so `in_place_let_go` never bumps `BUFFERS_CHANGED`
        // or takes `BUFFERS.write()` when no in-place buffer overlaps `[at, end)`.
        let any_buf = buffers_read()
            .range(..(end, 0))
            .rev()
            .take(256)
            .any(|(_, entry)| entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()));
        if any_buf {
            let mut map = buffers_write();
            let before = gone.len();
            for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
                if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                    gone.extend(entry.shadow.take());
                }
            }
            if gone.len() > before {
                bump_buffers_changed();
            }
        }
    }
    let n = gone.len() as u64;
    if n > 0 {
        for shadow in &gone {
            shadow.mark_removed();
        }
        BUFFERS_REMOVED.fetch_add(1, Ordering::SeqCst);
    }
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n + clamped_let_go(at, len)
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// Pre-built `Shadow` cache for the at-most-8 `REBAR_DIRECT_REGIONS` slots
/// (`VICTORY_REBAR_SLOT2=1`), indexed by slot and validated by `(cpu_base, generation)`.
static REBAR_DIRECT_SHADOWS: RwLock<[(u64, u64, Option<Arc<Shadow>>); crate::rebar_arena::MAX_DIRECT_REGIONS]> =
    RwLock::new([const { (0, 0, None) }; crate::rebar_arena::MAX_DIRECT_REGIONS]);

/// Retires the cached `Shadow` for a freed Slot-2 `REBAR_DIRECT_REGIONS` entry
/// so the whole-heap `ID3D12Resource` clone is released promptly after GPU retirement.
pub(crate) fn invalidate_rebar_direct_slot(slot_idx: usize) {
    let old = {
        let mut cache = REBAR_DIRECT_SHADOWS.write().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = cache.get_mut(slot_idx) else {
            return;
        };
        entry.0 = 0;
        entry.1 = 0;
        entry.2.take()
    };
    if let Some(prev) = old {
        prev.mark_removed();
        crate::host::retire(prev);
    }
}

/// 4 MiB window cell bases ever observed with shader UAV writes while placed in
/// `RebarSlabPool`. Prevents GPU-written windows from ever being re-admitted to
/// `RebarSlabPool` (routes them to `CardCpu::Direct` `DEFAULT` VRAM instead).
static REBAR_GPU_WRITTEN_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static REBAR_GPU_WRITTEN_CELLS: std::sync::LazyLock<RwLock<std::collections::HashSet<u64>>> =
    std::sync::LazyLock::new(|| RwLock::new(std::collections::HashSet::new()));

#[inline]
fn is_rebar_gpu_written(start: u64, len: u64) -> bool {
    if REBAR_GPU_WRITTEN_COUNT.load(Ordering::Relaxed) == 0 || len == 0 {
        return false;
    }
    let first = start & !(WINDOW - 1);
    let last = start.saturating_add(len.saturating_sub(1)) & !(WINDOW - 1);
    let set = REBAR_GPU_WRITTEN_CELLS.read().unwrap_or_else(|e| e.into_inner());
    let mut cell = first;
    loop {
        if set.contains(&cell) {
            return true;
        }
        if cell >= last {
            return false;
        }
        cell = cell.saturating_add(WINDOW);
    }
}

fn note_rebar_gpu_written(start: u64, len: u64) {
    if len == 0 {
        return;
    }
    let first = start & !(WINDOW - 1);
    let last = start.saturating_add(len.saturating_sub(1)) & !(WINDOW - 1);
    let mut set = REBAR_GPU_WRITTEN_CELLS.write().unwrap_or_else(|e| e.into_inner());
    let mut cell = first;
    let mut added = 0usize;
    loop {
        if set.insert(cell) {
            added += 1;
        }
        if cell >= last {
            break;
        }
        cell = cell.saturating_add(WINDOW);
    }
    if added > 0 {
        REBAR_GPU_WRITTEN_COUNT.fetch_add(added, Ordering::Release);
    }
}

/// O(1) lock-free ReBAR direct-region fast path for `find` / `find_any` / `with_found`.
/// Costs 1 relaxed load when `VICTORY_REBAR_SLOT2=0` (or no direct regions exist),
/// and resolves Slot-2 VAs without touching `BUFFERS`, `LOOSE`, `watch.rs`, or `land.rs`.
#[inline]
fn rebar_direct_shadow(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let (_gpu_va, avail) = crate::rebar_arena::lookup_rebar_va(address)?;
    if len > 1 && avail < len {
        return None;
    }
    let (slot_idx, cpu_base, gpu_base, size, generation) =
        crate::rebar_arena::lookup_rebar_slot(address)?;
    {
        let cache = REBAR_DIRECT_SHADOWS.read().unwrap_or_else(|e| e.into_inner());
        let (cached_base, cached_gen, ref cached_shadow) = cache[slot_idx];
        if cached_base == cpu_base
            && cached_gen == generation
            && let Some(shadow) = cached_shadow
        {
            return Some(shadow.clone());
        }
    }
    let buffer = crate::rebar_arena::direct_region_buffer(slot_idx, cpu_base, generation)?;
    let shadow = Arc::new(Shadow::rebar_direct_new(buffer, cpu_base, gpu_base, size));
    let mut cache = REBAR_DIRECT_SHADOWS.write().unwrap_or_else(|e| e.into_inner());
    let entry = &mut cache[slot_idx];
    if entry.0 == cpu_base
        && entry.1 == generation
        && let Some(existing) = &entry.2
    {
        return Some(existing.clone());
    }
    let old = entry.2.replace(shadow.clone());
    entry.0 = cpu_base;
    entry.1 = generation;
    drop(cache);
    if let Some(prev) = old {
        crate::host::retire(prev);
    }
    Some(shadow)
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if let Some(direct) = rebar_direct_shadow(address, len) {
        return Some(direct);
    }
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if let Some(direct) = rebar_direct_shadow(address, len) {
        return Some(direct);
    }
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return lookup(address, len, false);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if let Some(direct) = rebar_direct_shadow(address, len) {
        return Some(direct);
    }
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

/// Runs `f(&shadow)` without cloning `Arc<Shadow>` on a `HELD` hit.
pub(crate) fn with_found<R>(
    address: u64,
    len: u64,
    any: bool,
    f: impl FnOnce(&Shadow) -> R,
) -> Option<R> {
    if let Some(direct) = rebar_direct_shadow(address, len) {
        return Some(f(&direct));
    }
    let mut cb = Some(f);
    if quick_find()
        && let Some(out) = found_map(address, len, any, |s| (cb.take().unwrap())(s))
    {
        return Some(out);
    }
    let shadow = lookup_uncached(address, len, any)?;
    Some((cb.take().unwrap())(&shadow))
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    if quick_find()
        && let Some(shadow) = found(address, len, any)
    {
        return Some(shadow);
    }
    lookup_uncached(address, len, any)
}

fn lookup_uncached(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    let end = address.checked_add(len.max(1))?;
    let b_changed_before = if quick { BUFFERS_CHANGED.load(Ordering::SeqCst) } else { 0 };
    let cell_start = address & !(WINDOW - 1);
    if cell_start == ((end - 1) & !(WINDOW - 1)) && buf_cell_empty(cell_start) {
        let res = loose_with_span(address, end, len <= 1, any);
        if quick
            && let Some((ref shadow, l_start, l_end, l_span_gen, l_flags)) = res
        {
            let l_changed = if l_span_gen != 0 {
                l_span_gen
            } else {
                LOOSE_CHANGED.load(Ordering::Acquire)
            };
            if !shadow.is_removed() && BUFFERS_CHANGED.load(Ordering::Acquire) == b_changed_before {
                let safe_start = cell_start.max(l_start);
                let safe_end = cell_start.saturating_add(WINDOW).min(l_end);
                if l_span_gen != 0
                    && l_flags != 0
                    && safe_start <= address
                    && end <= safe_end
                {
                    remember_span(address, safe_start, safe_end, b_changed_before, l_changed, l_flags, shadow);
                } else {
                    remember(address, len, any, b_changed_before, l_changed, shadow);
                }
            }
        }
        return res.map(|(s, _, _, _, _)| s);
    }
    let (key, entry_end) = {
        let map = buffers_read();
        let mut hit: Option<((u64, usize), u64, Option<Arc<Shadow>>)> = None;
        let mut prev_start = 0u64;
        let mut prev_max_end = 0u64;
        for (i, (&k, e)) in map.range(..=(address, usize::MAX)).rev().take(64).enumerate() {
            if i == 0 {
                prev_start = k.0;
            }
            if e.end >= end {
                hit = Some((k, e.end, e.shadow.clone()));
                break;
            }
            prev_max_end = prev_max_end.max(e.end);
        }
        match hit {
            // The copy is made already (nearly always).
            Some((key, entry_end, Some(shadow))) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
                    let next_start = map
                        .range((std::ops::Bound::Excluded(key), std::ops::Bound::Unbounded))
                        .next()
                        .map_or(u64::MAX, |(&(s, _), _)| s);
                    let safe_end = entry_end.min(next_start);
                    if safe_end > key.0 && address >= key.0 && end <= safe_end {
                        remember_span(address, key.0, safe_end, changed, 0, SPAN_BOTH, &shadow);
                    } else {
                        remember(address, len, any, changed, 0, &shadow);
                    }
                }
                return Some(shadow);
            }
            Some((key, entry_end, None)) => (key, entry_end),
            None => {
                let (b_changed, gap_start, gap_end) = if quick {
                    let next_start = map
                        .range((
                            std::ops::Bound::Excluded((address, usize::MAX)),
                            std::ops::Bound::Unbounded,
                        ))
                        .next()
                        .map_or(u64::MAX, |(&(s, _), _)| s);
                    (
                        BUFFERS_CHANGED.load(Ordering::Acquire),
                        prev_start.saturating_add(1).max(prev_max_end),
                        next_start,
                    )
                } else {
                    (0, u64::MAX, 0)
                };
                drop(map);
                let res = loose_with_span(address, end, len <= 1, any);
                if quick
                    && b_changed == b_changed_before
                    && let Some((ref shadow, l_start, l_end, l_span_gen, l_flags)) = res
                {
                    let l_changed = if l_span_gen != 0 {
                        l_span_gen
                    } else {
                        LOOSE_CHANGED.load(Ordering::Acquire)
                    };
                    if !shadow.is_removed() && BUFFERS_CHANGED.load(Ordering::Acquire) == b_changed {
                        let safe_start = gap_start.max(l_start);
                        let safe_end = gap_end.min(l_end);
                        if l_span_gen != 0
                            && l_flags != 0
                            && safe_start <= address
                            && end <= safe_end
                        {
                            remember_span(address, safe_start, safe_end, b_changed, l_changed, l_flags, shadow);
                        } else {
                            remember(address, len, any, b_changed, l_changed, shadow);
                        }
                    }
                }
                return res.map(|(s, _, _, _, _)| s);
            }
        }
    };
    // Build the host buffer OUTSIDE `BUFFERS.write()` so D3D12 resource creation
    // and residency waits (0.5-2.2 ms) never stall concurrent command translator
    // threads reading `BUFFERS`. If another thread races and installs the shadow
    // first (or unregisters the entry), our unused `Shadow` drops cleanly outside
    // the lock.
    let buf_len = entry_end - key.0;
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = buf_len.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && (buf_len >= card_min_for(key.0, buf_len) || card_all());
    // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
    // title's 32-bit graphics heap in place, big or not, plus 64-bit non-WC
    // sections (and `< card_min_for` WC buffers that cannot go to local VRAM
    // and would otherwise fall back to CPU-diffed D3D12 shared copies).
    let made: Arc<Shadow> = if let Some(placed) = crate::port::place_for_allow_wc(key.0, buf_len, false, !big) {
        Arc::new(Shadow::placed(placed, key.0, buf_len, false))
    } else if !big && let Some(placed) = crate::inplace::place_for(key.0, buf_len, false) {
        Arc::new(Shadow::placed(placed, key.0, buf_len, false))
    } else {
        // Try placing big title buffers directly into local VRAM first when
        // `VICTORY_SEND_OWN` allows plain host-heap CPU backing: avoids
        // allocating a duplicate WDDM `NON_LOCAL` shared buffer and eliminates
        // 64 KiB padding on thousands of small card buffers.
        let (buffer, data, card) = if card_cpu_heap_ok()
            && let Some(on_card) = card_for_at(key.0, buf_len, size)
        {
            crate::host::name(&on_card, || format!("title buffer {:#x}+{buf_len:#x} on the card", key.0));
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len = buf_len,
                "a buffer's host copy is in the card's memory"
            );
            let card = Card {
                cpu: CardCpu::LazyCpu(LazyPieces::new()),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                size,
                vram_counted: true,
                by_address_vram: false,
            };
            (on_card, std::ptr::null_mut(), Some(card))
        } else {
            let (buffer, data) = host()?.shared_buffer(size)?;
            crate::host::name(&buffer, || format!("title buffer {:#x}+{buf_len:#x}", key.0));
            // A big one, with `cards`: shaders get a buffer in the card's own
            // memory, and the one just made is the CPU's side.
            match card_for_at(key.0, buf_len, size) {
                Some(on_card) => {
                    crate::host::name(&on_card, || format!("title buffer {:#x}+{buf_len:#x} on the card", key.0));
                    tracing::info!(
                        start = format_args!("{:#x}", key.0),
                        len = buf_len,
                        "a buffer's host copy is in the card's memory"
                    );
                    let card = Card {
                        cpu: CardCpu::Gpu(buffer),
                        before: Mutex::default(),
                        dirty: Mutex::default(),
                        sent: Mutex::default(),
                        touched: Default::default(),
                        size,
                        vram_counted: true,
                        by_address_vram: false,
                    };
                    (on_card, data, Some(card))
                }
                None => (buffer, data, None),
            }
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if buf_len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len = buf_len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len = buf_len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, buf_len);
        shadow.card = card;
        Arc::new(shadow)
    };
    let (winner, inserted_card) = {
        let mut map = buffers_write();
        let Some(entry) = map.get_mut(&key) else {
            drop(map);
            drop(made);
            return loose_with_span(address, end, len <= 1, any).map(|(s, _, _, _, _)| s);
        };
        if let Some(existing) = &entry.shadow {
            (existing.clone(), false)
        } else {
            let has_card = made.card.is_some();
            entry.shadow = Some(made.clone());
            bump_buffers_changed();
            (made, has_card)
        }
    };
    if inserted_card {
        register_carded(&winner);
    }
    Some(winner)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let mut on_card_vram = false;
    let (buffer, data, cpu) = if card_cpu_heap_ok() {
        let on_card = if room && BY_ADDRESS_USED.fetch_add(len, Ordering::Relaxed) + len <= most {
            host.uav_buffer(len).or_else(|| {
                BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
                None
            })
        } else {
            if room {
                BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
            }
            None
        };
        let buffer = match on_card {
            Some(buffer) => {
                on_card_vram = true;
                BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
                buffer
            }
            None => host.shared_buffer(len)?.0,
        };
        (buffer, std::ptr::null_mut(), CardCpu::LazyCpu(LazyPieces::new()))
    } else {
        let (staging, data) = host.shared_buffer(len)?;
        let on_card = if room && BY_ADDRESS_USED.fetch_add(len, Ordering::Relaxed) + len <= most {
            host.uav_buffer(len).or_else(|| {
                BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
                None
            })
        } else {
            if room {
                BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
            }
            None
        };
        let buffer = match on_card {
            Some(buffer) => {
                on_card_vram = true;
                BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
                buffer
            }
            None => host.shared_buffer(len)?.0,
        };
        crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
        (buffer, data, CardCpu::Gpu(staging))
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // `by_address` tracks its own VRAM budget via `BY_ADDRESS_USED` / `BY_ADDRESS_CARD_BYTES`
    // (`VICTORY_MEMORY_CARD_MB`), so do NOT charge `WINDOW_CARD_BYTES` here.
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        cpu,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        size: len,
        vram_counted: false,
        by_address_vram: on_card_vram,
    });
    let shadow = Arc::new(shadow);
    register_carded(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

/// Count of live `clamped_to_hole` windows placed in `LOOSE`.
static CLAMPED_COUNT: AtomicU64 = AtomicU64::new(0);

/// Lock-free per-4-MiB-cell refcount of live `clamped_to_hole` windows so
/// non-clamped cells keep the O(1) `LOOSE` TLS span cache active even while
/// thousands of clamped windows exist elsewhere in the address space.
const CLAMPED_CELL_BUCKETS: usize = 4096;
static CLAMPED_CELL_REFS: [std::sync::atomic::AtomicU16; CLAMPED_CELL_BUCKETS] =
    [const { std::sync::atomic::AtomicU16::new(0) }; CLAMPED_CELL_BUCKETS];
static CLAMPED_CELL_OVERFLOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[inline]
fn clamped_cell_inc_span(start: u64, len: u64) {
    if len == 0 {
        return;
    }
    let c0 = start >> 22;
    let c1 = start.saturating_add(len - 1) >> 22;
    if c1 - c0 >= CLAMPED_CELL_BUCKETS as u64 {
        CLAMPED_CELL_OVERFLOW.fetch_add(1, Ordering::Release);
        return;
    }
    for c in c0..=c1 {
        let slot = &CLAMPED_CELL_REFS[buf_cell_bucket(c)];
        let mut cur = slot.load(Ordering::Relaxed);
        loop {
            if cur == u16::MAX {
                CLAMPED_CELL_OVERFLOW.fetch_add(1, Ordering::Release);
                break;
            }
            match slot.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }
}

#[inline]
fn clamped_cell_dec_span(start: u64, len: u64) {
    if len == 0 {
        return;
    }
    let c0 = start >> 22;
    let c1 = start.saturating_add(len - 1) >> 22;
    if c1 - c0 >= CLAMPED_CELL_BUCKETS as u64 {
        CLAMPED_CELL_OVERFLOW.fetch_sub(1, Ordering::Release);
        return;
    }
    for c in c0..=c1 {
        let slot = &CLAMPED_CELL_REFS[buf_cell_bucket(c)];
        let mut cur = slot.load(Ordering::Relaxed);
        loop {
            if cur == u16::MAX {
                CLAMPED_CELL_OVERFLOW.fetch_sub(1, Ordering::Release);
                break;
            }
            if cur == 0 {
                break;
            }
            match slot.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }
}

#[inline]
fn cell_has_clamped(cell_addr: u64) -> bool {
    CLAMPED_CELL_OVERFLOW.load(Ordering::Acquire) > 0
        || CLAMPED_CELL_REFS[buf_cell_bucket(cell_addr >> 22)].load(Ordering::Acquire) > 0
}

pub(crate) fn clamped_port1_count() -> u64 {
    CLAMPED_COUNT.load(Ordering::Relaxed)
}

#[inline]
fn can_clamp_unsized(c_end: u64, lim_end: u64, next_cover: crate::inplace::Cover) -> bool {
    c_end >= lim_end || matches!(next_cover, crate::inplace::Cover::None)
}

/// Monotonic generation bumped on every `LOOSE` insert or removal so recording
/// threads can cache non-overlapping loose window spans lock-free in TLS.
static LOOSE_CHANGED: AtomicU64 = AtomicU64::new(1);

const LOOSE_FOUND_BUCKETS: usize = 512;

struct LooseFoundCache {
    buckets: Vec<(u64, u64, u64, u8, std::sync::Weak<Shadow>)>,
}

impl LooseFoundCache {
    const fn new() -> Self {
        Self { buckets: Vec::new() }
    }
}

thread_local! {
    static LOOSE_FOUND: std::cell::RefCell<LooseFoundCache> = const { std::cell::RefCell::new(LooseFoundCache::new()) };
}

#[inline]
fn loose_bucket(address: u64) -> usize {
    ((address >> 19).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize & (LOOSE_FOUND_BUCKETS - 1)
}

fn loose_found(address: u64, end: u64, unsized_ask: bool) -> Option<(Arc<Shadow>, u64, u64, u64, u8)> {
    let changed = LOOSE_CHANGED.load(Ordering::Acquire);
    let need = if unsized_ask { SPAN_UNSIZED } else { SPAN_SIZED };
    let (shadow, start, safe_end, flags) = LOOSE_FOUND.with(|f| {
        let f = f.borrow();
        let (start, safe_end, at, flags, shadow) = f.buckets.get(loose_bucket(address))?;
        (*at == changed && (*flags & need) != 0 && address >= *start && end <= *safe_end)
            .then(|| shadow.upgrade().map(|s| (s, *start, *safe_end, *flags)))
            .flatten()
    })?;
    // `Weak::upgrade()` on x86-64 executes `lock cmpxchg` (full barrier),
    // ordering the strong count increment before the generation recheck below.
    (LOOSE_CHANGED.load(Ordering::Acquire) == changed).then_some((shadow, start, safe_end, changed, flags))
}

fn loose_remember(address: u64, start: u64, safe_end: u64, changed: u64, flags: u8, shadow: &Arc<Shadow>) {
    LOOSE_FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.buckets.is_empty() {
            f.buckets.resize_with(LOOSE_FOUND_BUCKETS, || (0, 0, 0, 0, std::sync::Weak::new()));
        }
        f.buckets[loose_bucket(address)] = (start, safe_end, changed, flags, Arc::downgrade(shadow));
    });
}

fn loose_with_span(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<(Arc<Shadow>, u64, u64, u64, u8)> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask && shadow.unsized_asks.load(Ordering::Relaxed) == 0 {
            shadow.unsized_asks.store(1, Ordering::Relaxed);
        }
    };
    let quick_loose = quick_find();
    if quick_loose && let Some((shadow, s, e, gen_, flags)) = loose_found(address, end, unsized_ask) {
        note(&shadow);
        return Some((shadow, s, e, gen_, flags));
    }
    // The window is there already (nearly always): readers share the lock.
    // With tails or a finer grid the window to take is chosen among those
    // there; that choice is made under the shared lock too (it was made
    // only under the write lock, which every list thread then queued for:
    // 16.5% of their time in CPU profiling), and the write lock is
    // taken only to make a window.
    {
        let map = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_LOOSE_R, &LOOSE);
        let found_kv: Option<((u64, u64), &Arc<Shadow>)> = if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).and_then(|k| map.get(&k).map(|s| (k, s)))
        } else if any && fine() && !unsized_ask {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end)
                .or(Some(named))
                .and_then(|k| map.get(&k).map(|s| (k, s)))
        } else if let Some((&k, s)) = map.get_key_value(&named) {
            Some((k, s))
        } else if !unsized_ask {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).and_then(|k| map.get(&k).map(|s| (k, s)))
        } else if cell_has_clamped(cell) {
            let there = map
                .range((cell, 0)..=(address, u64::MAX))
                .filter(|(_, s)| s.clamped_to_hole.load(Ordering::Acquire))
                .map(|(key, _)| *key);
            holder(there, address, end).and_then(|k| map.get(&k).map(|s| (k, s)))
        } else {
            None
        };
        if let Some((key, shadow)) = found_kv {
            let mut span = (0u64, 0u64, 0u64, 0u8);
            if quick_loose {
                let changed = LOOSE_CHANGED.load(Ordering::Acquire);
                let cell_not_clamped = !cell_has_clamped(cell);
                if !tails()
                    && cell_not_clamped
                    && !unsized_ask
                    && !any
                    && key == named
                    && key.1 == window()
                {
                    // Exact named-window hit (512 KiB under `fine()`, or 4 MiB):
                    // `map.get_key_value(&named)` always wins for sized asks inside
                    // `[key.0, key.0 + key.1)`, so skip both `BTreeMap::range` scans.
                    let k_end = key.0.saturating_add(key.1);
                    if key.0 <= address && end <= k_end {
                        let flags = if key == (cell, WINDOW) { SPAN_BOTH } else { SPAN_SIZED };
                        loose_remember(address, key.0, k_end, changed, flags, shadow);
                        span = (key.0, k_end, changed, flags);
                    }
                } else if !tails()
                    && cell_not_clamped
                    && key == (cell, WINDOW)
                    && (!fine() || unsized_ask)
                {
                    let c_end = cell.saturating_add(WINDOW);
                    if cell <= address && end <= c_end {
                        let flags = if !fine() { SPAN_BOTH } else { SPAN_UNSIZED };
                        loose_remember(address, cell, c_end, changed, flags, shadow);
                        span = (cell, c_end, changed, flags);
                    }
                } else {
                    let unsized_ok = if tails() {
                        key.0 >= cell && key.0 % TAIL_STEP == 0 && key.0 + key.1 == cell + WINDOW
                    } else {
                        (key.0 == cell && key.1 == WINDOW) || shadow.clamped_to_hole.load(Ordering::Acquire)
                    };
                    let prev_end = map
                        .range((cell, 0)..key)
                        .map(|(&(ps, pl), _)| ps.saturating_add(pl))
                        .max()
                        .unwrap_or(0);
                    let next_start = map
                        .range((std::ops::Bound::Excluded(key), std::ops::Bound::Unbounded))
                        .next()
                        .map_or(u64::MAX, |(&(ns, _), _)| ns);
                    let safe_start = key.0.max(prev_end).max(cell);
                    let safe_end = key.0.saturating_add(key.1).min(next_start).min(cell.saturating_add(WINDOW));
                    if safe_start <= address && end <= safe_end {
                        let flags = SPAN_SIZED | if unsized_ok { SPAN_UNSIZED } else { 0 };
                        loose_remember(address, safe_start, safe_end, changed, flags, shadow);
                        span = (safe_start, safe_end, changed, flags);
                    } else if unsized_ask && !tails() && key == (cell, WINDOW) {
                        // Sibling 512 KiB windows inside the same 4 MiB cell do not affect
                        // `unsized_ask`, which always resolves to `(cell, WINDOW)` via `get_key_value`.
                        let c_end = cell.saturating_add(WINDOW);
                        loose_remember(address, cell, c_end, changed, SPAN_UNSIZED, shadow);
                        span = (cell, c_end, changed, SPAN_UNSIZED);
                    }
                }
            }
            note(shadow);
            return Some((shadow.clone(), span.0, span.1, span.2, span.3));
        }
    }
    loose_create(address, end, unsized_ask, any, cell, named).map(|s| (s, 0, 0, 0, 0))
}

/// Per-`(start, len)` singleflight table preventing concurrent threads in
/// [`loose_create`] from racing to allocate duplicate D3D12 buffers for the
/// same missing `LOOSE` window span.
#[allow(clippy::type_complexity)]
static LOOSE_INFLIGHT: Mutex<
    Option<std::collections::HashMap<(u64, u64), Arc<(Mutex<bool>, std::sync::Condvar)>>>,
> = Mutex::new(None);

struct LooseInflightGuard {
    key: (u64, u64),
    gate: Arc<(Mutex<bool>, std::sync::Condvar)>,
}

impl Drop for LooseInflightGuard {
    fn drop(&mut self) {
        {
            let mut inflight = LOOSE_INFLIGHT.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(map) = inflight.as_mut() {
                map.remove(&self.key);
            }
        }
        let (done, cvar) = &*self.gate;
        *done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cvar.notify_all();
    }
}

fn loose_create(
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    cell: u64,
    named: (u64, u64),
) -> Option<Arc<Shadow>> {
    let note = |shadow: &Shadow| {
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask && shadow.unsized_asks.load(Ordering::Relaxed) == 0 {
            shadow.unsized_asks.store(1, Ordering::Relaxed);
        }
    };
    let lookup_in_loose = || -> Result<Arc<Shadow>, (u64, u64)> {
        let map = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_LOOSE_R, &LOOSE);
        let (start, len) = if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if any && fine() && !unsized_ask {
            // The windows that begin in the ask's cell at or below the ask (one
            // that begins in a cell below and reaches this far is passed over:
            // the ask then makes its own).
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else if map.contains_key(&named) {
            named
        } else if !unsized_ask {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else if cell_has_clamped(cell) {
            let there = map
                .range((cell, 0)..=(address, u64::MAX))
                .filter(|(_, s)| s.clamped_to_hole.load(Ordering::Acquire))
                .map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        };
        if let Some(shadow) = map.get(&(start, len)) {
            note(shadow);
            return Ok(shadow.clone());
        }
        Err((start, len))
    };
    // Deduplicate concurrent creators for the same missing `(start, len)` span:
    // the first thread creates the buffer outside `LOOSE` while peers wait on
    // its condvar and then reuse the winner's `Arc<Shadow>` from `LOOSE`.
    let mut waited = false;
    let ((start, len), _inflight) = loop {
        let key = match lookup_in_loose() {
            Ok(shadow) => return Some(shadow),
            Err(key) => key,
        };
        let wait_gate = {
            let mut inflight = LOOSE_INFLIGHT.lock().unwrap_or_else(|e| e.into_inner());
            let map = inflight.get_or_insert_with(std::collections::HashMap::new);
            if let Some(existing) = map.get(&key) {
                Some(existing.clone())
            } else {
                let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
                map.insert(key, gate.clone());
                break (key, Some(LooseInflightGuard { key, gate }));
            }
        };
        if let Some(gate) = wait_gate {
            let (done, cvar) = &*gate;
            let mut finished = done.lock().unwrap_or_else(|e| e.into_inner());
            while !*finished {
                finished = cvar.wait(finished).unwrap_or_else(|e| e.into_inner());
            }
            if waited {
                match lookup_in_loose() {
                    Ok(shadow) => return Some(shadow),
                    Err(k) => break (k, None),
                }
            }
            waited = true;
        }
    };
    let finish_at = |k_start: u64, k_len: u64, promote_clamped: bool, shadow: Arc<Shadow>| -> Option<Arc<Shadow>> {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if let Some(theirs) = map.get(&(k_start, k_len)) {
            if promote_clamped && !theirs.clamped_to_hole.swap(true, Ordering::AcqRel) {
                CLAMPED_COUNT.fetch_add(1, Ordering::Relaxed);
                clamped_cell_inc_span(theirs.start, theirs.len);
                LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
            }
            note(theirs);
            return Some(theirs.clone());
        }
        note(&shadow);
        LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        map.insert((k_start, k_len), shadow.clone());
        Some(shadow)
    };
    let finish = |shadow: Arc<Shadow>| -> Option<Arc<Shadow>> { finish_at(start, len, false, shadow) };
    // Single `VIEWS.read()` query for both Port 1 zero-copy placement (full or
    // hole-clamped) and VA-contiguous placeholder hole clamping for D3D12 `LOOSE`
    // copies, avoiding a redundant full-4 MiB `port::place_for` miss on 64-bit
    // sparse placeholder banks.
    let lim_start = cell.min(start);
    let lim_end = (cell + WINDOW).max(start + len);
    let req_bytes = end.saturating_sub(address).max(1) as usize;
    let (stretch_info, mapped_span) =
        crate::inplace::window_clamp_info(address as usize, req_bytes, lim_start as usize, lim_end as usize);
    let port_wanted = crate::port::wanted(address, req_bytes as u64);
    if port_wanted && let Some((run_start, run_bytes, next_cov)) = stretch_info {
        let run_s = run_start as u64;
        let run_e = run_s.saturating_add(run_bytes as u64);
        if run_s <= start && run_e >= start + len {
            if let Some(placed) = crate::port::place_for(start, len, true) {
                let shadow = Arc::new(Shadow::placed(placed, start, len, true));
                return finish(shadow);
            }
        } else {
            let c_start = run_s.max(lim_start);
            let c_end = run_e.min(lim_end);
            let hole_safe = can_clamp_unsized(c_end, lim_end, next_cov);
            let clamp_ok = !unsized_ask || hole_safe;
            if clamp_ok && c_start <= address && c_end >= end && (c_start, c_end - c_start) != (start, len) {
                let c_len = c_end - c_start;
                if let Some(placed) = crate::port::place_for(c_start, c_len, true) {
                    let shadow = Shadow::placed(placed, c_start, c_len, true);
                    if hole_safe {
                        shadow.clamped_to_hole.store(true, Ordering::Release);
                        CLAMPED_COUNT.fetch_add(1, Ordering::Relaxed);
                        clamped_cell_inc_span(shadow.start, shadow.len);
                    }
                    return finish_at(c_start, c_len, hole_safe, Arc::new(shadow));
                }
            }
        }
    } else if let Some(placed) = crate::inplace::place_for(start, len, true) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        return finish(shadow);
    }
    // VA-contiguous hole clamping for D3D12 copies inside registered placeholders:
    // avoids allocating 4 MiB BAR/VRAM/Shared buffers over mostly unmapped holes.
    let (copy_start, copy_len, copy_clamped) = if let Some((ms, me)) = mapped_span {
        let (cs, ce) = (ms as u64, me as u64);
        if cs <= address && ce >= end && (cs, ce - cs) != (start, len) {
            (cs, ce - cs, true)
        } else {
            (start, len, false)
        }
    } else {
        (start, len, false)
    };
    let finish_copy = |shadow: Shadow| -> Option<Arc<Shadow>> {
        if copy_clamped {
            shadow.clamped_to_hole.store(true, Ordering::Release);
            CLAMPED_COUNT.fetch_add(1, Ordering::Relaxed);
            clamped_cell_inc_span(shadow.start, shadow.len);
        }
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            register_carded(&shadow);
        }
        finish_at(copy_start, copy_len, copy_clamped, shadow)
    };
    let make_direct = |on_card: ID3D12Resource| -> Option<Arc<Shadow>> {
        crate::host::name(&on_card, || format!("title memory {copy_start:#x}+{copy_len:#x} direct on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { on_card.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(on_card, std::ptr::null_mut(), gpu, copy_start, copy_len);
        shadow.window = true;
        shadow.card = Some(Card {
            cpu: CardCpu::Direct,
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size: copy_len,
            vram_counted: true,
            by_address_vram: false,
        });
        finish_copy(shadow)
    };
    // Route cold `0x5..0x8` streaming / `GPU_ARENA` (`0x0801`) windows to
    // `CardCpu::Direct` `DEFAULT` VRAM FIRST (1-time upload) so they do not
    // consume the 1024 MiB CPU-mapped ReBAR (`WINDOW_MAPPED_BYTES`) budget
    // needed by hot CPU-written windows (`#151/#183`) or spill into Shared L0
    // when Op-2 is excluded from Port 1 (`VICTORY_PORT1_NO_OP2=1`).
    let is_op2 = crate::wc::is_gpu_arena_no_cpu(copy_start as usize, copy_len as usize);
    // Opt-in `VICTORY_REBAR_POOL4=1` (default 0): route pure `Op-2` (`GPU_ARENA`-only,
    // `window == true`) buffers into `RebarSlabPool` (`256 MiB` `GPU_UPLOAD` slabs,
    // direct `memcpy` + `_mm_sfence()`, zero `CardCpu`/`CopyBufferRegion`).
    // Keep any window cell ever observed GPU-written off `RebarSlabPool` so it
    // falls through to `CardCpu::Direct` (`DEFAULT` VRAM with GPU-side compare).
    if is_op2
        && crate::rebar_arena::pool4_enabled()
        && !is_rebar_gpu_written(copy_start, copy_len)
        && let Some(slice) = crate::rebar_arena::alloc_pool4_slice(copy_len)
    {
        let buffer = slice.buffer.clone();
        let data = slice.cpu_ptr;
        let gpu = slice.gpu_va;
        let mut shadow = Shadow::new(buffer, data, gpu, copy_start, copy_len);
        shadow.window = true;
        shadow.rebar_slice = Some(slice);
        return finish_copy(shadow);
    }
    let cold_stream = copy_start >= (1u64 << 32) && (copy_start < (0x9u64 << 32) || is_op2);
    if window_direct_ok()
        && cold_stream
        && let Some(on_card) = if is_op2 {
            window_room_for_op2(copy_len)
        } else {
            window_room_for(copy_len)
        }
    {
        return make_direct(on_card);
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(copy_len) {
        crate::host::name(&buffer, || format!("title memory {copy_start:#x}+{copy_len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, copy_start, copy_len);
        shadow.window = true;
        shadow.mapped = true;
        return finish_copy(shadow);
    }
    // Zero-staging direct VRAM window: place loose title windows directly in
    // fast local VRAM without allocating a duplicate WDDM `NON_LOCAL` shared
    // buffer or duplicate CPU shadow. Moves gigabytes out of Shared GPU into
    // idle GDDR6 at net-zero extra commit. Keep low 32-bit dynamic rings
    // (`start < 4 GiB`, typically written every frame) out of direct staging.
    if window_direct_ok()
        && !cold_stream
        && copy_start >= (1u64 << 32)
        && let Some(on_card) = window_room_for(copy_len)
    {
        return make_direct(on_card);
    }
    let (buffer, data) = host()?.shared_buffer(copy_len)?;
    crate::host::name(&buffer, || format!("title memory {copy_start:#x}+{copy_len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    // When `window_direct_ok()` is true, NEVER re-probe `window_card_for()`
    // here: doing so races with concurrent VRAM evictions (TOCTOU) and wraps
    // the fallback `shared_buffer` into duplicate `CardCpu::Gpu` (+13..63 MiB
    // in both Shared L0 and VRAM, `#161`).
    let (buffer, card) = if window_direct_ok() {
        (buffer, None)
    } else {
        match window_card_for(copy_len) {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title memory {copy_start:#x}+{copy_len:#x} on the card"));
                let card = Card {
                    cpu: CardCpu::Gpu(buffer),
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(),
                    size: copy_len,
                    vram_counted: true,
                    by_address_vram: false,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        }
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{copy_start:#x}"),
        len = copy_len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, copy_start, copy_len);
    shadow.window = true;
    shadow.card = card;
    finish_copy(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: RwLock<BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>> = RwLock::new(BTreeMap::new());

/// The askings of [`exact`] so far (its clock for "not asked for lately").
static EXACT_TICK: AtomicU64 = AtomicU64::new(0);

/// The size of [`EXACT`]'s map at which its next sweep comes.
static EXACT_SWEEP_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    // Never create a duplicate `shared_buffer` shadow over a direct-mapped Slot-2
    // `GPU_UPLOAD` ReBAR region (`VICTORY_REBAR_SLOT2=1`): doing so would run
    // `watch.rs` (`VirtualProtect`) and CPU WC-BAR reads (`5.6 MB/s`) on Slot-2.
    if crate::rebar_arena::lookup_rebar_va(address).is_some() {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let now = EXACT_TICK.fetch_add(1, Ordering::Relaxed) + 1;
    // Found (nearly always): under the shared lock, so that list threads
    // asking at once do not queue (6.7% of their time in CPU profiling).
    {
        let map = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_EXACT_R, &EXACT);
        if let Some((shadow, used)) = map.get(&(address, len)) {
            used.store(now, Ordering::Relaxed);
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
    }
    let mut map = crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_EXACT_W, &EXACT);
    if let Some((shadow, used)) = map.get(&(address, len)) {
        used.store(now, Ordering::Relaxed);
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    // The sweep looks at every copy kept (two COM calls each) under the
    // lock every list thread takes here: done on every miss, with ~2,700
    // kept, it was a fifth of the list threads' time in CPU profiling.
    // Now only once the map has doubled since the last sweep.
    if map.len() >= EXACT_SWEEP_AT.load(Ordering::Relaxed).max(MANY) {
        let before = map.len();
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            let keep = Arc::strong_count(shadow) > 1
                || crate::host::references(&shadow.buffer) > 1
                || used.load(Ordering::Relaxed) + LATELY > now;
            if !keep {
                shadow.mark_removed();
            }
            keep
        });
        if map.len() < before {
            BUFFERS_REMOVED.fetch_add(1, Ordering::SeqCst);
        }
        EXACT_SWEEP_AT.store((map.len() * 2).max(MANY), Ordering::Relaxed);
    }
    // The host buffer is made without the lock (a driver call), and the
    // map asked again after: a thread that made the same copy meanwhile wins.
    drop(map);
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    let mut map = EXACT.write().unwrap_or_else(|e| e.into_inner());
    if let Some((theirs, used)) = map.get(&(address, len)) {
        used.store(now, Ordering::Relaxed);
        theirs.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(theirs.clone());
    }
    map.insert((address, len), (shadow.clone(), AtomicU64::new(now)));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.read().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, bar_line, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        tail_of, window_of, window_victims,
    };

    #[test]
    fn windows_go_to_the_card_below_eighty_percent_unless_set() {
        assert_eq!(bar_line(None), 80);
        assert_eq!(bar_line(Some("92")), 92);
        assert_eq!(bar_line(Some("99")), 97);
        assert_eq!(bar_line(Some("20")), 50);
        assert_eq!(bar_line(Some("x")), 80);
    }

    #[test]
    fn window_budget_evicts_oldest_only_until_it_fits() {
        const M: u64 = 1 << 20;
        // Oldest first: 10, 20 and 30 MiB. Keeping 50 MiB must free only the
        // oldest copy (60 MiB left before, 50 MiB after).
        let entries = [(1u64, 10 * M, 1usize), (2, 20 * M, 2), (3, 30 * M, 3)];
        assert_eq!(window_victims(&entries, 50 * M), vec![0]);
        // A tighter cap takes the newest as well.
        assert_eq!(window_victims(&entries, 20 * M), vec![0, 1, 2]);
    }

    #[test]
    fn window_budget_counts_one_copy_under_several_keys_once() {
        const M: u64 = 1 << 20;
        // The first two entries are one copy; 50 MiB is live, not 80.
        // Without dedupe both would be picked to reach a 40 MiB cap.
        let entries = [(1u64, 30 * M, 7usize), (2, 30 * M, 7), (3, 20 * M, 8)];
        assert_eq!(window_victims(&entries, 40 * M), vec![0]);
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }

    #[test]
    fn shadow_span_bounds_and_buffer_gpu_handle_aslr_64bit_and_bias() {
        let span_contains = |start: u64, len: u64, addr: u64| {
            addr.checked_sub(start).filter(|&at| at < len)
        };
        // ASLR-shifted 32-bit heap where start (0x0cee_0000) > len (0x0ae0_0000).
        let (s32, l32) = (0x0cee_0000u64, 0x0ae0_0000u64);
        assert_eq!(span_contains(s32, l32, s32), Some(0));
        assert_eq!(span_contains(s32, l32, s32 + 0x1000), Some(0x1000));
        assert_eq!(span_contains(s32, l32, s32 + l32 - 1), Some(l32 - 1));
        assert_eq!(span_contains(s32, l32, s32 - 1), None);
        assert_eq!(span_contains(s32, l32, s32 + l32), None);

        // High 64-bit heap where start (0x5_0000_0000) >> len (0x10_0000).
        let (s64, l64) = (0x5_0000_0000u64, 0x10_0000u64);
        assert_eq!(span_contains(s64, l64, s64), Some(0));
        assert_eq!(span_contains(s64, l64, s64 + l64 - 4), Some(l64 - 4));
        assert_eq!(span_contains(s64, l64, s64 + l64), None);
    }

    #[test]
    fn held_cache_updates_last_span_and_clears_index() {
        let h = super::HeldCache::new();
        assert_eq!(h.last_span.get(), 0);
        h.last_span.set(3);
        assert_eq!(h.last_span.get(), 3);
        let mut h_mut = h;
        h_mut.kept = true;
        h_mut.clear();
        assert_eq!(h_mut.last_span.get(), 0);
        assert_eq!(h_mut.checks.get(), 0);
        assert!(!h_mut.kept);
    }

    #[test]
    fn copied_block_min_tracks_minimum_across_partial_and_full_blocks() {
        use std::sync::atomic::Ordering;
        use super::Shadow;
        let Some(host) = crate::host::host() else {
            return;
        };
        const PAGES: usize = 130;
        const BYTES: usize = PAGES * super::PAGE;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        unsafe {
            let base = windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                BYTES,
                windows_sys::Win32::System::Memory::MEM_RESERVE
                    | windows_sys::Win32::System::Memory::MEM_COMMIT
                    | MEM_WRITE_WATCH,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            ) as usize;
            assert_ne!(base, 0);
            let placed = crate::inplace::place_part(&host.device, base as u64, BYTES as u64)
                .unwrap_or_else(|e| panic!("place_part failed: {e:?}"));
            let shadow = Shadow::placed_for_test(placed, base as u64, BYTES as u64);
            assert_eq!(shadow.copied_block_min.len(), 3);
            {
                let _guard = shadow.copied_write.lock().unwrap_or_else(|e| e.into_inner());
                // Fill blocks 0, 1 (64 pages each) and partial block 2 (2 pages).
                for i in 0..PAGES {
                    shadow.copied[i].store(100 + (i as u64 % 5), Ordering::Release);
                }
                shadow.copied[70].store(55, Ordering::Release);
                shadow.copied[129].store(77, Ordering::Release);
                shadow.refresh_copied_block_mins(vec![0, 1, 2]);
            }
            assert_eq!(shadow.copied_block_min[0].load(Ordering::Acquire), 100);
            assert_eq!(shadow.copied_block_min[1].load(Ordering::Acquire), 55);
            assert_eq!(shadow.copied_block_min[2].load(Ordering::Acquire), 77);

            // Clearing one page in block 1 drops block min 1 back to 0.
            {
                let _guard = shadow.copied_write.lock().unwrap_or_else(|e| e.into_inner());
                shadow.copied[80].store(0, Ordering::Release);
                shadow.refresh_copied_block_min_block(1);
            }
            assert_eq!(shadow.copied_block_min[1].load(Ordering::Acquire), 0);

            drop(shadow);
            for _ in 0..500 {
                if windows_sys::Win32::System::Memory::VirtualFree(
                    base as *mut _,
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                ) != 0
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }

    #[test]
    fn held_loose_unsized_hit_touches_window() {
        use std::sync::atomic::Ordering;
        super::let_go_held();
        let Some(host) = crate::host::host() else {
            assert_eq!(super::with_found(0x7000_0000_1200, 1, false, |s| s.offset(0x7000_0000_1200)), None);
            return;
        };
        const K64: usize = 64 << 10;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        unsafe {
            let base = windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                K64,
                windows_sys::Win32::System::Memory::MEM_RESERVE
                    | windows_sys::Win32::System::Memory::MEM_COMMIT
                    | MEM_WRITE_WATCH,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            ) as usize;
            assert_ne!(base, 0);
            let placed = crate::inplace::place_part(&host.device, base as u64, K64 as u64)
                .unwrap_or_else(|e| panic!("place_part failed: {e:?}"));
            let bias = placed.bias;
            let shadow = std::sync::Arc::new(super::Shadow::placed(placed, base as u64, K64 as u64, true));
            let addr = base as u64 + 0x120;
            assert_eq!(shadow.offset(addr), 0x120 + bias);
            super::touch_window(&shadow, addr, addr + 1, 1);
            assert_eq!(shadow.unsized_asks.load(Ordering::Acquire), 1);
            assert!(shadow.asked[0].load(Ordering::Acquire) <= addr);
            assert!(shadow.asked[1].load(Ordering::Acquire) >= addr + 1);
            drop(shadow);

            // Also verify `with_found` populates the span cache for `!fine()` unsized asks
            // (`loose_span_ok`), hitting `FOUND` on the third offset without re-entering `LOOSE`.
            let q = base as u64 + 0x120;
            let first = super::with_found(q, 1, false, |s| {
                (s.offset(q), s.unsized_asks.load(Ordering::Acquire))
            });
            let second = super::with_found(q + 0x200, 1, false, |s| {
                (s.offset(q + 0x200), s.unsized_asks.load(Ordering::Acquire))
            });
            let third = super::with_found(q + 0x400, 1, false, |s| {
                (s.offset(q + 0x400), s.unsized_asks.load(Ordering::Acquire))
            });
            let off_q = first.expect("loose window created").0;
            assert_eq!(second.map(|(off, _)| off), Some(off_q + 0x200));
            assert_eq!(third.map(|(off, _)| off), Some(off_q + 0x400));
            if !super::fine() {
                assert_eq!(second.unwrap().1, third.unwrap().1);
            }

            for _ in 0..500 {
                if windows_sys::Win32::System::Memory::VirtualFree(
                    base as *mut _,
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                ) != 0
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        super::let_go_held();
    }

    #[test]
    fn loose_asked_span_and_unmapped_interval_helpers() {
        assert_eq!(super::asked_span(0x5_0000_0000, 4 << 20, u64::MAX, 0), (0x5_0000_0000, 0x5_0000_0001));
        assert_eq!(super::asked_span(0x5_0000_0000, 4 << 20, 0x5_0020_0000, 0x5_0030_0000), (0x5_0020_0000, 0x5_0030_0000));
        assert_eq!(super::asked_span(0x5_0000_0000, 4 << 20, 0x4_FFFF_0000, 0x5_0050_0000), (0x5_0000_0000, 0x5_0040_0000));

        let (pts1, n1) = super::sample_points(0x5_0000_0000, 0x5_0000_0001);
        assert_eq!(n1, 1);
        assert_eq!(pts1[0], 0x5_0000_0000);

        let (pts4, n4) = super::sample_points(0x5_0010_0000, 0x5_0040_0000);
        assert_eq!(n4, 4);
        assert_eq!(pts4[0], 0x5_0010_0000);
        assert_eq!(pts4[3], 0x5_003F_FFFF);
        assert!(pts4[1] > pts4[0] && pts4[2] > pts4[1] && pts4[3] > pts4[2]);

        let merged = [(0x5_0010_0000, 0x5_0020_0000), (0x5_0030_0000, 0x5_0040_0000)];
        assert!(super::span_covered_by_unmapped(0x5_0012_0000, 0x5_0018_0000, &merged));
        assert!(super::span_covered_by_unmapped(0x5_0010_0000, 0x5_0020_0000, &merged));
        assert!(!super::span_covered_by_unmapped(0x5_0015_0000, 0x5_0025_0000, &merged));
        assert!(!super::span_covered_by_unmapped(0x5_0000_0000, 0x5_0000_0001, &merged));
    }

    #[test]
    fn can_clamp_unsized_only_at_cell_end_or_hole() {
        use crate::inplace::Cover;
        assert!(super::can_clamp_unsized(0x5_0040_0000, 0x5_0040_0000, Cover::Scattered));
        assert!(super::can_clamp_unsized(0x5_0050_0000, 0x5_0040_0000, Cover::Scattered));
        assert!(super::can_clamp_unsized(0x5_0020_0000, 0x5_0040_0000, Cover::None));
        assert!(!super::can_clamp_unsized(0x5_0020_0000, 0x5_0040_0000, Cover::Scattered));
        assert!(!super::can_clamp_unsized(0x5_0020_0000, 0x5_0040_0000, Cover::Holes));
        assert!(!super::can_clamp_unsized(0x5_0020_0000, 0x5_0040_0000, Cover::Run(1, 0)));
    }

    #[test]
    fn op2_direct_vram_window_cap_respects_vram_ceiling_and_rollback() {
        const MIB: u64 = 1 << 20;
        // Hard BAR & VRAM ceiling invariants.
        assert_eq!(super::MAX_BAR_BYTES, 1024 * MIB);
        assert_eq!(super::MAX_WINDOW_VRAM_PERCENT, 86);
        // Disabled base cap stays disabled.
        assert_eq!(super::op2_window_card_most(0, true), 0);
        // Active Op-2 ban expands 1024 MiB base to 2048 MiB so Op-2 lands in Direct VRAM.
        assert_eq!(super::op2_window_card_most(1024 * MIB, true), 2048 * MIB);
        // Larger explicit base cap is preserved.
        assert_eq!(super::op2_window_card_most(3072 * MIB, true), 3072 * MIB);
        // Rollback (`VICTORY_PORT1_NO_OP2=0`) leaves base cap untouched.
        assert_eq!(super::op2_window_card_most(1024 * MIB, false), 1024 * MIB);
        // VRAM watermark ceiling stays strictly <= 86% (below pool.rs 87%/88-92).
        assert!(super::window_card_line_for(76, true, true, 90) <= 86);
        assert!(super::window_card_line_for(95, true, true, 95) <= 86);
        // `window_vram_fits` strictly enforces <= 86% of DXGI local VRAM budget.
        let budget = 15_000 * MIB;
        let cap_86 = (budget / 100) * 86;
        assert!(super::window_vram_fits(budget, cap_86 - MIB, MIB, 86));
        assert!(!super::window_vram_fits(budget, cap_86, 1, 86));
        // Even if caller passes a higher `line_pct` (e.g. 92%), clamped strictly to 86%.
        assert!(!super::window_vram_fits(budget, cap_86, 1, 92));
        // Lower `line_pct` (e.g. 80%) is honored.
        let cap_80 = (budget / 100) * 80;
        assert!(super::window_vram_fits(budget, cap_80 - MIB, MIB, 80));
        assert!(!super::window_vram_fits(budget, cap_80, 1, 80));
        // Overflow and unknown budget (0) handled safely.
        assert!(!super::window_vram_fits(budget, u64::MAX - 16, 64, 86));
        assert!(super::window_vram_fits(0, 10_000 * MIB, MIB, 86));
    }

    #[test]
    fn op2_hot_direct_refresh_threshold_coalesces_same_frame_and_triggers_once() {
        use std::sync::atomic::{AtomicU32, AtomicU64};
        let m = AtomicU64::new(0);
        let f = AtomicU32::new(0);
        // Zero moment ignored.
        assert!(!super::record_op2_direct_refresh(&m, &f, 0));
        // Multiple refreshes in frame 1 count as a single static upload.
        assert!(!super::record_op2_direct_refresh(&m, &f, 1));
        assert!(!super::record_op2_direct_refresh(&m, &f, 1));
        assert!(!super::record_op2_direct_refresh(&m, &f, 1));
        // Frames 2..5 stay below threshold (`OP2_HOT_REFRESH_FRAMES == 6`).
        for frame in 2..super::OP2_HOT_REFRESH_FRAMES as u64 {
            assert!(!super::record_op2_direct_refresh(&m, &f, frame));
        }
        // Frame 6 triggers promotion back to Port 1 exactly once.
        assert!(super::record_op2_direct_refresh(&m, &f, super::OP2_HOT_REFRESH_FRAMES as u64));
        assert!(!super::record_op2_direct_refresh(&m, &f, super::OP2_HOT_REFRESH_FRAMES as u64));
        assert!(!super::record_op2_direct_refresh(&m, &f, super::OP2_HOT_REFRESH_FRAMES as u64 + 1));
    }

    #[test]
    fn op2_hot_direct_promotion_retries_cleanly_after_temporary_saturation_or_eviction() {
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
        let m = AtomicU64::new(0);
        let f = AtomicU32::new(0);
        let demote = AtomicBool::new(false);
        let mut admit_calls = 0u32;

        // First 6 distinct frames: table temporarily full of <3s active slabs -> admit() returns false.
        for frame in 1..=super::OP2_HOT_REFRESH_FRAMES as u64 {
            assert!(!super::try_promote_op2_direct(&m, &f, &demote, frame, || {
                admit_calls += 1;
                false
            }));
        }
        assert_eq!(admit_calls, 1);
        assert!(!demote.load(Ordering::Acquire));
        assert_eq!(f.load(Ordering::Relaxed), 0, "counter resets instead of getting stuck at 6");

        // Next 5 frames back off without calling admit(); frame 12 re-evaluates and succeeds.
        for frame in (super::OP2_HOT_REFRESH_FRAMES as u64 + 1)..(super::OP2_HOT_REFRESH_FRAMES as u64 * 2) {
            assert!(!super::try_promote_op2_direct(&m, &f, &demote, frame, || {
                admit_calls += 1;
                true
            }));
        }
        assert_eq!(admit_calls, 1);
        assert!(super::try_promote_op2_direct(
            &m,
            &f,
            &demote,
            super::OP2_HOT_REFRESH_FRAMES as u64 * 2,
            || {
                admit_calls += 1;
                true
            }
        ));
        assert_eq!(admit_calls, 2);
        assert!(demote.load(Ordering::Acquire));

        // Once demote_to_port1 is set, further copies are a fast no-op until let_go_idle retires it.
        assert!(!super::try_promote_op2_direct(
            &m,
            &f,
            &demote,
            super::OP2_HOT_REFRESH_FRAMES as u64 * 2 + 1,
            || {
                admit_calls += 1;
                true
            }
        ));
        assert_eq!(admit_calls, 2);
    }

    #[test]
    fn rebar_slice_and_direct_shadows_never_cpu_read_wc_bar_and_gate_gpu_written_windows() {
        // Use an unmapped non-readable sentinel address for `data_ptr`: any CPU
        // read from WC BAR would immediately fault (hardware MMU proof!).
        let unmapped_wc_ptr = 0x0000_03dd_0000_0000usize as *mut u8;
        let start = 0x0000_0777_1000_0000u64;
        let len = 64u64 << 10;

        let slice_shadow = super::Shadow::unbacked_rebar(start, unmapped_wc_ptr, len, 1);
        assert!(slice_shadow.is_rebar_wc());
        assert!(slice_shadow.is_rebar_slice());
        assert!(!slice_shadow.is_rebar_direct());
        assert!(!slice_shadow.in_place());

        let before_guards = crate::rebar_arena::cpu_read_guards_hit();
        // Writing on a `rebar_slice` must NOT snapshot `data_ptr` or populate `before`/`pending`,
        // and MUST mark the window cell as GPU-written so future creation avoids `RebarSlabPool`.
        assert!(!super::is_rebar_gpu_written(start, len));
        slice_shadow.writing(start as usize, len as usize);
        assert!(super::is_rebar_gpu_written(start, len));
        assert!(!slice_shadow.writes_pending());

        // None of the copy-back / scan / merge / land paths may read `unmapped_wc_ptr`.
        let found = super::find_all(&[(slice_shadow.clone(), start as usize, (start + len) as usize)]);
        assert_eq!(found.len(), 1);
        assert!(found[0].is_empty());
        assert_eq!(slice_shadow.copy_back_with(start as usize, len as usize, None), 0);
        let (mut scratch_now, mut scratch_title) = (Vec::new(), Vec::new());
        assert_eq!(slice_shadow.relay_merge(0, 4096, &mut scratch_now, &mut scratch_title), 0);
        let mut notes = crate::land::Notes::default();
        assert_eq!(slice_shadow.land_back(0, 4096, &mut notes), 0);
        let mut runs_left = 16usize;
        assert!(!slice_shadow.stale_under_writes(start as usize, len as usize));
        assert!(!slice_shadow.merge_under_writes(start as usize, len as usize, &mut runs_left));
        assert!(
            crate::rebar_arena::cpu_read_guards_hit() > before_guards,
            "rebar_slice WC read guards must increment cpu_read_guards_hit"
        );

        // Slot-2 direct ReBAR (`rebar_direct = true`): `in_place() == true`, `is_rebar_wc() == true`,
        // and `shadow::exact` MUST refuse creating a duplicate `shared_buffer` shadow over Slot-2.
        let slot2_cpu = 0x0000_02aa_0000_0000u64;
        let slot2_size = 64u64 << 20;
        let slot2_gpu = 0x0000_0009_0000_0000u64;
        let direct_shadow = super::Shadow::unbacked_rebar(slot2_cpu, slot2_cpu as *mut u8, slot2_size, 0);
        assert!(direct_shadow.is_rebar_wc());
        assert!(direct_shadow.is_rebar_direct());
        assert!(direct_shadow.in_place());
        assert_eq!(direct_shadow.copy_back_with(slot2_cpu as usize, 4096, None), 0);
        assert_eq!(direct_shadow.land_back(0, 4096, &mut notes), 0);

        crate::rebar_arena::test_with_synthetic_direct_region(slot2_cpu, slot2_size, slot2_gpu, || {
            assert!(
                super::exact(slot2_cpu + 4096, 4096).is_none(),
                "shadow::exact must never allocate a shared_buffer shadow over Slot-2 ReBAR VA"
            );
        });

        // Verify invariants requested by Phase 2B remain strictly untouched.
        assert_eq!(super::MAX_BAR_BYTES, 1024 << 20);
        assert_eq!(super::MAX_WINDOW_VRAM_PERCENT, 86);
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers_read()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}
