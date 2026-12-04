//! Clamps of many executions in one pass: the arguments of every indirect
//! execution between two points where they may change are bounded together,
//! at the first of them.
//!
//! The executions that come after it are not known yet when the pass is
//! recorded, so it reads what to clamp from a table of jobs in upload
//! memory, which the CPU goes on filling while the list is recorded: the
//! pass is as wide as the table and its threads past the count do nothing.
//! An execution that asks for a record already in the table (the title's
//! tile classes) reads the same clamped one.
//!
//! What the records charge the list's budget is as for records clamped
//! alone, times the executions that read them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Clamp;
use crate::draw::{STAGE_DIRTY_COPY, STAGE_DIRTY_CS, STAGE_DIRTY_GFX, STAGE_INITED};
use crate::host::{HostList, transition};

/// The jobs of one pass.
pub(crate) const JOBS: u32 = 1024;
/// The bytes of its table in upload memory: the count, then the jobs.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// The bytes of a clamped record's place in the scratch buffer.
pub(crate) const SLOT: u32 = 32;
/// The source buffers a pass can read.
pub(crate) const SOURCES: usize = 4;
/// The most executions charged by one job: the most a record costs (2^26)
/// as often still fits 32 bits.
pub(crate) const TIMES: u32 = 31;
/// Threadgroup width of [`FAST_SOURCE`] (one RDNA2 Wave32 wave per group,
/// zero LDS, zero group sync barriers).
pub(crate) const FAST_THREADS: u32 = 32;

/// Lock-free, zero-LDS, zero-barrier batched clamp (`cs_5_1`) used by default
/// when `VICTORY_INDIRECT_BUDGET` is off.
///
/// Kept as a completely separate shader source (zero `groupshared` variables,
/// zero `GroupMemoryBarrierWithGroupSync()` calls) so the immediate
/// `if (id.x >= count) return;` early-out is 100% FXC `cs_5_1`-compliant while
/// eliminating all LDS, barrier, CAS-spinloop, and diagnostic atomic overhead.
pub(crate) const FAST_SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer dst_args : register(u0);
static const uint GROUPS = 1u << 20;
uint load1(uint source, uint at) {
    if (source == 0u) return src0.Load(at);
    if (source == 1u) return src1.Load(at);
    if (source == 2u) return src2.Load(at);
    return src3.Load(at);
}
uint3 load3(uint source, uint at) {
    if (source == 0u) return src0.Load3(at);
    if (source == 1u) return src1.Load3(at);
    if (source == 2u) return src2.Load3(at);
    return src3.Load3(at);
}
uint4 load4(uint source, uint at) {
    if (source == 0u) return src0.Load4(at);
    if (source == 1u) return src1.Load4(at);
    if (source == 2u) return src2.Load4(at);
    return src3.Load4(at);
}
[RootSignature(RS)]
[numthreads(32, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint count = jobs.Load(0);
    if (id.x >= count) {
        return;
    }
    uint4 job = jobs.Load4(16u + id.x * 16u);
    uint source = job.x & 3u;
    uint kind = (job.x >> 4) & 15u;
    if (kind > 2u) {
        // Mesh dispatches (kind=10): ONE_DIM turns (n,0,0) -> (n,1,1).
        uint3 g = load3(source, job.y);
        if (g.x > 65535u) {
            g = uint3(0u, 0u, 0u);
        }
        bool one = ONE_DIM && g.x > 0u;
        g.y = one ? 1u : min(g.y, 1u);
        g.z = one ? 1u : min(g.z, 1u);
        dst_args.Store3(job.z, g);
    } else if (kind == 2u) {
        uint3 g = load3(source, job.y);
        g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
        if ((g.y != 0u && g.x > GROUPS / g.y) || (g.z != 0u && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0u, 0u, 0u);
        }
        dst_args.Store3(job.z, g);
    } else {
        uint4 r = load4(source, job.y);
        if (r.x >= (1u << 23)) {
            r.x = 0u;
            r.y = 0u;
        }
        r.y = min(r.y, (1u << 26) / max(r.x, 1u));
        dst_args.Store4(job.z, r);
        if (kind == 1u) {
            dst_args.Store(job.z + 16u, load1(source, job.y + 16u));
        }
    }
}
"#;

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
// The count, 12 bytes of nothing, then per job: source (bits 0-1), kind
// (4-7), words (8-11) and the executions that read it (16-31); the
// record's offset in the source; its place in the scratch buffer; nothing.
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
uint load(uint source, uint at) {
    if (source == 0) return src0.Load(at);
    if (source == 1) return src1.Load(at);
    if (source == 2) return src2.Load(at);
    return src3.Load(at);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint record[5] = {0, 0, 0, 0, 0};
    uint cost = 0;
    uint asked = 0;
    uint kind = 0;
    uint words = 0;
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
    }
    // As the clamp of one execution (`super::SOURCE`) bounds them.
    if (active) {
        job = jobs.Load4(16 + id.x * 16);
        kind = (job.x >> 4) & 15;
        words = min((job.x >> 8) & 15, 5);
        for (uint w = 0; w < words; w++) {
            record[w] = load(job.x & 3, job.y + w * 4);
        }
        if (kind <= 1) {
            if (record[0] >= 1u << 23) {
                record[0] = 0;
                record[1] = 0;
            }
            record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
            cost = record[0] * record[1];
        } else if (kind == 2) {
            uint3 g = uint3(record[0], record[1], record[2]);
            g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
            if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
        } else {
            if (record[0] > 65535u) {
                record[0] = 0;
                record[1] = 0;
                record[2] = 0;
            }
            asked = record[0];
            // The counts after the first mean nothing (`super::one_dim`).
            bool one = ONE_DIM && record[0] > 0;
            record[1] = one ? 1u : min(record[1], 1u);
            record[2] = one ? 1u : min(record[2], 1u);
            cost = record[0] * record[1] * record[2] * 128u;
        }
        cost *= job.x >> 16;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min(64u, count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        uint refused = 0;
        uint biggest = 0;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                refused += 1 - fit;
                biggest = max(biggest, c);
            }
            fits[k] = fit;
        }
        // Diagnostics: the records that run empty for want of budget, and
        // the largest cost there was (small ones are not told).
        uint told;
        if (refused > 0) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && all_asked > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (!active) {
        return;
    }
    if (fits[gi] == 0) {
        record[0] = 0;
        record[1] = 0;
        if (kind > 1) {
            record[2] = 0;
        }
    }
    for (uint s = 0; s < words; s++) {
        dst_args.Store(job.z + s * 4, record[s]);
    }
}
"#;

/// The words of a record of `kind` (PC argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// A job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// The jobs of a pass as the CPU fills them ([`SOURCE`]), and where it
/// keeps which record is where.
#[derive(Default)]
pub(crate) struct Table {
    /// The table in upload memory ([`TABLE`] bytes).
    at: usize,
    /// The place of the first clamped record in the scratch buffer.
    base: u32,
    /// The host copies it can read, by number ([`crate::shadow::Shadow::id`];
    /// 0: none).
    sources: [u64; SOURCES],
    /// How many executions each job is charged for so far.
    times: Vec<u32>,
    /// The job of a record (source, offset, kind).
    known: std::collections::HashMap<(u32, u32, u32), u32>,
}

impl Table {
    /// A table at `at`, with no job yet.
    ///
    /// # Safety
    /// `at` is [`TABLE`] bytes of mapped upload memory, 4-byte aligned, that
    /// live until the list that reads them is recorded and is not run
    /// before.
    pub(crate) unsafe fn new(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        // SAFETY: the caller's.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table { at: at as usize, base, sources, ..Table::default() }
    }

    /// The place in the scratch buffer of the record of `kind` at `offset`
    /// of the host copy `id`, once the pass has run: a job of it is added if
    /// there is none. `None` if the pass cannot read that copy or has no
    /// room for another job.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let key = (source, offset, kind);
        let table = self.at as *mut u32;
        let place = |i: u32| u64::from(self.base + i * SLOT);
        if let Some(&i) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: the job's own word of the table ([`Table::new`]).
            unsafe { table.add(4 + 4 * i as usize).write_volatile(job(source, kind, self.times[i as usize])) };
            return Some(place(i));
        }
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        self.known.insert(key, i);
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(self.base + i * SLOT);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        Some(place(i))
    }
}

/// Records the pass over the table at `jobs` (a host address) into `dst`,
/// which is in state `before` and left in `INDIRECT_ARGUMENT`: after every
/// earlier shader write (the title's argument passes), before what reads
/// the clamped records.
/// `VICTORY_CLAMP_ENHANCED` (on unless `0`, where the card has them): the
/// batched clamp's barriers are enhanced ones scoped to compute work and
/// argument reads instead of state changes, which wait for every stage.
pub(crate) fn enhanced() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var_os("VICTORY_CLAMP_ENHANCED").is_some_and(|v| v == "0") {
            return false;
        }
        crate::host::enhanced_barriers()
    })
}

/// Whether per-list GPU work-budget tracking is enabled (`VICTORY_INDIRECT_BUDGET=1`).
/// Default off: uses the lock-free zero-LDS [`FAST_SOURCE`] pipeline and skips
/// `list.budget()` / `card_budget` zeroing and copyback barriers.
pub(crate) fn budget_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_BUDGET").is_some_and(|v| v == "1"))
}

/// Which indirect argument kinds require GPU clamping vs direct passthrough.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ClampMode {
    /// Clamp every indirect kind (`0, 1, 2, 10`).
    All,
    /// Direct passthrough for `kind=0,1,2` (Draw, Indexed, Dispatch); clamp
    /// only `kind=10` (Mesh, which needs `ONE_DIM` `(n,0,0) -> (n,1,1)`).
    MeshOnly,
}

/// Parses `VICTORY_INDIRECT_CLAMP` (`all` | `mesh_only`; defaults to `MeshOnly`
/// on AMD GPUs where `widest == 1<<20` and `All` otherwise).
pub(crate) fn parse_clamp_mode(raw: Option<&str>, is_amd: bool) -> ClampMode {
    match raw.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("all") || v == "1" => ClampMode::All,
        Some(v) if v.eq_ignore_ascii_case("mesh_only") || v.eq_ignore_ascii_case("mesh") => {
            ClampMode::MeshOnly
        }
        _ if is_amd => ClampMode::MeshOnly,
        _ => ClampMode::All,
    }
}

/// Active indirect clamping mode (`VICTORY_INDIRECT_CLAMP`).
pub(crate) fn clamp_mode() -> ClampMode {
    static MODE: OnceLock<ClampMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_INDIRECT_CLAMP").ok();
        let is_amd = super::host().is_some_and(|h| super::amd(&h.device));
        parse_clamp_mode(raw.as_deref(), is_amd)
    })
}

static PIPELINE_SKIPPED: AtomicBool = AtomicBool::new(false);

fn env_skip_pipelines_set() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("VICTORY_SKIP_PIPELINES").is_some_and(|v| !v.is_empty()))
}

/// Arms automatic clamp fallback globally once any pipeline skip (`is_skipped`)
/// fires, ensuring indirect records written by skipped passes are always clamped.
pub(crate) fn note_pipeline_skipped() {
    PIPELINE_SKIPPED.store(true, Ordering::Relaxed);
}

/// Whether a global pipeline skip (`VICTORY_SKIP_PIPELINES` or runtime
/// [`note_pipeline_skipped`]) is active.
pub(crate) fn any_pipeline_skipped() -> bool {
    env_skip_pipelines_set() || PIPELINE_SKIPPED.load(Ordering::Relaxed)
}

/// Pure predicate deciding whether a single-record indirect execution without a
/// count buffer may bypass the clamp compute dispatch.
pub(crate) fn can_passthrough(
    kind: u32,
    mode: ClampMode,
    budget: bool,
    list_skipped: bool,
    global_skipped: bool,
    offset: u64,
) -> bool {
    matches!(kind, 0 | 1 | 2)
        && mode == ClampMode::MeshOnly
        && !budget
        && !list_skipped
        && !global_skipped
        && offset.is_multiple_of(4)
}

/// Whether an indirect execution of `kind` at `offset` (single record, no count
/// buffer) may execute directly from the title's shadow buffer without a clamp
/// compute dispatch. Automatically falls back to clamping whenever `kind == 10`
/// (Mesh), `VICTORY_INDIRECT_CLAMP=all`, `VICTORY_INDIRECT_BUDGET=1`, or any
/// skip (`list_skipped` / `is_skipped`) is active.
pub(crate) fn passthrough_allowed(kind: u32, list_skipped: bool, offset: u64) -> bool {
    can_passthrough(
        kind,
        clamp_mode(),
        budget_enabled(),
        list_skipped,
        any_pipeline_skipped(),
        offset,
    )
}

/// The lock-free, zero-LDS batched clamp pipeline ([`FAST_SOURCE`]).
fn fast_clamp() -> Option<&'static Clamp> {
    static CLAMP: OnceLock<Option<Clamp>> = OnceLock::new();
    CLAMP
        .get_or_init(|| {
            let made = super::host()
                .ok_or_else(windows::core::Error::empty)
                .and_then(|h| super::make_from(&h.device, FAST_SOURCE));
            match made {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "no fast batched argument clamp: falling back to budgeted clamp"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Maps dirty buffer-writer stage bits (`crate::draw::STAGE_DIRTY_*`) to minimal
/// RX 6800-compliant Enhanced Barrier `(SyncBefore, AccessBefore)`.
///
/// Obeys all RX 6800 Enhanced Barrier rules:
/// - Never ORs `D3D12_BARRIER_SYNC_ALL` with other sync bits.
/// - Never puts `D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE` in `AccessBefore`.
/// - Every non-`ALL` sync bit has a compatible access bit.
/// - Fail-closed when `stage_dirty == 0` (uninitialized state): returns
///   `(ALL_SHADING | COPY, COMMON)`. Returns `None` only when `STAGE_INITED`
///   is set and all writer dirty bits (`CS | GFX | COPY`) are clear.
pub(crate) fn pre_sync_access(
    stage_dirty: u8,
) -> Option<(D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS)> {
    let cs = (stage_dirty & STAGE_DIRTY_CS) != 0;
    let gfx = (stage_dirty & STAGE_DIRTY_GFX) != 0;
    let copy = (stage_dirty & STAGE_DIRTY_COPY) != 0;
    if (stage_dirty & STAGE_INITED) == 0 && !cs && !gfx && !copy {
        return Some((
            D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COMMON,
        ));
    }
    match (cs, gfx, copy) {
        (false, false, false) => None,
        (true, false, false) => Some((
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        )),
        (_, true, false) => Some((
            D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        )),
        (false, false, true) => Some((
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_DEST,
        )),
        (true, false, true) => Some((
            D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COMMON,
        )),
        (_, true, true) => Some((
            D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COMMON,
        )),
    }
}

/// Records a stage-scoped pre-`ExecuteIndirect` barrier on `args_buf` for
/// direct passthrough (`kind=0,1,2`), leaving `args_buf` in `COMMON` (implicit
/// promotion to `INDIRECT_ARGUMENT`). No-op when `wait` is false or no writer
/// stage is dirty.
pub(crate) fn record_passthrough_barrier(
    l: &ID3D12GraphicsCommandList,
    args_buf: &ID3D12Resource,
    wait: bool,
    stage_dirty: u8,
) {
    if !wait {
        return;
    }
    let list7 = enhanced().then(|| l.cast::<ID3D12GraphicsCommandList7>().ok()).flatten();
    // SAFETY: an open command list and a live buffer resource.
    unsafe {
        if let Some(l7) = &list7 {
            let Some((sync_before, access_before)) = pre_sync_access(stage_dirty) else {
                return;
            };
            let barrier = [D3D12_BUFFER_BARRIER {
                SyncBefore: sync_before,
                SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                AccessBefore: access_before,
                AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                // SAFETY: borrowed pointer; never dropped (ManuallyDrop).
                pResource: std::mem::transmute_copy(args_buf),
                Offset: 0,
                Size: u64::MAX,
            }];
            l7.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barrier.as_ptr() },
            }]);
        } else {
            crate::host::uav_barriers_for(l, &[args_buf]);
        }
    }
}

/// Records the lock-free, zero-LDS batched clamp pass ([`FAST_SOURCE`]) over
/// `jobs` into `dst`, without touching any per-list budget UAV.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_fast(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    sources: [u64; SOURCES],
    uav_targets: &[&ID3D12Resource],
    jobs: u64,
    wait: bool,
    stage_dirty: u8,
) {
    let list7 = enhanced().then(|| l.cast::<ID3D12GraphicsCommandList7>().ok()).flatten();
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    unsafe {
        if let Some(l7) = &list7 {
            if wait && !uav_targets.is_empty() {
                if let Some((sync_before, access_before)) = pre_sync_access(stage_dirty) {
                    let mut seen: Vec<*mut std::ffi::c_void> = Vec::with_capacity(uav_targets.len());
                    let mut barriers: Vec<D3D12_BUFFER_BARRIER> =
                        Vec::with_capacity(uav_targets.len());
                    for &res in uav_targets {
                        let raw = res.as_raw();
                        if seen.contains(&raw) {
                            continue;
                        }
                        seen.push(raw);
                        barriers.push(D3D12_BUFFER_BARRIER {
                            SyncBefore: sync_before,
                            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            AccessBefore: access_before,
                            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                            // SAFETY: borrowed pointer; never dropped (ManuallyDrop).
                            pResource: std::mem::transmute_copy(res),
                            Offset: 0,
                            Size: u64::MAX,
                        });
                    }
                    if !barriers.is_empty() {
                        l7.Barrier(&[D3D12_BARRIER_GROUP {
                            Type: D3D12_BARRIER_TYPE_BUFFER,
                            NumBarriers: barriers.len() as u32,
                            Anonymous: D3D12_BARRIER_GROUP_0 {
                                pBufferBarriers: barriers.as_ptr(),
                            },
                        }]);
                    }
                }
            }
            let _ = before;
        } else {
            if wait {
                crate::host::uav_barriers_for(l, uav_targets);
            }
            l.ResourceBarrier(&[transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.Dispatch(JOBS.div_ceil(FAST_THREADS), 1, 1);
        if let Some(l7) = &list7 {
            let records = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                // SAFETY: borrowed pointer; never dropped (ManuallyDrop).
                pResource: std::mem::transmute_copy(dst),
                Offset: 0,
                Size: u64::MAX,
            }];
            l7.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: records.as_ptr() },
            }]);
        } else {
            let after = transition(
                dst,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            );
            l.ResourceBarrier(&[after]);
        }
    }
}

/// Opens a batched clamp pass in `list`. Uses the lock-free zero-LDS
/// [`FAST_SOURCE`] pipeline and stage-scoped pre-clamp barriers by default
/// (skipping `list.budget()` so `zero_card_budget`/`card_budget_out` never
/// fire), falling back to [`super::open_batch`] when `VICTORY_INDIRECT_BUDGET=1`
/// or if [`FAST_SOURCE`] failed to compile.
pub(crate) fn open_batch_staged(
    list: &HostList,
    source: (u64, &ID3D12Resource),
    recent: &[(u64, ID3D12Resource)],
    wait: bool,
    stage_dirty: u8,
) -> Option<(Table, ID3D12Resource)> {
    if budget_enabled() {
        return super::open_batch(list, source, recent, wait);
    }
    let Some(c) = fast_clamp() else {
        return super::open_batch(list, source, recent, wait);
    };
    #[cfg(feature = "diagnostics")]
    list.note_op(|| "ours clamp-batch-fast".into());
    let (jobs, at) = list.scratch(TABLE)?;
    let (dst, base, before) = list.batch_place()?;
    let gpu = |b: &ID3D12Resource| {
        // SAFETY: a live buffer.
        Some(unsafe { b.GetGPUVirtualAddress() }).filter(|at| at.is_multiple_of(4))
    };
    let mut ids = [0u64; SOURCES];
    let mut sources = [gpu(source.1)?; SOURCES];
    let mut uav_targets: [&ID3D12Resource; SOURCES] = [source.1; SOURCES];
    let mut n_targets = 1usize;
    ids[0] = source.0;
    let others = recent.iter().filter(|r| r.0 != source.0).take(SOURCES - 1);
    for (i, (id, buffer)) in others.enumerate() {
        if let Some(at) = gpu(buffer) {
            list.keep(buffer);
            uav_targets[n_targets] = buffer;
            n_targets += 1;
            (ids[i + 1], sources[i + 1]) = (*id, at);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    record_fast(
        c,
        &list.list,
        (&dst, before),
        sources,
        &uav_targets[..n_targets],
        jobs,
        wait,
        stage_dirty,
    );
    // SAFETY: the list's own upload memory of `TABLE` bytes, 256-byte aligned,
    // valid until the list is reset.
    Some((unsafe { Table::new(at, base, ids) }, dst))
}

pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    uav_targets: &[&ID3D12Resource],
    jobs: u64,
    wait: bool,
) {
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    let list7 = enhanced().then(|| l.cast::<ID3D12GraphicsCommandList7>().ok()).flatten();
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    unsafe {
        if let Some(l7) = &list7 {
            // Each batch clamps into its own slots of the scratch buffer: no
            // earlier execution reads where this one writes, so only the
            // title's writes are waited for (and not after its own wait).
            if wait {
                crate::host::uav_to_compute_barriers(l, uav_targets);
            }
            let _ = (l7, before);
        } else {
            if wait {
                crate::host::uav_barriers_for(l, uav_targets);
            }
            l.ResourceBarrier(&[transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
        // Nothing else the pass writes is read before the next full wait
        // (the budget, by the next pass): only the records have to be there.
        // An enhanced barrier waits for compute work only: draws already
        // sent keep running (a state change waits for every stage on AMD).
        if let Some(l7) = &list7 {
            let records = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                pResource: std::mem::ManuallyDrop::new(Some(dst.clone())),
                Offset: 0,
                Size: u64::MAX,
            }];
            l7.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: records.as_ptr() },
            }]);
            drop(std::mem::ManuallyDrop::into_inner(records.into_iter().next().unwrap().pResource));
        } else {
            l.ResourceBarrier(&[after]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::STAGE_ALL_DIRTY;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter,
        IDXGIAdapter1, IDXGIFactory4,
    };
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, s};

    #[test]
    fn fast_source_has_no_lds_or_group_sync() {
        assert!(!FAST_SOURCE.contains("groupshared"), "FAST_SOURCE must use zero LDS");
        assert!(
            !FAST_SOURCE.contains("GroupMemoryBarrierWithGroupSync"),
            "FAST_SOURCE must contain zero group sync barriers"
        );
        assert!(!FAST_SOURCE.contains("Interlocked"), "FAST_SOURCE must be lock-free");
        assert!(!FAST_SOURCE.contains("budget"), "FAST_SOURCE must not touch budget UAV");
        assert!(
            FAST_SOURCE.contains("if (id.x >= count)"),
            "FAST_SOURCE must early-out idle lanes immediately"
        );
        assert!(
            FAST_SOURCE.contains("[numthreads(32, 1, 1)]"),
            "FAST_SOURCE must target Wave32 threadgroups"
        );
        // FXC cs_5_1 rule on the budgeted SOURCE: no `return;` before the last barrier.
        let last_sync = SOURCE
            .rfind("GroupMemoryBarrierWithGroupSync")
            .expect("SOURCE must keep group syncs");
        let before_sync = &SOURCE[..last_sync];
        let main_start = before_sync.find("void main").expect("SOURCE must have main");
        assert!(
            !before_sync[main_start..].contains("return;"),
            "SOURCE must never early-return before GroupMemoryBarrierWithGroupSync"
        );
    }

    #[test]
    fn passthrough_policy_and_skip_auto_fallback() {
        assert_eq!(parse_clamp_mode(None, true), ClampMode::MeshOnly);
        assert_eq!(parse_clamp_mode(None, false), ClampMode::All);
        assert_eq!(parse_clamp_mode(Some("all"), true), ClampMode::All);
        assert_eq!(parse_clamp_mode(Some("ALL"), true), ClampMode::All);
        assert_eq!(parse_clamp_mode(Some("1"), true), ClampMode::All);
        assert_eq!(parse_clamp_mode(Some("mesh_only"), false), ClampMode::MeshOnly);
        assert_eq!(parse_clamp_mode(Some("MESH"), false), ClampMode::MeshOnly);

        for kind in [0u32, 1, 2] {
            assert!(can_passthrough(kind, ClampMode::MeshOnly, false, false, false, 0));
            assert!(can_passthrough(kind, ClampMode::MeshOnly, false, false, false, 64));
            // Auto-fallback on per-list or global skip.
            assert!(!can_passthrough(kind, ClampMode::MeshOnly, false, true, false, 0));
            assert!(!can_passthrough(kind, ClampMode::MeshOnly, false, false, true, 0));
            // Disabled when budget tracking or ClampMode::All is active, or unaligned offset.
            assert!(!can_passthrough(kind, ClampMode::MeshOnly, true, false, false, 0));
            assert!(!can_passthrough(kind, ClampMode::All, false, false, false, 0));
            assert!(!can_passthrough(kind, ClampMode::MeshOnly, false, false, false, 2));
        }
        // Mesh (kind=10) ALWAYS requires clamping (ONE_DIM conversion).
        assert!(!can_passthrough(10, ClampMode::MeshOnly, false, false, false, 0));
        assert!(!can_passthrough(99, ClampMode::MeshOnly, false, false, false, 0));
    }

    #[test]
    fn pre_sync_access_obeys_rx6800_enhanced_barrier_rules() {
        // Uninitialized (0) is fail-closed.
        assert_eq!(
            pre_sync_access(0),
            Some((
                D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COMMON,
            ))
        );
        // Initialized and clean -> no barrier needed.
        assert_eq!(pre_sync_access(STAGE_INITED), None);
        // Compute-only dirty -> COMPUTE_SHADING only (does not drain GFX).
        assert_eq!(
            pre_sync_access(STAGE_INITED | STAGE_DIRTY_CS),
            Some((
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            ))
        );
        // Copy-only dirty -> COPY + COPY_DEST.
        assert_eq!(
            pre_sync_access(STAGE_INITED | STAGE_DIRTY_COPY),
            Some((D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST))
        );
        // All dirty -> ALL_SHADING | COPY + COMMON.
        assert_eq!(
            pre_sync_access(STAGE_ALL_DIRTY),
            Some((
                D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COMMON,
            ))
        );
        // Exhaustive RX 6800 Enhanced Barrier legality check over all 64 stage bitmasks.
        for bits in 0..=63u8 {
            if let Some((sync, access)) = pre_sync_access(bits) {
                assert_eq!(
                    sync.0 & D3D12_BARRIER_SYNC_ALL.0,
                    0,
                    "SYNC_ALL must never be ORed/used for bits={bits:#x}"
                );
                assert_eq!(
                    access.0 & D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0,
                    0,
                    "DEPTH_STENCIL_WRITE must never appear in AccessBefore for bits={bits:#x}"
                );
            }
        }
    }

    #[test]
    fn warp_fast_clamp_compiles_and_matches_general_source() {
        // 1. Direct FXC cs_5_1 compilation verification for both WIDEST / ONE_DIM variants.
        for (widest, one_dim) in [(65_535u32, 0u32), (1u32 << 20, 1u32)] {
            let hlsl = format!(
                "#define WIDEST {widest}u\n#define REST 1\n#define ONE_DIM {one_dim}\n{FAST_SOURCE}"
            );
            let mut code: Option<ID3DBlob> = None;
            let mut errs: Option<ID3DBlob> = None;
            // SAFETY: strings live through D3DCompile.
            let res = unsafe {
                D3DCompile(
                    hlsl.as_ptr().cast(),
                    hlsl.len(),
                    s!("clamp_fast"),
                    None,
                    None,
                    s!("main"),
                    s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    Some(&mut errs),
                )
            };
            if let Err(e) = res {
                let msg = errs
                    .map(|b| unsafe {
                        String::from_utf8_lossy(std::slice::from_raw_parts(
                            b.GetBufferPointer().cast::<u8>(),
                            b.GetBufferSize(),
                        ))
                        .into_owned()
                    })
                    .unwrap_or_default();
                panic!("FAST_SOURCE FXC cs_5_1 compile failed (WIDEST={widest}, ONE_DIM={one_dim}): {e} {msg}");
            }
            assert!(code.is_some(), "FXC must produce bytecode for FAST_SOURCE");
        }

        // 2. WARP GPU execution parity against general `SOURCE` across all 4 kinds & edge cases.
        let _turn = super::super::tests::warp_turn();
        // SAFETY: standard WARP D3D12 device setup matching `indirect::tests::WarpHarness`.
        let (device, queue, allocator, list, fence, event): (
            ID3D12Device,
            ID3D12CommandQueue,
            ID3D12CommandAllocator,
            ID3D12GraphicsCommandList,
            ID3D12Fence,
            HANDLE,
        ) = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            let Ok(adapter): windows::core::Result<IDXGIAdapter> = factory.EnumWarpAdapter() else {
                return;
            };
            let Ok(desc) = adapter.cast::<IDXGIAdapter1>().and_then(|a| a.GetDesc1()) else {
                return;
            };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0 {
                return;
            }
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev).is_err() {
                return;
            }
            let Some(device) = dev else { return };
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            (device, queue, allocator, list, fence, event)
        };

        let general = super::super::make_from(&device, SOURCE)
            .expect("general batch::SOURCE must compile on WARP");
        let fast = super::super::make_from(&device, FAST_SOURCE)
            .expect("lock-free batch::FAST_SOURCE must compile on WARP");

        let make_shared = |size: u64| -> (ID3D12Resource, *mut u8, u64) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(4),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain mapped L0 buffer creation on WARP.
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
                let buffer = buffer.unwrap();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                let gpu = buffer.GetGPUVirtualAddress();
                (buffer, data.cast(), gpu)
            }
        };
        let make_uav = |size: u64| -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(64 << 10),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain default-heap UAV buffer creation on WARP.
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        };

        let mut submitted = 0u64;
        let mut submit_and_wait = || {
            submitted += 1;
            // SAFETY: closing, executing, fencing, and resetting test command list.
            unsafe {
                list.Close().unwrap();
                let cmd: ID3D12CommandList = list.cast().unwrap();
                queue.ExecuteCommandLists(&[Some(cmd)]);
                queue.Signal(&fence, submitted).unwrap();
                fence.SetEventOnCompletion(submitted, event).unwrap();
                WaitForSingleObject(event, INFINITE);
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
            }
        };

        let cases: &[(u32, [u32; 5])] = &[
            // kind=0 DRAW
            (0, [0, 0, 11, 22, 0]),
            (0, [0, u32::MAX, 11, 22, 0]),
            (0, [3, 1, 7, 9, 0]),
            (0, [1000, 1 << 20, 77, 0xABCD, 0]),
            (0, [(1 << 23) - 1, 100, 5, 6, 0]),
            (0, [1 << 23, 5, 77, 88, 0]),
            (0, [u32::MAX, u32::MAX, 1, 2, 0]),
            // kind=1 INDEXED (5 words)
            (1, [0, 1, 3, 4, 0x5555]),
            (1, [300, 10, 1, 2, 0x1234]),
            (1, [1000, 1 << 20, 9, 8, 0xBEEF]),
            (1, [1 << 23, 2, 7, 6, 0xCAFE]),
            // kind=2 DISPATCH
            (2, [0, 0, 0, 0, 0]),
            (2, [1, 1, 1, 0, 0]),
            (2, [65_535, 1, 1, 0, 0]),
            (2, [65_536, 1, 1, 0, 0]),
            (2, [1 << 20, 1, 1, 0, 0]),
            (2, [1024, 1025, 1, 0, 0]),
            (2, [1024, 1024, 2, 0, 0]),
            (2, [u32::MAX, 1, 1, 0, 0]),
            // kind=10 MESH (ONE_DIM (n,0,0) -> (n,1,1), >65535 -> (0,0,0))
            (10, [0, 0, 0, 0, 0]),
            (10, [0, 5, 7, 0, 0]),
            (10, [1, 0, 0, 0, 0]),
            (10, [338, 0, 0, 0, 0]),
            (10, [1134, 0, 0, 0, 0]),
            (10, [65_535, 0, 0, 0, 0]),
            (10, [65_536, 1, 1, 0, 0]),
            (10, [u32::MAX, u32::MAX, u32::MAX, 0, 0]),
        ];

        let (src0, src0_ptr, src0_gpu) = make_shared(64 << 10);
        let (src1, src1_ptr, src1_gpu) = make_shared(64 << 10);
        for (i, &(_, rec)) in cases.iter().enumerate() {
            for (w, word) in rec.into_iter().enumerate() {
                // SAFETY: inside 64 KiB mapped buffers.
                unsafe {
                    src0_ptr.cast::<u32>().add(i * 8 + w).write_volatile(word);
                    src1_ptr.cast::<u32>().add(i * 8 + w).write_volatile(word);
                }
            }
        }
        let (budget, budget_ptr, budget_gpu) = make_shared(256);
        let (back, back_ptr, _) = make_shared(64 << 10);
        let (_table, table_ptr, table_gpu) = make_shared(TABLE);
        let dst = make_uav(64 << 10);

        // Single-record bit-exact parity for every edge case across both source slots.
        for (i, &(kind, rec)) in cases.iter().enumerate() {
            let off = i as u64 * 32;
            let nwords = words(kind).unwrap() as usize;
            let copy_len = (nwords * 4) as u64;
            let src_id = 1 + (i as u64 % 2);
            let mut results: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
            for use_fast in [false, true] {
                // SAFETY: mapped buffers; GPU is idle between submits.
                unsafe { std::ptr::write_bytes(budget_ptr, 0, 256) };
                if use_fast {
                    record_fast(
                        &fast,
                        &list,
                        (&dst, D3D12_RESOURCE_STATE_COMMON),
                        [src0_gpu, src1_gpu, src0_gpu, src0_gpu],
                        &[&src0, &src1],
                        table_gpu,
                        true,
                        STAGE_INITED | STAGE_DIRTY_CS,
                    );
                } else {
                    record(
                        &general,
                        &list,
                        (&dst, D3D12_RESOURCE_STATE_COMMON),
                        budget_gpu,
                        [src0_gpu, src1_gpu, src0_gpu, src0_gpu],
                        &[&src0, &src1, &budget],
                        table_gpu,
                        true,
                    );
                }
                // SAFETY: mapped table; list has not executed yet.
                let mut table = unsafe { Table::new(table_ptr, 0, [1, 2, 0, 0]) };
                assert_eq!(table.place(src_id, off, kind), Some(0));
                // SAFETY: open list; copy clamped output back.
                unsafe {
                    list.ResourceBarrier(&[transition(
                        &dst,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.CopyBufferRegion(&back, 0, &dst, 0, copy_len);
                    list.ResourceBarrier(&[transition(
                        &dst,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    )]);
                }
                submit_and_wait();
                results[usize::from(use_fast)] = (0..nwords)
                    .map(|w| unsafe { back_ptr.cast::<u32>().add(w).read_volatile() })
                    .collect();
            }
            assert_eq!(
                results[0], results[1],
                "FAST_SOURCE diverged from SOURCE on case {i} (kind={kind}, in={rec:?})"
            );
        }

        // Multi-group batch (70 MESH jobs across >2 Wave32 groups) + early-out guard past `count`.
        const MULTI: usize = 70;
        let (sentinel, sentinel_ptr, _) = make_shared(64);
        // SAFETY: mapped 64B buffer.
        unsafe {
            for w in 0..4 {
                sentinel_ptr.cast::<u32>().add(w).write_volatile(0xDEAD_BEEF);
            }
            for i in 0..MULTI {
                let gx = match i % 5 {
                    0 => 0u32,
                    1 => 1,
                    2 => 338 + i as u32,
                    3 => 65_535,
                    _ => 65_536 + i as u32,
                };
                src0_ptr.cast::<u32>().add(i * 8).write_volatile(gx);
                src0_ptr.cast::<u32>().add(i * 8 + 1).write_volatile(0);
                src0_ptr.cast::<u32>().add(i * 8 + 2).write_volatile(0);
            }
        }
        // Plant sentinel at slot MULTI in `dst` so any out-of-bounds write past `count` is caught.
        // SAFETY: open list and live buffers.
        unsafe {
            list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.CopyBufferRegion(&dst, MULTI as u64 * u64::from(SLOT), &sentinel, 0, 16);
            list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        submit_and_wait();

        record_fast(
            &fast,
            &list,
            (&dst, D3D12_RESOURCE_STATE_COMMON),
            [src0_gpu; SOURCES],
            &[&src0],
            table_gpu,
            true,
            STAGE_INITED | STAGE_DIRTY_CS,
        );
        // SAFETY: mapped table; list has not run yet.
        let mut table = unsafe { Table::new(table_ptr, 0, [1, 0, 0, 0]) };
        for i in 0..MULTI {
            assert_eq!(table.place(1, i as u64 * 32, 10), Some(i as u64 * u64::from(SLOT)));
        }
        // Also verify passthrough barriers record & execute cleanly on WARP.
        record_passthrough_barrier(&list, &src0, true, STAGE_INITED | STAGE_DIRTY_CS);
        record_passthrough_barrier(&list, &src0, true, STAGE_ALL_DIRTY);
        record_passthrough_barrier(&list, &src0, false, STAGE_ALL_DIRTY);
        // SAFETY: copy all MULTI + 1 slots back.
        unsafe {
            list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&back, 0, &dst, 0, (MULTI as u64 + 1) * u64::from(SLOT));
            list.ResourceBarrier(&[transition(
                &dst,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        submit_and_wait();
        let one_dim = super::super::one_dim() != 0;
        for i in 0..MULTI {
            // SAFETY: mapped readback buffer.
            let out = unsafe {
                let p = back_ptr.cast::<u32>().add(i * (SLOT as usize / 4));
                [p.read_volatile(), p.add(1).read_volatile(), p.add(2).read_volatile()]
            };
            let gx = match i % 5 {
                0 => 0u32,
                1 => 1,
                2 => 338 + i as u32,
                3 => 65_535,
                _ => 65_536 + i as u32,
            };
            let expected = if gx == 0 || gx > 65_535 {
                [0, 0, 0]
            } else if one_dim {
                [gx, 1, 1]
            } else {
                [gx, 0, 0]
            };
            assert_eq!(out, expected, "multi-group MESH slot {i} (gx={gx})");
        }
        // Slot `MULTI` must remain untouched sentinel (early-out past `count` worked).
        for w in 0..4 {
            let word = unsafe {
                back_ptr
                    .cast::<u32>()
                    .add(MULTI * (SLOT as usize / 4) + w)
                    .read_volatile()
            };
            assert_eq!(word, 0xDEAD_BEEF, "idle thread overwrote slot past count at word {w}");
        }
    }
}
