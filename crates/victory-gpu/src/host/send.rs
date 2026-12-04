//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    last_used_ms: u64,
    on_card: bool,
}

impl Drop for Memory {
    fn drop(&mut self) {
        if self.on_card {
            crate::shadow::release_send_bar(self.size);
        }
    }
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

fn send_spare_trim_enabled(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| v.trim() != "0")
}

fn spare_trim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| send_spare_trim_enabled(std::env::var("VICTORY_SEND_SPARE_TRIM").ok().as_deref()))
}

fn send_spare_limit(on_card: bool, critical: bool, pressured: bool, limited_ram: bool, trim_on: bool) -> u64 {
    if !trim_on {
        return if on_card { 256 << 20 } else { 768 << 20 };
    }
    if critical {
        0
    } else if pressured {
        if on_card { 64 << 20 } else { 48 << 20 }
    } else if limited_ram {
        if on_card { 128 << 20 } else { 96 << 20 }
    } else if on_card {
        128 << 20
    } else {
        192 << 20
    }
}

fn send_alloc_size(size: u64) -> u64 {
    const MIN: u64 = 1 << 20;
    const POWER_OF_TWO_CAP: u64 = 16 << 20;
    const STEP: u64 = 8 << 20;
    if size <= POWER_OF_TWO_CAP {
        size.max(MIN).next_power_of_two()
    } else {
        size.next_multiple_of(STEP)
    }
}

/// Removes stale entries first (largest-first down to `stale_floor`), then removes
/// remaining largest entries until total bytes fit within `limit`, returning removed
/// items so callers drop D3D12 allocations outside locks.
fn trim_spare_items<T>(
    spare: &mut Vec<T>,
    size_of: impl Fn(&T) -> u64,
    last_used_of: impl Fn(&T) -> u64,
    now: u64,
    idle_ms: Option<u64>,
    stale_floor: u64,
    limit: u64,
) -> Vec<T> {
    let is_stale = |item: &T| idle_ms.is_some_and(|ms| now.saturating_sub(last_used_of(item)) >= ms);
    spare.sort_by_key(|item| std::cmp::Reverse((is_stale(item), size_of(item))));
    let mut total: u64 = spare.iter().map(&size_of).sum();
    let mut freed = Vec::new();
    if idle_ms.is_some() {
        while total > stale_floor && spare.first().is_some_and(&is_stale) {
            let item = spare.remove(0);
            total = total.saturating_sub(size_of(&item));
            freed.push(item);
        }
    }
    spare.sort_by_key(|item| std::cmp::Reverse(size_of(item)));
    while total > limit && !spare.is_empty() {
        let item = spare.remove(0);
        total = total.saturating_sub(size_of(&item));
        freed.push(item);
    }
    freed
}

/// At most this much is kept. `VICTORY_SEND_SPARE_MB` overrides it (`0`: none
/// kept; `auto` or unset uses `send_spare_limit`).
fn kept() -> u64 {
    static ASKED: OnceLock<Option<u64>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| crate::residency::env_override_u64("VICTORY_SEND_SPARE_MB"));
    let base = match asked {
        Some(mb) => mb.saturating_mul(1 << 20),
        None => send_spare_limit(
            on_card(),
            crate::residency::critical_commit(),
            crate::residency::pressured(),
            crate::residency::limited_host_ram(),
            spare_trim_on(),
        ),
    };
    if crate::residency::critical_commit() {
        0
    } else if crate::residency::pressured() {
        base.min(64 << 20)
    } else {
        base
    }
}

/// [`kept`] for a limit asked in MiB and [`on_card`].
#[cfg(test)]
fn kept_for(asked_mb: Option<u64>, card: bool) -> u64 {
    match asked_mb {
        Some(mb) => mb.saturating_mul(1 << 20),
        None if card => 256 << 20,
        None => 768 << 20,
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

static ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIRECT_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn memory(host: &Host, size: u64) -> Option<Memory> {
    let now = now_ms();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            let mut m = spare.swap_remove(i);
            m.last_used_ms = now;
            return Some(m);
        }
    }
    let size = send_alloc_size(size);
    let mut allocated_on_card = false;
    let mapped = if on_card() && crate::shadow::try_reserve_send_bar(size) {
        match host.mapped_card_buffer(size, false) {
            Some(made) => {
                allocated_on_card = true;
                Some(made)
            }
            None => {
                crate::shadow::release_send_bar(size);
                None
            }
        }
    } else {
        None
    };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
        last_used_ms: now,
        on_card: allocated_on_card,
    })
}

/// Returns `memory` to `SPARE` immediately for reuse, returning any over-budget
/// buffers so the caller (`relay_land` -> `late_helper`) can drop D3D12 resources
/// off the hot landing thread.
pub(super) fn give_back_deferred(mut memory: Memory) -> Vec<Memory> {
    let now = now_ms();
    memory.last_used_ms = now;
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    trim_spare_items(
        &mut spare,
        |m| m.size,
        |m| m.last_used_ms,
        now,
        None,
        u64::MAX,
        kept(),
    )
}

pub(super) fn trim() {
    let critical = crate::residency::critical_commit();
    let limit = if spare_trim_on() {
        let cap = send_spare_limit(
            on_card(),
            critical,
            crate::residency::pressured(),
            crate::residency::limited_host_ram(),
            true,
        );
        cap.min(kept())
    } else if critical {
        0
    } else {
        (128 << 20).min(kept())
    };
    let stale_floor = if on_card() { 64 << 20 } else { 48 << 20 };
    let dropped = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        trim_spare_items(
            &mut spare,
            |m| m.size,
            |m| m.last_used_ms,
            now_ms(),
            spare_trim_on().then_some(10_000),
            if critical { 0 } else { stale_floor },
            limit,
        )
    };
    drop(dropped);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes of memory used.
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Source, ranges, byte offset of their pairs in the submission memory, and
/// whether `from` is direct title memory (requiring SEH-safe `copy_mapped`).
type PairWork<'a> = (usize, &'a [(usize, usize)], u64, bool);

/// Plan the long runs and short-word chunks in a single pass. Pair offsets
/// are relative to the start of this copy's pair area until its long runs
/// have been assigned. The layout stays exactly as before: long runs first,
/// followed by the aligned pair area.
fn plan_copy<'a>(
    from: usize,
    direct: bool,
    ranges: &'a [(usize, usize)],
    at: &mut u64,
    work: &mut Vec<PairWork<'a>>,
) -> Copy {
    let mut runs = Vec::new();
    let mut words = 0usize;
    let first_work = work.len();
    for chunk in ranges.chunks(RUNS_AT_A_TIME) {
        let before = words;
        for &(a, b) in chunk {
            let len = b - a;
            if short(a, len) {
                words += len / 4;
            } else {
                runs.push((a, *at, len));
                *at += (len as u64).next_multiple_of(16);
            }
        }
        if words > before {
            work.push((from, chunk, before as u64 * 8, direct));
        }
    }
    let pairs = (*at, words as u32);
    for (_, _, to, _) in &mut work[first_work..] {
        *to += *at;
    }
    *at += (words as u64 * 8).next_multiple_of(16);
    Copy { runs, pairs }
}

/// Takes what `dirty` sends up out of the CPU sides (or safely from title
/// memory for zero-staging direct VRAM windows).
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut work = Vec::new();
    for (shadow, ranges) in dirty {
        let direct = shadow.card_direct();
        let from = if direct { shadow.span().0 as usize } else { shadow.card_data() as usize };
        copies.push(plan_copy(from, direct, ranges, &mut at, &mut work));
    }
    if at == 0 {
        return None;
    }
    let memory = {
        let _p2_sm = crate::phase2_prof::span(crate::phase2_prof::t::SEND_MEM);
        memory(host, at)?
    };
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut direct_moves: Vec<(usize, usize, usize)> = Vec::new();
    for ((shadow, _), copy) in dirty.iter().zip(&copies) {
        if shadow.card_direct() {
            let from = shadow.span().0 as usize;
            direct_moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        } else {
            let from = shadow.card_data() as usize;
            moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        }
    }
    let one = |i: usize| {
        let (from, ranges, to, direct) = work[i];
        let mut to = (memory.data + to as usize) as *mut [u32; 2];
        if direct {
            let mut scratch = [0u8; 4096];
            to = emit_short_direct_pairs(ranges, to, &mut scratch, |dst, off, len| {
                crate::host::copy_mapped(dst, (from + off) as *const u8, len, false);
            });
        } else {
            for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
                for offset in (a..b).step_by(4) {
                    // SAFETY: inside the copy's mapping (its CPU side, which
                    // the thread that asked, and waits, alone writes in these
                    // ranges) and inside the memory, which has room for every
                    // pair, a piece of work's behind the last one's.
                    unsafe {
                        let word = ((from + offset) as *const u32).read_unaligned();
                        to.write([offset as u32, word]);
                        to = to.add(1);
                    }
                }
            }
        }
        let _ = to;
    };
    if !work.is_empty() {
        let _p2_sp = crate::phase2_prof::span(crate::phase2_prof::t::SEND_PAIRS);
        crate::land::each_under(work.len(), &one);
    }
    let total_moved: u64 = moves.iter().chain(&direct_moves).map(|m| m.2 as u64).sum();
    STATS[0].fetch_add(total_moved, Ordering::Relaxed);
    STATS[1].fetch_add((moves.len() + direct_moves.len()) as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    if !moves.is_empty() {
        let _p2_ca = crate::phase2_prof::span(crate::phase2_prof::t::CB_SEND_COPY_ALL);
        crate::shadow::copy_all(moves);
    }
    let direct_total: u64 = direct_moves.iter().map(|m| m.2 as u64).sum();
    if !direct_moves.is_empty() {
        let _p2_sd = crate::phase2_prof::span(crate::phase2_prof::t::SEND_DIRECT);
        const CHUNK: usize = 64 << 10;
        let direct_bytes = direct_total as usize;
        if direct_bytes >= CHUNK || direct_moves.len() >= 16 {
            let mut parts: Vec<(usize, usize, usize)> = Vec::with_capacity(direct_moves.len() + direct_bytes / CHUNK);
            for (src, dst, len) in direct_moves {
                let mut off = 0;
                while off < len {
                    let n = (len - off).min(CHUNK);
                    parts.push((src + off, dst + off, n));
                    off += n;
                }
            }
            if parts.len() > 1 {
                crate::land::each_under(parts.len(), &|i| {
                    let (src, dst, len) = parts[i];
                    crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
                });
            } else if let Some(&(src, dst, len)) = parts.first() {
                crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            for (src, dst, len) in direct_moves {
                crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        }
    }
    let elapsed_us = began.elapsed().as_micros() as u64;
    STATS[3].fetch_add(elapsed_us, Ordering::Relaxed);
    DIRECT_STATS[0].fetch_add(direct_total, Ordering::Relaxed);
    DIRECT_STATS[1].fetch_add(total_moved, Ordering::Relaxed);
    DIRECT_STATS[2].fetch_add(elapsed_us, Ordering::Relaxed);
    static LAST_SEND_LOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_SEND_LOG.load(Ordering::Relaxed);
    if now.saturating_sub(prev) >= 15_000
        && LAST_SEND_LOG.compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let d_mb = DIRECT_STATS[0].swap(0, Ordering::Relaxed) >> 20;
        let t_mb = DIRECT_STATS[1].swap(0, Ordering::Relaxed) >> 20;
        let ms = DIRECT_STATS[2].swap(0, Ordering::Relaxed) / 1000;
        let allocs = ALLOCS.swap(0, Ordering::Relaxed);
        tracing::debug!(
            direct_mb = d_mb,
            total_mb = t_mb,
            take_ms = ms,
            send_allocs = allocs,
            kept_mb = kept() >> 20,
            "send::take 15s summary"
        );
    }
    Some(Own { memory, copies, used: at })
}

/// Returns `(SyncBefore, SyncAfter, AccessBefore, AccessAfter)` for the
/// pre-SCATTER Enhanced Buffer Barrier (`CopyBufferRegion` -> `SCATTER` CS UAV).
/// Strictly RX 6800-compliant: no `S_ALL` OR, no `DEPTH_STENCIL_WRITE`,
/// no multi-bit exclusive writes, every sync bit paired with >=1 compatible access bit.
fn enhanced_first_flags() -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_ACCESS,
) {
    (
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    )
}

/// Returns `(SyncBefore, SyncAfter, AccessBefore, AccessAfter)` for the
/// post-send Enhanced Buffer Barrier ordering `CopyBufferRegion` (`from_uav == false`)
/// or `SCATTER` CS (`from_uav == true`) writes into `CARD_COMPARE` CS and
/// subsequent graphics/compute/indirect/copy title lists (including fused `sync` CLs).
fn enhanced_last_flags(
    from_uav: bool,
) -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_ACCESS,
) {
    let (sync_before, access_before) = if from_uav {
        (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS)
    } else {
        (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
    };
    let sync_after = D3D12_BARRIER_SYNC_ALL_SHADING
        | D3D12_BARRIER_SYNC_INDEX_INPUT
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
        | D3D12_BARRIER_SYNC_COPY;
    let access_after = D3D12_BARRIER_ACCESS_VERTEX_BUFFER
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
        | D3D12_BARRIER_ACCESS_INDEX_BUFFER
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
        | D3D12_BARRIER_ACCESS_COPY_SOURCE;
    (sync_before, sync_after, access_before, access_after)
}

impl Own {
    /// Records the sends into `list`; when Enhanced Barriers are active and no
    /// `upcheck` legacy transitions (`looked`) are on `list`, emits pure
    /// RX 6800-compliant `D3D12_BUFFER_BARRIER`s leaving written buffers ready
    /// for `CARD_COMPARE` CS and subsequent title lists (including fused `sync`
    /// CLs). Otherwise falls back to legacy `ResourceBarrier` transitions.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's.)
        let source = from.unwrap_or(&self.memory.buffer);
        let any_looked = dirty.iter().any(|(shadow, _)| looked(shadow));
        let list7 = (!any_looked && enhanced_barriers())
            .then(|| list.cast::<ID3D12GraphicsCommandList7>().ok())
            .flatten();

        if let Some(l7) = list7 {
            let (mut first_seen, mut first_enh): (Vec<*mut std::ffi::c_void>, Vec<D3D12_BUFFER_BARRIER>) =
                (Vec::new(), Vec::new());
            let (mut last_seen, mut last_enh): (Vec<(*mut std::ffi::c_void, usize)>, Vec<D3D12_BUFFER_BARRIER>) =
                (Vec::new(), Vec::new());
            let (f_sb, f_sa, f_ab, f_aa) = enhanced_first_flags();
            for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
                for &(a, from, n) in &copy.runs {
                    // SAFETY: the caller's; live buffers, ranges inside them.
                    unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
                }
                let raw = shadow.buffer.as_raw();
                if copy.pairs.1 > 0 && !copy.runs.is_empty() && !first_seen.contains(&raw) {
                    first_seen.push(raw);
                    first_enh.push(D3D12_BUFFER_BARRIER {
                        SyncBefore: f_sb,
                        SyncAfter: f_sa,
                        AccessBefore: f_ab,
                        AccessAfter: f_aa,
                        // SAFETY: borrowed live buffer pointer (ManuallyDrop).
                        pResource: unsafe { std::mem::transmute_copy(&shadow.buffer) },
                        Offset: 0,
                        Size: u64::MAX,
                    });
                }
                if !copy.runs.is_empty() || copy.pairs.1 > 0 {
                    let from_uav = copy.pairs.1 > 0;
                    if let Some(&(_, idx)) = last_seen.iter().find(|&&(p, _)| p == raw) {
                        if from_uav {
                            let (l_sb, l_sa, l_ab, l_aa) = enhanced_last_flags(true);
                            last_enh[idx].SyncBefore = l_sb;
                            last_enh[idx].SyncAfter = l_sa;
                            last_enh[idx].AccessBefore = l_ab;
                            last_enh[idx].AccessAfter = l_aa;
                        }
                    } else {
                        let (l_sb, l_sa, l_ab, l_aa) = enhanced_last_flags(from_uav);
                        last_seen.push((raw, last_enh.len()));
                        last_enh.push(D3D12_BUFFER_BARRIER {
                            SyncBefore: l_sb,
                            SyncAfter: l_sa,
                            AccessBefore: l_ab,
                            AccessAfter: l_aa,
                            // SAFETY: borrowed live buffer pointer (ManuallyDrop).
                            pResource: unsafe { std::mem::transmute_copy(&shadow.buffer) },
                            Offset: 0,
                            Size: u64::MAX,
                        });
                    }
                }
            }
            // SAFETY: open list7 and borrowed live buffer pointers.
            unsafe {
                if !first_enh.is_empty() {
                    let group = [D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: first_enh.len() as u32,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: first_enh.as_ptr(),
                        },
                    }];
                    l7.Barrier(&group);
                }
                if let Some(pass) = pass(host)
                    && self.copies.iter().any(|c| c.pairs.1 > 0)
                {
                    list.SetComputeRootSignature(&pass.root);
                    list.SetPipelineState(&pass.pso);
                    list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                    for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                        list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                        const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                        let (at, words) = copy.pairs;
                        let mut done = 0;
                        while done < words {
                            let n = (words - done).min(MOST);
                            let constants = [at as u32 + done * 8, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            done += n;
                        }
                    }
                }
                if !last_enh.is_empty() {
                    let group = [D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: last_enh.len() as u32,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: last_enh.as_ptr(),
                        },
                    }];
                    l7.Barrier(&group);
                }
            }
            return;
        }

        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory and the bytes of it used.
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        (&self.memory.buffer, self.used)
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unset, as before: 768 MiB, 256 MiB in the card's memory. An asked
    /// limit wins.
    #[test]
    fn kept_is_as_before_unless_asked() {
        assert_eq!(kept_for(None, false), 768 << 20);
        assert_eq!(kept_for(None, true), 256 << 20);
        for card in [false, true] {
            assert_eq!(kept_for(Some(64), card), 64 << 20);
            assert_eq!(kept_for(Some(0), card), 0);
        }
    }

    // Reference layout from the old multi-pass planner.
    fn reference<'a>(
        from: usize,
        ranges: &'a [(usize, usize)],
        at: &mut u64,
        work: &mut Vec<PairWork<'a>>,
    ) -> Copy {
        let mut runs = Vec::new();
        for &(a, b) in ranges.iter().filter(|&&(a, b)| !short(a, b - a)) {
            runs.push((a, *at, b - a));
            *at += ((b - a) as u64).next_multiple_of(16);
        }
        let words = ranges.iter().filter(|&&(a, b)| short(a, b - a))
            .map(|&(a, b)| (b - a) / 4).sum::<usize>();
        let pairs = (*at, words as u32);
        *at += (words as u64 * 8).next_multiple_of(16);
        let mut to = pairs.0;
        for chunk in ranges.chunks(RUNS_AT_A_TIME) {
            let words = chunk.iter().filter(|&&(a, b)| short(a, b - a))
                .map(|&(a, b)| (b - a) / 4).sum::<usize>();
            if words != 0 {
                work.push((from, chunk, to, false));
                to += words as u64 * 8;
            }
        }
        Copy { runs, pairs }
    }

    #[test]
    fn single_scan_preserves_upload_layout() {
        let mixed: Vec<_> = (0..RUNS_AT_A_TIME * 3 + 7)
            .map(|i| {
                let a = i * 512;
                match i % 6 {
                    0 => (a, a + 256),
                    1 => (a, a + 260),
                    2 => (a + 1, a + 5),
                    3 => (a, a + 3),
                    4 => (a, a + 4),
                    _ => (a, a),
                }
            })
            .collect();
        let only_long = vec![(0, 512); RUNS_AT_A_TIME + 1];
        let only_short = vec![(0, 4); RUNS_AT_A_TIME + 1];
        let cases = [&[][..], &mixed[..], &only_long[..], &only_short[..], &mixed[..]];
        let (mut old_at, mut new_at) = (0, 0);
        let (mut old_work, mut new_work) = (Vec::new(), Vec::new());
        for (i, ranges) in cases.into_iter().enumerate() {
            let old = reference(i, ranges, &mut old_at, &mut old_work);
            let new = plan_copy(i, false, ranges, &mut new_at, &mut new_work);
            assert_eq!(new.runs, old.runs);
            assert_eq!(new.pairs, old.pairs);
            assert_eq!(new_at, old_at);
        }
        assert_eq!(new_work, old_work);
    }

    #[test]
    fn send_alloc_size_steps_above_16_mib() {
        assert_eq!(send_alloc_size(128 << 10), 1 << 20);
        assert_eq!(send_alloc_size(12 << 20), 16 << 20);
        assert_eq!(send_alloc_size(17 << 20), 24 << 20);
        assert_eq!(send_alloc_size(25 << 20), 32 << 20);
    }

    #[test]
    fn send_spare_limit_bounds_default_pool() {
        assert_eq!(send_spare_limit(false, true, true, true, true), 0);
        assert_eq!(send_spare_limit(false, false, true, true, true), 48 << 20);
        assert_eq!(send_spare_limit(false, false, false, true, true), 96 << 20);
        assert_eq!(send_spare_limit(false, false, false, false, true), 192 << 20);
        assert_eq!(send_spare_limit(false, false, false, false, false), 768 << 20);
    }

    #[test]
    fn trim_spare_items_prefers_stale_before_warm() {
        let mut spare = vec![
            (32 << 20, 1_000u64),
            (64 << 20, 2_000u64),
            (32 << 20, 19_000u64),
        ];
        let freed = trim_spare_items(
            &mut spare,
            |&(s, _)| s,
            |&(_, t)| t,
            20_000,
            Some(10_000),
            48 << 20,
            96 << 20,
        );
        assert_eq!(freed, vec![(64 << 20, 2_000u64), (32 << 20, 1_000u64)]);
        assert_eq!(spare, vec![(32 << 20, 19_000u64)]);
    }

    #[test]
    fn short_direct_batching_coalesces_nearby_ranges_and_matches_pairs() {
        let mut src = vec![0u8; 8192];
        for (idx, chunk) in src.chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&((idx as u32).wrapping_mul(0x9e37_79b9) ^ 0x1234_5678).to_le_bytes());
        }
        // Two nearby short ranges (inside 4 KiB) + one distant range (> 4 KiB) + one long (skipped).
        let ranges = [(64, 128), (512, 576), (5000, 5032), (6000, 6400)];
        let mut out = vec![[0u32; 2]; 128];
        let mut scratch = [0u8; 4096];
        let mut copy_calls = 0usize;
        let end_ptr = emit_short_direct_pairs(&ranges, out.as_mut_ptr(), &mut scratch, |dst, off, len| {
            copy_calls += 1;
            unsafe { std::ptr::copy_nonoverlapping(src[off..off + len].as_ptr(), dst, len) };
        });
        assert_eq!(copy_calls, 2, "two nearby ranges should coalesce into 1 copy_mapped call");
        let count = unsafe { end_ptr.offset_from(out.as_ptr()) as usize };
        let expected_words: usize = ranges
            .iter()
            .filter(|&&(a, b)| short(a, b - a))
            .map(|&(a, b)| (b - a) / 4)
            .sum();
        assert_eq!(count, expected_words);
        let mut idx = 0;
        for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
            for off in (a..b).step_by(4) {
                let w = u32::from_le_bytes(src[off..off + 4].try_into().unwrap());
                assert_eq!(out[idx], [off as u32, w]);
                idx += 1;
            }
        }
    }

    #[test]
    fn send_enhanced_barrier_flags_satisfy_rx6800_rules() {
        let s_all = D3D12_BARRIER_SYNC_ALL.0 as u32;
        let a_dsw = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
        let a_excl_write = (D3D12_BARRIER_ACCESS_RENDER_TARGET.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
            | D3D12_BARRIER_ACCESS_COPY_DEST.0
            | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0) as u32;

        let sync_supports = |bit: u32| -> u32 {
            if bit == D3D12_BARRIER_SYNC_COPY.0 as u32 {
                (D3D12_BARRIER_ACCESS_COPY_DEST.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0) as u32
            } else if bit == D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32 {
                (D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0) as u32
            } else if bit == D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32 {
                (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0) as u32
            } else if bit == D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32 {
                D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32
            } else if bit == D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32 {
                (D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 | D3D12_BARRIER_ACCESS_PREDICATION.0) as u32
            } else {
                0
            }
        };

        let check = |sb: D3D12_BARRIER_SYNC,
                     sa: D3D12_BARRIER_SYNC,
                     ab: D3D12_BARRIER_ACCESS,
                     aa: D3D12_BARRIER_ACCESS| {
            let (sb, sa, ab, aa) = (sb.0 as u32, sa.0 as u32, ab.0 as u32, aa.0 as u32);
            // Rule 1: never OR S_ALL with other sync bits.
            assert!(sb == s_all || (sb & s_all) == 0);
            assert!(sa == s_all || (sa & s_all) == 0);
            // Rule 2: never put DEPTH_STENCIL_WRITE (0x20) in AccessBefore.
            assert_eq!(ab & a_dsw, 0);
            // Rule 3: exclusive write accesses cannot be combined with other access bits.
            if (ab & a_excl_write) != 0 {
                assert_eq!(ab.count_ones(), 1);
            }
            if (aa & a_excl_write) != 0 {
                assert_eq!(aa.count_ones(), 1);
            }
            // Rule 4: every non-ALL sync bit must pair with >=1 compatible access bit.
            for (s, a) in [(sb, ab), (sa, aa)] {
                assert_ne!(s, 0);
                assert_ne!(a, 0);
                let mut rem = s;
                while rem != 0 {
                    let bit = rem & rem.wrapping_neg();
                    assert_ne!(
                        sync_supports(bit) & a,
                        0,
                        "sync bit {bit:#x} has no compatible access bit in {a:#x}"
                    );
                    rem ^= bit;
                }
            }
        };

        let (sb, sa, ab, aa) = enhanced_first_flags();
        check(sb, sa, ab, aa);
        for from_uav in [false, true] {
            let (sb, sa, ab, aa) = enhanced_last_flags(from_uav);
            check(sb, sa, ab, aa);
        }
    }
}

/// Groups nearby short (`<= SHORT`) `CardCpu::Direct` ranges within a `scratch`
/// window (`4 KiB`) into a single `copy_fn` call to amortize SEH `copy_mapped`
/// overhead while emitting `[offset, word]` upload pairs identically.
fn emit_short_direct_pairs<F>(
    ranges: &[(usize, usize)],
    mut to: *mut [u32; 2],
    scratch: &mut [u8],
    mut copy_fn: F,
) -> *mut [u32; 2]
where
    F: FnMut(*mut u8, usize, usize),
{
    let mut short_iter = ranges.iter().copied().filter(|&(a, b)| short(a, b - a)).peekable();
    while let Some((win_start, mut win_end)) = short_iter.next() {
        // Peek upcoming ranges that fit inside `scratch` starting at `win_start`.
        let mut group: [(usize, usize); 64] = [(0, 0); 64];
        group[0] = (win_start, win_end);
        let mut group_len = 1usize;
        while group_len < group.len()
            && let Some(&(na, nb)) = short_iter.peek()
            && na >= win_start
            && nb.saturating_sub(win_start) <= scratch.len()
        {
            short_iter.next();
            win_end = win_end.max(nb);
            group[group_len] = (na, nb);
            group_len += 1;
        }
        let span = win_end - win_start;
        copy_fn(scratch.as_mut_ptr(), win_start, span);
        for &(ga, gb) in &group[..group_len] {
            for (k, chunk) in scratch[ga - win_start..gb - win_start].chunks_exact(4).enumerate() {
                let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                // SAFETY: inside `memory`, room reserved by `plan_copy`.
                unsafe {
                    to.write([(ga + k * 4) as u32, word]);
                    to = to.add(1);
                }
            }
        }
    }
    to
}
