//! Renderer port #5: the title's constant buffers read by the card where the
//! title has them (`VICTORY_PORT_CBV=1`, off by default; read in [`on`]).
//!
//! What the console allows: a constant buffer anywhere on 16 bytes. What
//! D3D12 asks: a constant buffer view on 256. So the layer made every
//! constant buffer a draw's tables name afresh at each submission: a copy of
//! its bytes (out of title memory, on the CPU) into upload memory of its own
//! on 256, and a view of that ([`crate::draw`]'s tables, `defer_constants`):
//! ~23,000 a frame of the city, ~9 MB, and as many steps of the submitting
//! thread. With renderer port 1 (`VICTORY_PORT_CONSTANTS=1`) the memory they
//! are copied out of is the card's to read in place already.
//!
//! What is done here instead: shaders are translated to read constant buffers
//! as raw bytes (`victory_shader::emit::constants_raw`): a table's through
//! the raw twin of its slot, a root one as a root SRV. A raw view starts on 16
//! bytes, a root SRV on 4. So a constant buffer of a table in title memory in
//! place is a raw view of the title's bytes, made in the twin of its slot,
//! and nothing is copied or done at submission; a root one is bound at its
//! address as root SRVs are. Constant buffers anywhere else are copied as
//! before (the twin of their slot is a raw view of the copy, as it was).
//! The twin of a title slot that holds a constant buffer view is a raw view
//! of its bytes too (it was a constant buffer view: a raw read through one
//! on AMD has no end).
//!
//! What it assumes: what the card reads of a constant buffer at a draw is
//! what the title's CPU wrote before it submitted, as for every other title
//! buffer in place (renderer port 1): before, the copy at submission was
//! taken then whatever the title wrote after. The title writes its constants
//! into a ring it waits on its fences for.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether renderer port #5 is on: the shaders' side
/// (`victory_shader::emit::constants_raw`) and the host's views follow the
/// same switch.
#[inline]
pub(crate) fn on() -> bool {
    victory_shader::emit::constants_raw()
}

/// Whether opt-in 256-byte native CBV ring patching (`VICTORY_NATIVE_CBV_256=1`,
/// default OFF) is active. When combined with `VICTORY_PORT_CBV=0`, enables
/// single-descriptor native AMD CBV writes (0 twin writes, 0 scratch copies)
/// for 256B-aligned in-place/carded constant buffers.
#[inline]
pub(crate) fn native_256_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_CBV_256").is_some_and(|v| v == "1"))
}

/// Whether a table's constant buffer in title memory in place is given to the
/// card where it is (on with the port; `VICTORY_PORT_CBV_PLACE=0`: copied as
/// before, and read through the raw twin all the same). With
/// `VICTORY_AB=<s>,VICTORY_PORT_CBV_PLACE` (diagnostics builds) on and off
/// while the title runs: both sides measured in one run.
#[inline]
pub(crate) fn in_place_on() -> bool {
    on() && crate::toggled!("VICTORY_PORT_CBV_PLACE")
}

/// Shadow-direct CBV mode (`VICTORY_PORT_CBV_SHADOW`):
/// - `0`: restrict direct raw-twin CBVs to `Shadow::in_place()` only (default if off).
/// - `1`: allow all card-backed shadow buffers (`Shadow::carded()`).
/// - `2`: allow card-backed shadow buffers that currently have no pending GPU writes
///   (`!shadow.writes_pending()`), avoiding `merge_under_writes` / `settle_stale`
///   stalls on write-contested heaps while still bypassing copies for read-only rings.
#[inline]
pub(crate) fn shadow_mode() -> u8 {
    if !in_place_on() {
        return 0;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PORT_CBV_SHADOW").ok().as_deref() {
        Some("0") => 0,
        Some("2") => 2,
        Some("1") => 1,
        // Default: safe mode (0 unless explicitly opted into shadow-direct, or 2 when enabled).
        _ => 0,
    })
}

/// Non-destructive snapshot of the 7 counters (for `VICTORY_SUBMIT_TRACE=1`).
pub(crate) fn trace_snapshot() -> [u64; 7] {
    std::array::from_fn(|i| STATS[i].load(Relaxed))
}

/// Monotonic diagnostic mirrors for `VICTORY_SUBMIT_TRACE=1` (keeps `host.rs` untouched).
pub(crate) static TRACE_CARD_STEPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) static TRACE_UPQ: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Microsecond timers for `VICTORY_SUBMIT_TRACE=1`: `[card_steps_us, upq_us, tables_us, bind_us]`.
pub(crate) static TRACE_US: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Lock-free set of shadow IDs that any shader has ever declared GPU UAV writes
/// to (e.g. the 174 MB skinning heap). Used by `shadow_mode() == 2` so direct
/// shadow CBVs never push `Step::Refresh` onto write-contested heaps (avoiding
/// `merge_under_writes` / `settle_stale` GPU stalls).
static GPU_WRITTEN: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];

#[inline]
pub(crate) fn mark_gpu_written(shadow_id: u64) {
    if shadow_id == 0 {
        return;
    }
    for slot in &GPU_WRITTEN {
        let cur = slot.load(Relaxed);
        if cur == shadow_id {
            return;
        }
        if cur == 0 {
            if slot.compare_exchange(0, shadow_id, Relaxed, Relaxed).is_ok() {
                return;
            }
            if slot.load(Relaxed) == shadow_id {
                return;
            }
        }
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn is_gpu_written(shadow_id: u64) -> bool {
    if shadow_id == 0 {
        return false;
    }
    for slot in &GPU_WRITTEN {
        let cur = slot.load(Relaxed);
        if cur == 0 {
            return false;
        }
        if cur == shadow_id {
            return true;
        }
    }
    // Table saturated: conservatively treat as potentially GPU-written.
    true
}

/// Since the last line: tables' constant buffers given in place, their bytes;
/// copied as before because not in place/carded, because not on 16 bytes;
/// title slots' constant buffers whose twin is a raw view; tables' constant
/// buffers given directly from a card-backed shadow copy, their bytes.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Native 256B single-descriptor CBV telemetry (`VICTORY_NATIVE_CBV_256=1` + `PORT_CBV=0`):
/// `[direct_hits, direct_bytes, fallbacks]`.
static NATIVE_256_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

struct LocalStats {
    vals: [std::cell::Cell<u64>; 8],
}

impl LocalStats {
    const fn new() -> Self {
        Self {
            vals: [const { std::cell::Cell::new(0) }; 8],
        }
    }

    #[inline]
    fn flush_if_ready(&self, added: u64) {
        let total = self.vals[7].get() + added;
        if total >= 256 {
            for (dst, src) in STATS.iter().zip(&self.vals[..7]) {
                let v = src.replace(0);
                if v != 0 {
                    dst.fetch_add(v, Relaxed);
                }
            }
            self.vals[7].set(0);
        } else {
            self.vals[7].set(total);
        }
    }
}

thread_local! {
    static LOCAL: LocalStats = const { LocalStats::new() };
}

#[inline]
fn bump(i: usize, n: u64, j: Option<(usize, u64)>) {
    LOCAL.with(|l| {
        l.vals[i].set(l.vals[i].get() + n);
        if let Some((k, m)) = j {
            l.vals[k].set(l.vals[k].get() + m);
        }
        l.flush_if_ready(1);
    });
}

/// Batched per-table flush of direct CBV counters so `State::tables` touches
/// thread-local stats at most once per table instead of once per CBV slot.
#[inline]
pub(crate) fn add_table_stats(
    in_place_n: u64,
    in_place_bytes: u64,
    shadow_n: u64,
    shadow_bytes: u64,
) {
    let total = in_place_n + shadow_n;
    if total == 0 {
        return;
    }
    LOCAL.with(|l| {
        if in_place_n != 0 {
            l.vals[0].set(l.vals[0].get() + in_place_n);
            l.vals[1].set(l.vals[1].get() + in_place_bytes);
        }
        if shadow_n != 0 {
            l.vals[5].set(l.vals[5].get() + shadow_n);
            l.vals[6].set(l.vals[6].get() + shadow_bytes);
        }
        l.flush_if_ready(total);
    });
}

/// Records batched native 256B single-descriptor CBV hits (`VICTORY_NATIVE_CBV_256=1`, `PORT_CBV=0`).
#[inline]
pub(crate) fn add_native_256_stats(hits: u64, bytes: u64, fallbacks: u64) {
    if hits != 0 {
        NATIVE_256_STATS[0].fetch_add(hits, Relaxed);
        NATIVE_256_STATS[1].fetch_add(bytes, Relaxed);
    }
    if fallbacks != 0 {
        NATIVE_256_STATS[2].fetch_add(fallbacks, Relaxed);
    }
}

/// A table's constant buffer was copied as before: `aligned` false when it
/// is in place/carded but not on 16 bytes.
#[inline]
pub(crate) fn copied(aligned: bool) {
    bump(if aligned { 2 } else { 3 }, 1, None);
}

/// Diagnostic probe #3: cause breakdown of `not on 16 bytes` CBV fallbacks:
/// `[offset_oob, unaligned_4b, unaligned_16b_only, zero_bytes]`.
static FALLBACK_CAUSES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn note_fallback_cause(offset: u64, width: u64, size: u32) {
    let idx = if offset >= width {
        0
    } else if !offset.is_multiple_of(4) {
        1
    } else if !offset.is_multiple_of(16) {
        2
    } else if size == 0 || ((width - offset) & !3) == 0 {
        3
    } else {
        2
    };
    FALLBACK_CAUSES[idx].fetch_add(1, Relaxed);
}

/// A title slot's constant buffer view got a raw twin.
#[inline]
pub(crate) fn twinned() {
    bump(4, 1, None);
}

/// Whether a constant buffer at host address `gpu` can be a raw view of
/// those bytes: on 16 bytes.
#[inline]
pub(crate) fn raw_ok(gpu: u64) -> bool {
    gpu.is_multiple_of(16)
}

/// Pure helper computing native 256B direct CBV hit percentage (`0.0..=100.0`).
#[inline]
pub(crate) fn native_256_hit_rate(hits: f64, fallbacks: f64) -> f64 {
    let total = hits + fallbacks;
    if total > 0.0 {
        100.0 * hits / total
    } else {
        0.0
    }
}

/// For the frame-rate line.
pub(crate) fn log(frames: f64) {
    if native_256_on() && !on() {
        let hits = NATIVE_256_STATS[0].swap(0, Relaxed) as f64 / frames.max(1e-9);
        let kb = NATIVE_256_STATS[1].swap(0, Relaxed) as f64 / frames.max(1e-9) / 1024.0;
        let fb = NATIVE_256_STATS[2].swap(0, Relaxed) as f64 / frames.max(1e-9);
        let pct = native_256_hit_rate(hits, fb);
        let (reused, isolated) = crate::shader_cache::port_cbv0_reuse_counts();
        #[cfg(windows)]
        let making = crate::pipeline::making();
        #[cfg(not(windows))]
        let making = 0u64;
        tracing::info!(
            "native 256B CBV direct (VICTORY_NATIVE_CBV_256=1, PORT_CBV=0) per frame: {:.0} direct ({:.1} KB, {:.1}% hit, 0 twin writes), {:.0} scratch fallbacks; port_cbv0 shaders: {} reused / {} isolated (pipelines making={})",
            hits,
            kb,
            pct,
            fb,
            reused,
            isolated,
            making,
        );
    }
    if !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames.max(1e-9)).collect();
    let fc = [0, 1, 2, 3].map(|i| FALLBACK_CAUSES[i].swap(0, Relaxed) as f64 / frames.max(1e-9));
    tracing::info!(
        "renderer port 5 (VICTORY_PORT_CBV=1) per frame: {:.0} in place ({:.1} KB) + {:.0} direct shadow ({:.1} KB not copied, \
         no fill step); copied as before: {:.0} not in place/carded, {:.0} not on 16 bytes \
         [oob {:.1}, !4B {:.1}, !16B {:.1}, zero {:.1}]; {:.0} title slots' constant buffers with a raw twin",
        s[0],
        s[1] / 1024.0,
        s[5],
        s[6] / 1024.0,
        s[2],
        s[3],
        fc[0],
        fc[1],
        fc[2],
        fc[3],
        s[4],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_views_need_sixteen_bytes() {
        assert!(raw_ok(0x3500_0010));
        assert!(raw_ok(0x3500_0100));
        assert!(!raw_ok(0x3500_0008));
        assert!(!raw_ok(0x3500_0004));
    }

    #[test]
    fn native_256_hit_rate_and_default_off() {
        assert_eq!(native_256_hit_rate(0.0, 0.0), 0.0);
        assert!((native_256_hit_rate(1036.0, 360.0) - 74.21203438).abs() < 1e-4);
        assert!((native_256_hit_rate(16456.0, 378.0) - 97.75454437).abs() < 1e-4);
        if std::env::var_os("VICTORY_NATIVE_CBV_256").is_none() {
            assert!(!native_256_on());
        }
    }
}
