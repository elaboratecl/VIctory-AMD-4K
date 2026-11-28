//! Lightweight release-build per-shader GPU timestamp profiler.
//!
//! Triggered live via `gpu_profile = <frames>` (e.g. `gpu_profile = 10`) in
//! `victory_live.cfg`. When inactive (normal play), every hot-path hook is a
//! single `Relaxed` atomic load (`ACTIVE`), allocating zero D3D12 heaps, zero
//! readback buffers, and zero strings. Once armed, it captures `N` frames using
//! begin/end `D3D12_QUERY_TYPE_TIMESTAMP` pairs per draw/dispatch on each
//! `HostList`, resolves on `HostList::close()`, reads back asynchronously after
//! the GPU fence completes inside `read_backs()` (zero GPU stall), auto-disarms
//! after `N` frames + 3 drain frames, and logs a sorted Top-25 GPU shader
//! breakdown to `victory_live.log`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_QUERY_TYPE_TIMESTAMP, ID3D12QueryHeap};

/// Maximum timed draw/dispatch spans per `HostList` (4096 pairs + 1 close stamp = 8193 u64s = ~64 KiB).
pub(crate) const PROF_SLOTS: u32 = 4096;
pub(crate) const PROF_STAMPS: u32 = PROF_SLOTS * 2 + 1;

const GAP_KEY: &str = "<gaps:barriers/clears/copies/clamps>";
const TAIL_KEY: &str = "<list_tail:twins/textures/budget>";
/// Reject single-span timestamps above 5 seconds (clock wrap / uninitialized guard).
const MAX_PLAUSIBLE_MS: f64 = 5000.0;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_SEEN_SEQ: AtomicU64 = AtomicU64::new(0);
static DRAINING: AtomicU64 = AtomicU64::new(0);
static STATE: Mutex<ProfilerState> = Mutex::new(ProfilerState::new());

#[derive(Clone, Debug, Default)]
pub(crate) struct Entry {
    pub(crate) calls: u64,
    pub(crate) total_ms: f64,
    pub(crate) max_ms: f64,
}

pub(crate) struct ProfilerState {
    last_seq: u64,
    target_frames: u64,
    frames_left: u64,
    drain_left: u64,
    lists: u64,
    draws: u64,
    overflow_draws: u64,
    total_span_ms: f64,
    entries: BTreeMap<String, Entry>,
}

impl ProfilerState {
    const fn new() -> Self {
        Self {
            last_seq: 0,
            target_frames: 0,
            frames_left: 0,
            drain_left: 0,
            lists: 0,
            draws: 0,
            overflow_draws: 0,
            total_span_ms: 0.0,
            entries: BTreeMap::new(),
        }
    }

    fn clear_samples(&mut self) {
        self.lists = 0;
        self.draws = 0;
        self.overflow_draws = 0;
        self.total_span_ms = 0.0;
        self.entries.clear();
    }

    fn add_sample(&mut self, key: &str, ms: f64) {
        if !ms.is_finite() || !(0.0..=MAX_PLAUSIBLE_MS).contains(&ms) {
            return;
        }
        if let Some(e) = self.entries.get_mut(key) {
            e.calls += 1;
            e.total_ms += ms;
            if ms > e.max_ms {
                e.max_ms = ms;
            }
        } else {
            self.entries.insert(
                key.to_owned(),
                Entry {
                    calls: 1,
                    total_ms: ms,
                    max_ms: ms,
                },
            );
        }
    }
}

/// Hot-path check: 1 relaxed atomic load when inactive.
#[inline]
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Cached GPU timestamp frequency on the host direct queue.
pub(crate) fn timestamp_freq() -> u64 {
    static FREQ: OnceLock<u64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        let Some(h) = super::host() else {
            return 1;
        };
        // SAFETY: our live direct command queue.
        unsafe { h.queue.GetTimestampFrequency() }.unwrap_or(1).max(1)
    })
}

/// RAII guard that closes a per-draw/dispatch GPU timestamp pair on drop.
pub(crate) struct ProfGuard<'a> {
    pub(crate) list: &'a super::HostList,
    pub(crate) heap: &'a ID3D12QueryHeap,
    pub(crate) end_idx: u32,
}

impl Drop for ProfGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: open command list and valid timestamp query heap owned by `self.list`.
        unsafe {
            self.list
                .list
                .EndQuery(self.heap, D3D12_QUERY_TYPE_TIMESTAMP, self.end_idx);
        }
    }
}

/// Called once per presented frame from `Host::present_planes`.
pub(crate) fn on_present() {
    let (seq, req_frames) = crate::livecfg::gpu_profile_trigger();
    if !ACTIVE.load(Ordering::Relaxed)
        && seq == LAST_SEEN_SEQ.load(Ordering::Relaxed)
        && DRAINING.load(Ordering::Relaxed) == 0
    {
        return;
    }

    let mut report: Option<String> = None;
    {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if seq != st.last_seq {
            st.last_seq = seq;
            LAST_SEEN_SEQ.store(seq, Ordering::Relaxed);
            if req_frames > 0 {
                let n = req_frames.clamp(1, 120);
                st.clear_samples();
                st.target_frames = n;
                st.frames_left = n;
                st.drain_left = 3;
                DRAINING.store(3, Ordering::Relaxed);
                ACTIVE.store(true, Ordering::Release);
                tracing::info!(
                    frames = n,
                    "[GPU_PROFILE] armed for {n} frames (zero-stall release timestamp profiler)"
                );
                return;
            } else if st.frames_left > 0 {
                st.frames_left = 0;
                ACTIVE.store(false, Ordering::Release);
                tracing::info!("[GPU_PROFILE] disarmed via config");
            }
        }

        if st.frames_left > 0 {
            st.frames_left -= 1;
            if st.frames_left == 0 {
                ACTIVE.store(false, Ordering::Release);
                tracing::info!(
                    drain = st.drain_left,
                    "[GPU_PROFILE] capture window finished; draining {} in-flight frames",
                    st.drain_left
                );
            }
        } else if st.drain_left > 0 {
            st.drain_left -= 1;
            DRAINING.store(st.drain_left, Ordering::Relaxed);
            if st.drain_left == 0 {
                report = Some(format_report(&st, 25));
                st.clear_samples();
            }
        }
    }

    if let Some(text) = report {
        tracing::info!("\n{text}");
    }
}

/// Aggregates a completed `HostList`'s resolved GPU timestamps after its fence has landed.
pub(crate) fn record_list(ops: &[String], stamps: &[u64], freq: u64, overflow: u32) {
    let n = ops.len();
    if n == 0 || stamps.len() < n * 2 + 1 || freq == 0 {
        return;
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    aggregate_into(&mut st, ops, stamps, freq, overflow);
}

fn aggregate_into(st: &mut ProfilerState, ops: &[String], stamps: &[u64], freq: u64, overflow: u32) {
    let n = ops.len();
    if n == 0 || stamps.len() < n * 2 + 1 || freq == 0 {
        return;
    }
    let ms_per_tick = 1000.0 / freq as f64;
    let span_ms = stamps[n * 2].saturating_sub(stamps[0]) as f64 * ms_per_tick;
    if span_ms.is_finite() && (0.0..=MAX_PLAUSIBLE_MS).contains(&span_ms) {
        st.total_span_ms += span_ms;
    }
    st.lists += 1;
    st.draws += n as u64;
    st.overflow_draws += u64::from(overflow);

    for (i, label) in ops.iter().enumerate() {
        let t0 = stamps[i * 2];
        let t1 = stamps[i * 2 + 1];
        let op_ms = t1.saturating_sub(t0) as f64 * ms_per_tick;
        st.add_sample(label, op_ms);
        if i + 1 < n {
            let next_t0 = stamps[(i + 1) * 2];
            let gap_ms = next_t0.saturating_sub(t1) as f64 * ms_per_tick;
            if gap_ms > 0.0 {
                st.add_sample(GAP_KEY, gap_ms);
            }
        }
    }
    let tail_ms = stamps[n * 2].saturating_sub(stamps[n * 2 - 1]) as f64 * ms_per_tick;
    if tail_ms > 0.0 {
        st.add_sample(TAIL_KEY, tail_ms);
    }
}

pub(crate) fn format_report(st: &ProfilerState, top_n: usize) -> String {
    let frames = st.target_frames.max(1) as f64;
    let span_pf = st.total_span_ms / frames;
    let gaps_ms = st.entries.get(GAP_KEY).map_or(0.0, |e| e.total_ms);
    let tail_ms = st.entries.get(TAIL_KEY).map_or(0.0, |e| e.total_ms);
    let mut shaders_ms = 0.0;
    let mut ranked: Vec<(&str, &Entry)> = Vec::with_capacity(st.entries.len());
    for (k, v) in &st.entries {
        if k != GAP_KEY && k != TAIL_KEY {
            shaders_ms += v.total_ms;
        }
        ranked.push((k.as_str(), v));
    }
    ranked.sort_by(|a, b| b.1.total_ms.total_cmp(&a.1.total_ms));

    let denom = (shaders_ms + gaps_ms + tail_ms).max(1e-6);
    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "[GPU_PROFILE] === Top-{top_n} GPU Shaders ({} frames, {} lists, {} draws, {} overflow) ===",
        st.target_frames, st.lists, st.draws, st.overflow_draws
    );
    let _ = writeln!(
        out,
        "[GPU_PROFILE] List-span: {span_pf:.2} ms/fr | shaders={:.2} ms/fr | gaps={:.2} ms/fr | tail={:.2} ms/fr",
        shaders_ms / frames,
        gaps_ms / frames,
        tail_ms / frames
    );
    let _ = writeln!(
        out,
        "[GPU_PROFILE] {:>2}  {:>7}  {:>5}  {:>8}  {:>7}  {:>7}  shader",
        "#", "ms/fr", "%", "calls/fr", "avg_us", "max_ms"
    );
    for (idx, (name, e)) in ranked.iter().take(top_n).enumerate() {
        let ms_pf = e.total_ms / frames;
        let pct = e.total_ms * 100.0 / denom;
        let calls_pf = e.calls as f64 / frames;
        let avg_us = if e.calls > 0 {
            e.total_ms * 1000.0 / e.calls as f64
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "[GPU_PROFILE] {:>2}  {:>7.3}  {:>4.1}%  {:>8.1}  {:>7.1}  {:>7.3}  {name}",
            idx + 1,
            ms_pf,
            pct,
            calls_pf,
            avg_us,
            e.max_ms
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_and_ranks_shaders_gaps_and_tail() {
        let mut st = ProfilerState::new();
        st.target_frames = 2;
        // Frequency = 1_000_000 ticks/sec => 1000 ticks = 1.0 ms.
        let freq = 1_000_000u64;
        let ops = vec![
            "CS:HeavyShadow".to_owned(),
            "IX:DeferredCity".to_owned(),
            "CS:HeavyShadow".to_owned(),
        ];
        // op0: 1000..4000 (3.0ms), gap0: 4000..4500 (0.5ms),
        // op1: 4500..6500 (2.0ms), gap1: 6500..6500 (0.0ms),
        // op2: 6500..8500 (2.0ms), tail: 8500..8750 (0.25ms).
        // Total list span: 7.75ms over 2 frames = 3.875 ms/fr.
        let stamps = [1000u64, 4000, 4500, 6500, 6500, 8500, 8750];
        aggregate_into(&mut st, &ops, &stamps, freq, 0);

        assert_eq!(st.lists, 1);
        assert_eq!(st.draws, 3);
        let heavy = st.entries.get("CS:HeavyShadow").unwrap();
        assert_eq!(heavy.calls, 2);
        assert!((heavy.total_ms - 5.0).abs() < 1e-6);
        assert!((heavy.max_ms - 3.0).abs() < 1e-6);

        let gap = st.entries.get(GAP_KEY).unwrap();
        assert!((gap.total_ms - 0.5).abs() < 1e-6);
        let tail = st.entries.get(TAIL_KEY).unwrap();
        assert!((tail.total_ms - 0.25).abs() < 1e-6);

        let report = format_report(&st, 10);
        let pos_heavy = report.find("CS:HeavyShadow").unwrap();
        let pos_city = report.find("IX:DeferredCity").unwrap();
        let pos_gap = report.find(GAP_KEY).unwrap();
        assert!(pos_heavy < pos_city);
        assert!(pos_city < pos_gap);
        assert!(report.contains("List-span: 3.88 ms/fr"));
    }
}
