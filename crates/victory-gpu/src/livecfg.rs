//! Lock-free live hot-reload configuration (`VICTORY_LIVE_CONFIG`, default
//! `victory_live.cfg` in the working directory).
//!
//! Polled once per second from `host::sweep` (cheap file `mtime` check). Every
//! hot-path getter is a single `Relaxed` atomic load (`UNSET = u64::MAX` falls
//! back to the process environment default), so settings can be tuned live
//! without restarting the game.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::SystemTime;

const UNSET: u64 = u64::MAX;

#[derive(Copy, Clone, Debug)]
#[repr(usize)]
pub(crate) enum Key {
    TextureStageMs = 0,
    TextureCatchup = 1,
    WindowsBarMb = 2,
    TextureRoomPct = 3,
    TextureSweepVramPct = 4,
    WindowIdleMs = 5,
    AmbientPct = 6,
    BuryLag = 7,
    AmbientAirPct = 8,
    AmbientReflectPct = 9,
    HdrCap = 10,
    ExposureForce = 11,
    ExposureTrace = 12,
    ExposureMaxEv = 13,
    ExposureBias = 14,
    RelayCopy = 15,
    FetchCheck = 16,
    CardSteps = 17,
    AmbientFloor = 18,
    GpuProfile = 19,
    ExpSkipSubmit = 20,
    ExpSkipDraws = 21,
    ExpSkipHeapSync = 22,
    ExpSkipHeapWorker = 23,
    ExpDirectCbv = 24,
}

const COUNT: usize = 25;
const BIAS_ZERO: i64 = 1000;

static VALUES: [AtomicU64; COUNT] = [const { AtomicU64::new(UNSET) }; COUNT];
static LAST_MTIME: Mutex<Option<SystemTime>> = Mutex::new(None);
/// Live extra shader-name substrings to skip (`skip_compute = foo,bar` in `victory_live.cfg`).
/// Generation 0 means no extra skips active (1 relaxed load fast-path on dispatch/draw).
static EXTRA_SKIP_GEN: AtomicU64 = AtomicU64::new(0);
static EXTRA_SKIP_SEQ: AtomicU64 = AtomicU64::new(0);
static EXTRA_SKIP: RwLock<Vec<String>> = RwLock::new(Vec::new());
/// Monotonic trigger for one-shot release GPU timestamp profiling (`gpu_profile = <frames>`).
static GPU_PROFILE_SEQ: AtomicU64 = AtomicU64::new(0);
static GPU_PROFILE_FRAMES: AtomicU64 = AtomicU64::new(0);

fn config_path() -> &'static PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        if let Some(p) = std::env::var_os("VICTORY_LIVE_CONFIG")
            && !p.is_empty()
        {
            return PathBuf::from(p);
        }
        PathBuf::from("victory_live.cfg")
    })
}

#[inline]
pub(crate) fn get_u64(key: Key) -> Option<u64> {
    let v = VALUES[key as usize].load(Ordering::Relaxed);
    (v != UNSET).then_some(v)
}

#[inline]
pub(crate) fn get_bool(key: Key) -> Option<bool> {
    get_u64(key).map(|v| v != 0)
}

/// Relative exposure bias in EV (e.g. `-3.0` from `exposure_bias_x10 = -30`).
#[inline]
pub(crate) fn get_exposure_bias_ev() -> Option<f32> {
    get_u64(Key::ExposureBias).map(|raw| (raw as i64 - BIAS_ZERO) as f32 / 10.0)
}

#[inline]
pub(crate) fn extra_skip_gen() -> u64 {
    EXTRA_SKIP_GEN.load(Ordering::Relaxed)
}

/// Returns `(sequence, requested_frames)` for `gpu_profile` triggers.
#[inline]
pub(crate) fn gpu_profile_trigger() -> (u64, u64) {
    let seq = GPU_PROFILE_SEQ.load(Ordering::Acquire);
    let frames = GPU_PROFILE_FRAMES.load(Ordering::Relaxed);
    (seq, frames)
}

pub(crate) fn matches_extra_skip<'a>(names: impl Iterator<Item = &'a str>) -> bool {
    let guard = EXTRA_SKIP.read().unwrap_or_else(|e| e.into_inner());
    if guard.is_empty() {
        return false;
    }
    let collected: Vec<&str> = names.collect();
    matches_patterns(&collected, &guard)
}

fn matches_patterns(names: &[&str], patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    let mut matched_include = false;
    for pat in patterns {
        if let Some(keep) = pat.strip_prefix('!') {
            if !keep.is_empty() && names.iter().any(|sym| sym.contains(keep)) {
                return false;
            }
        } else if pat == "*" || names.iter().any(|sym| sym.contains(pat.as_str())) {
            matched_include = true;
        }
    }
    matched_include
}

fn parse_key(name: &str) -> Option<(Key, bool)> {
    match name {
        "texture_stage_ms" | "VICTORY_TEXTURE_STAGE_MS" => Some((Key::TextureStageMs, false)),
        "texture_catchup" | "VICTORY_TEXTURE_CATCHUP" => Some((Key::TextureCatchup, true)),
        "windows_bar_mb" | "card_windows_mb" | "VICTORY_WINDOWS_BAR_MB" => {
            Some((Key::WindowsBarMb, false))
        }
        "texture_room_pct" | "VICTORY_TEXTURE_ROOM_PERCENT" => Some((Key::TextureRoomPct, false)),
        "texture_sweep_vram_pct" => Some((Key::TextureSweepVramPct, false)),
        "window_idle_ms" => Some((Key::WindowIdleMs, false)),
        "ambient_pct" => Some((Key::AmbientPct, false)),
        "ambient_air_pct" => Some((Key::AmbientAirPct, false)),
        "ambient_reflect_pct" => Some((Key::AmbientReflectPct, false)),
        "ambient_floor_x1000" | "VICTORY_AMBIENT_FLOOR_X1000" => Some((Key::AmbientFloor, false)),
        "hdr_cap" | "VICTORY_HDR_SCRUB_MAX" => Some((Key::HdrCap, false)),
        "exposure_ev_x10" | "exposure_force" | "VICTORY_EXPOSURE_EV_X10" => Some((Key::ExposureForce, false)),
        "exposure_max_ev_x10" | "VICTORY_EXPOSURE_MAX_EV_X10" => Some((Key::ExposureMaxEv, false)),
        "exposure_trace" | "VICTORY_EXPOSURE_TRACE" => Some((Key::ExposureTrace, true)),
        "bury_lag" | "VICTORY_BURY_LAG" => Some((Key::BuryLag, false)),
        "relay_copy" | "VICTORY_RELAY_COPY" => Some((Key::RelayCopy, true)),
        "fetch_check" | "VICTORY_FETCH_CHECK" => Some((Key::FetchCheck, true)),
        "card_steps" | "VICTORY_CARD_STEPS" => Some((Key::CardSteps, false)),
        "gpu_profile" | "VICTORY_GPU_PROFILE" => Some((Key::GpuProfile, false)),
        "exp_skip_submit" | "VICTORY_EXP_SKIP_SUBMIT" => Some((Key::ExpSkipSubmit, false)),
        "exp_skip_draws" | "VICTORY_EXP_SKIP_DRAWS" => Some((Key::ExpSkipDraws, false)),
        "exp_skip_heap_sync" | "VICTORY_EXP_SKIP_HEAP_SYNC" => Some((Key::ExpSkipHeapSync, true)),
        "exp_skip_heap_worker" | "VICTORY_EXP_SKIP_HEAP_WORKER" => Some((Key::ExpSkipHeapWorker, true)),
        "exp_direct_cbv" | "VICTORY_EXP_DIRECT_CBV" => Some((Key::ExpDirectCbv, true)),
        _ => None,
    }
}

fn parse_val(raw: &str, is_bool: bool) -> Option<u64> {
    let s = raw.trim().trim_matches('"');
    if is_bool {
        match s.to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => Some(1),
            "0" | "false" | "off" | "no" => Some(0),
            _ => None,
        }
    } else {
        s.parse::<u64>().ok()
    }
}

fn apply_text(text: &str) -> Vec<String> {
    let mut parsed = [UNSET; COUNT];
    let mut summary = Vec::new();
    let mut extra_skip: Vec<String> = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        if k == "skip_compute" || k == "skip_shaders" || k == "VICTORY_SKIP_COMPUTE_NAMES" {
            for pat in v.trim().trim_matches('"').split(',') {
                let pat = pat.trim();
                if !pat.is_empty() {
                    extra_skip.push(pat.to_owned());
                }
            }
            if !extra_skip.is_empty() {
                summary.push(format!("{k}={}", extra_skip.join(",")));
            }
            continue;
        }
        if k == "exposure_bias_x10" || k == "VICTORY_EXPOSURE_BIAS_X10" {
            if let Ok(val) = v.trim().trim_matches('"').parse::<i64>() {
                let clamped = val.clamp(-100, 100);
                parsed[Key::ExposureBias as usize] = (clamped + BIAS_ZERO) as u64;
                summary.push(format!("{k}={clamped}"));
            }
            continue;
        }
        if let Some((key, is_bool)) = parse_key(k)
            && let Some(val) = parse_val(v, is_bool)
        {
            parsed[key as usize] = val;
            summary.push(format!("{k}={val}"));
        }
    }
    for (slot, val) in VALUES.iter().zip(parsed) {
        slot.store(val, Ordering::Relaxed);
    }
    let gp = parsed[Key::GpuProfile as usize];
    if gp != UNSET && gp > 0 {
        GPU_PROFILE_FRAMES.store(gp, Ordering::Relaxed);
        GPU_PROFILE_SEQ.fetch_add(1, Ordering::Release);
    } else if GPU_PROFILE_FRAMES.load(Ordering::Relaxed) != 0 {
        GPU_PROFILE_FRAMES.store(0, Ordering::Relaxed);
        GPU_PROFILE_SEQ.fetch_add(1, Ordering::Release);
    }
    {
        let mut guard = EXTRA_SKIP.write().unwrap_or_else(|e| e.into_inner());
        if *guard != extra_skip {
            *guard = extra_skip;
            if guard.is_empty() {
                EXTRA_SKIP_GEN.store(0, Ordering::Release);
            } else {
                let next = EXTRA_SKIP_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
                EXTRA_SKIP_GEN.store(next, Ordering::Release);
            }
        }
    }
    summary
}

/// Checks `victory_live.cfg`'s modification time and reloads any changed live
/// overrides. Safe to call frequently (called ~1/s from `host::sweep`).
pub(crate) fn poll() {
    let path = config_path();
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    let Ok(mtime) = meta.modified() else {
        return;
    };
    {
        let mut last = LAST_MTIME.lock().unwrap_or_else(|e| e.into_inner());
        if *last == Some(mtime) {
            return;
        }
        *last = Some(mtime);
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let summary = apply_text(&text);
    tracing::info!(
        path = %path.display(),
        "livecfg reloaded ({} overrides): {}",
        summary.len(),
        summary.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_resets_live_overrides() {
        let applied = apply_text(
            "# comment\n\
             texture_stage_ms = 25\n\
             texture_catchup = on\n\
             windows_bar_mb = 2048\n\
             ambient_pct = 80\n\
             ambient_floor_x1000 = 20\n\
             exposure_bias_x10 = -30\n",
        );
        assert_eq!(applied.len(), 6);
        assert_eq!(get_u64(Key::TextureStageMs), Some(25));
        assert_eq!(get_bool(Key::TextureCatchup), Some(true));
        assert_eq!(get_u64(Key::WindowsBarMb), Some(2048));
        assert_eq!(get_u64(Key::AmbientPct), Some(80));
        assert_eq!(get_u64(Key::AmbientFloor), Some(20));
        assert_eq!(get_exposure_bias_ev(), Some(-3.0));
        assert_eq!(get_u64(Key::BuryLag), None);

        apply_text("texture_stage_ms = 12\n");
        assert_eq!(get_u64(Key::TextureStageMs), Some(12));
        assert_eq!(get_u64(Key::WindowsBarMb), None);
        assert_eq!(get_exposure_bias_ev(), None);
        apply_text("");
    }

    #[test]
    fn extra_skip_supports_allowlist_and_wildcard() {
        let pats: Vec<String> = vec![
            "CS_".into(),
            "!CS_GatherRaymarchedLocalLights".into(),
            "!CS_GenerateShadowMasks_HairOnly".into(),
        ];
        assert!(matches_patterns(&["CS_AerialPerspectiveVolumes_abc"], &pats));
        assert!(!matches_patterns(&["CS_GatherRaymarchedLocalLightsClassified_abc"], &pats));
        assert!(!matches_patterns(&["CS_GenerateShadowMasks_HairOnly_abc"], &pats));
        assert!(!matches_patterns(&["PS_DeferredTextured_abc"], &pats));

        let all_except_ui: Vec<String> = vec!["*".into(), "!PS_UI".into()];
        assert!(matches_patterns(&["PS_DeferredTextured_abc"], &all_except_ui));
        assert!(matches_patterns(&[], &all_except_ui));
        assert!(!matches_patterns(&["VS_UI", "PS_UI_Text"], &all_except_ui));
    }

    #[test]
    fn gpu_profile_trigger_arms_and_disarms() {
        apply_text("");
        let (seq0, frames0) = gpu_profile_trigger();
        assert_eq!(frames0, 0);

        let summary = apply_text("gpu_profile = 10\n");
        assert!(summary.iter().any(|s| s == "gpu_profile=10"));
        let (seq1, frames1) = gpu_profile_trigger();
        assert_eq!(seq1, seq0 + 1);
        assert_eq!(frames1, 10);

        apply_text("# gpu_profile = 10\n");
        let (seq2, frames2) = gpu_profile_trigger();
        assert_eq!(seq2, seq1 + 1);
        assert_eq!(frames2, 0);
    }
}
