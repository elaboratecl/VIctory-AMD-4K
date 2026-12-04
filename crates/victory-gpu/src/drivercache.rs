//! Background working-set trimming for mapped GPU driver shader caches.
//!
//! GPU drivers (notably NVIDIA's `DXCache\*.nvph`) map multi-gigabyte shader
//! cache files into the host process and can retain gigabytes of resident pages
//! in working set after startup/menu compilation goes quiet. Calling
//! `VirtualUnlock` on those committed mapped regions from a low-priority
//! background worker releases the resident pages back to the OS standby/file
//! cache without unmapping them; if the driver reads an unlocked page again,
//! it soft-faults smoothly from the file cache.
//!
//! Default-on (one-shot per session); set `VICTORY_DRIVER_TRIM=0` to disable.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Ignore small index/lock/toc files under 16 MiB so trimming targets real shader caches.
const MIN_CACHE_BYTES: u64 = 16 << 20;
/// Release mapped cache pages in 64 MiB chunks so Windows' process working-set
/// lock is yielded regularly instead of stalling concurrent allocations.
const UNLOCK_CHUNK: usize = 64 << 20;
/// Enforce at least 5 s of pipeline quiet before scanning or unlocking driver cache mappings.
const MIN_QUIET_MS: u64 = 5_000;
/// Cooldown after an empty VA-space scan before another pipeline load triggers a fresh scan.
const EMPTY_WALK_RETRY_MS: u64 = 30_000;
/// Stop scanning VA space for the rest of the session after this many consecutive empty scans.
const MAX_EMPTY_WALKS: u64 = 2;
/// Perform at most two completed driver cache trims per session (once after
/// world entry / second PSO warmup wave, plus one pressure trim with cooldown).
const MAX_TRIMS: u64 = 2;
const TRIM_COOLDOWN_MS: u64 = 60_000;
static LAST_TRIM_MS: AtomicU64 = AtomicU64::new(0);

static KNOWN: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static TRIMMED: AtomicBool = AtomicBool::new(false);
static RUNNING: AtomicBool = AtomicBool::new(false);
static EMPTY_WALKS: AtomicU64 = AtomicU64::new(0);
static NEXT_EMPTY_RETRY_MS: AtomicU64 = AtomicU64::new(0);
static COMPLETED_TRIMS: AtomicU64 = AtomicU64::new(0);
static TRIMS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn effective_quiet_ms(ram_idle_ms: u64) -> u64 {
    ram_idle_ms.max(MIN_QUIET_MS)
}

fn should_trim(completed_trims: u64) -> bool {
    completed_trims < MAX_TRIMS
}

fn driver_trim_enabled(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| v.trim() != "0")
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_DRIVER_TRIM").ok();
        driver_trim_enabled(raw.as_deref())
    })
}

fn is_driver_shader_cache_path(path: &str) -> bool {
    let lower = path.replace('/', "\\").to_ascii_lowercase();
    if lower.contains("host-pipelines") {
        return false;
    }
    if lower.ends_with(".nvph") || lower.ends_with(".dxcache") {
        return true;
    }
    let in_driver_cache_dir = lower.contains("\\nvidia\\dxcache\\")
        || lower.contains("\\amd\\dxcache\\")
        || lower.contains("\\amd\\dxccache\\")
        || lower.contains("\\intel\\shadercache\\")
        || lower.contains("\\d3dscache\\");
    in_driver_cache_dir
        && (lower.ends_with(".nvph")
            || lower.ends_with(".dxcache")
            || lower.ends_with(".parc")
            || lower.ends_with(".bin")
            || lower.ends_with(".db")
            || lower.ends_with(".cache"))
}

fn filter_cache_regions(
    files: impl IntoIterator<Item = (bool, u64, Vec<(usize, usize)>)>,
) -> Vec<(usize, usize)> {
    let mut regions: Vec<(usize, usize)> = files
        .into_iter()
        .filter(|(is_cache, total_bytes, _)| *is_cache && *total_bytes >= MIN_CACHE_BYTES)
        .flat_map(|(_, _, mut regs)| {
            regs.retain(|&(_, len)| len > 0);
            regs
        })
        .collect();
    regions.sort_unstable_by_key(|&(base, _)| base);
    regions
}

fn unlock_slices(regions: &[(usize, usize)], chunk: usize) -> Vec<(usize, usize)> {
    let step = chunk.max(1);
    let mut slices = Vec::new();
    for &(base, len) in regions {
        if len == 0 {
            continue;
        }
        let end = base.saturating_add(len);
        let mut at = base;
        while at < end {
            let remaining = end - at;
            let piece = remaining.min(step);
            slices.push((at, piece));
            at = at.saturating_add(piece);
        }
    }
    slices
}

/// Discovers committed mapped regions belonging to GPU driver shader cache files.
fn regions() -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut files: HashMap<usize, (bool, u64, Vec<(usize, usize)>)> = HashMap::new();
    let mut at = 0usize;
    let mut asked = 0u32;
    loop {
        // SAFETY: `MEMORY_BASIC_INFORMATION` is a plain Win32 struct filled by `VirtualQuery`.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: Output buffer size matches `m`.
        if unsafe { VirtualQuery(at as *const _, &mut m, std::mem::size_of_val(&m)) } == 0 {
            break;
        }
        if m.State == MEM_COMMIT && m.Type == MEM_MAPPED && m.RegionSize > 0 {
            let base = m.AllocationBase as usize;
            let entry = files.entry(base).or_insert_with(|| {
                // SAFETY: Current process handle and allocation base / committed mapped address from `VirtualQuery`.
                let name = unsafe {
                    let mut buf = [0u16; 1024];
                    let mut n = K32GetMappedFileNameW(
                        GetCurrentProcess(),
                        base as *const _,
                        buf.as_mut_ptr(),
                        buf.len() as u32,
                    ) as usize;
                    if n == 0 && (m.BaseAddress as usize) != base {
                        n = K32GetMappedFileNameW(
                            GetCurrentProcess(),
                            m.BaseAddress,
                            buf.as_mut_ptr(),
                            buf.len() as u32,
                        ) as usize;
                    }
                    String::from_utf16_lossy(&buf[..n.min(buf.len())])
                };
                (is_driver_shader_cache_path(&name), 0, Vec::new())
            });
            entry.1 = entry.1.saturating_add(m.RegionSize as u64);
            entry.2.push((m.BaseAddress as usize, m.RegionSize));
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
        asked = asked.wrapping_add(1);
        if asked.is_multiple_of(512) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    filter_cache_regions(files.into_values())
}

fn committed_mapped(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: `MEMORY_BASIC_INFORMATION` is a plain Win32 struct filled by `VirtualQuery`.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: Output buffer size matches `m`.
    let asked = unsafe { VirtualQuery(at as *const _, &mut m, std::mem::size_of_val(&m)) } != 0;
    asked
        && m.State == MEM_COMMIT
        && m.Type == MEM_MAPPED
        && (m.BaseAddress as usize) <= at
        && at.saturating_add(len) <= (m.BaseAddress as usize).saturating_add(m.RegionSize)
}

fn found() -> (Vec<(usize, usize)>, bool) {
    let known = KNOWN.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if !known.is_empty() && known.iter().all(|&(at, len)| committed_mapped(at, len)) {
        return (known, false);
    }
    (regions(), true)
}

#[cfg(feature = "diagnostics")]
fn in_memory(regions: &[(usize, usize)]) -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const PAGE: usize = 4 << 10;
    const STEP: usize = 64 * PAGE;
    let mut present = 0u64;
    let mut mapped = 0u64;
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(4096);
    let ask = |asked: &mut Vec<[usize; 2]>, present: &mut u64| {
        // SAFETY: Valid `PSAPI_WORKING_SET_EX_INFORMATION`-compatible `[usize; 2]` batch
        // for the current process.
        let ok = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                asked.as_mut_ptr().cast(),
                (asked.len() * std::mem::size_of::<[usize; 2]>()) as u32,
            )
        } != 0;
        if ok {
            *present += asked.iter().filter(|a| a[1] & 1 != 0).count() as u64 * STEP as u64;
        }
        asked.clear();
    };
    for &(base, len) in regions {
        mapped = mapped.saturating_add(len as u64);
        let end = base.saturating_add(len);
        let mut at = base;
        while at < end {
            asked.push([at, 0]);
            at = at.saturating_add(STEP);
            if asked.len() == 4096 {
                ask(&mut asked, &mut present);
            }
        }
    }
    if !asked.is_empty() {
        ask(&mut asked, &mut present);
    }
    (present, mapped)
}

struct RunningGuard;

impl Drop for RunningGuard {
    fn drop(&mut self) {
        RUNNING.store(false, Ordering::Release);
    }
}

/// Re-arms background trimming after a pipeline load or creation until the
/// one-shot session trim has completed.
pub(crate) fn loaded() {
    if should_trim(COMPLETED_TRIMS.load(Ordering::Relaxed)) {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

/// Unlocks mapped driver shader cache pages from the process working set once
/// per session on a low-priority background thread after startup pipelines settle.
pub(crate) fn trim() {
    let now_ms = crate::host::now_ms();
    let completed = COMPLETED_TRIMS.load(Ordering::Relaxed);
    if !enabled()
        || TRIMMED.load(Ordering::Relaxed)
        || RUNNING.load(Ordering::Acquire)
        || !should_trim(completed)
        || EMPTY_WALKS.load(Ordering::Relaxed) >= MAX_EMPTY_WALKS
        || now_ms < NEXT_EMPTY_RETRY_MS.load(Ordering::Relaxed)
    {
        return;
    }
    if completed > 0 {
        let low_phys = crate::host::available_physical_ram().is_some_and(|b| b < (512 << 20));
        if !low_phys || now_ms.saturating_sub(LAST_TRIM_MS.load(Ordering::Relaxed)) < TRIM_COOLDOWN_MS {
            return;
        }
    }
    let Some(quiet_ms) = crate::pipeline::quiet_ms() else {
        return;
    };
    let target_ms = effective_quiet_ms(crate::host::ram_idle_ms(crate::host::available_physical_ram()));
    if quiet_ms < target_ms {
        return;
    }
    if RUNNING.swap(true, Ordering::AcqRel) {
        return;
    }
    TRIMMED.store(true, Ordering::Relaxed);
    LAST_TRIM_MS.store(now_ms, Ordering::Relaxed);

    let work = move || {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST,
        };
        let _guard = RunningGuard;
        // SAFETY: Current thread handle is always valid.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };

        let began = std::time::Instant::now();
        let (regions, walked) = found();
        if regions.is_empty() {
            KNOWN.lock().unwrap_or_else(|e| e.into_inner()).clear();
            let empty_count = EMPTY_WALKS.fetch_add(1, Ordering::Relaxed) + 1;
            NEXT_EMPTY_RETRY_MS.store(
                crate::host::now_ms().saturating_add(EMPTY_WALK_RETRY_MS),
                Ordering::Relaxed,
            );
            if empty_count >= MAX_EMPTY_WALKS {
                tracing::info!(
                    "driver shader cache trim: 0 mapped cache regions after {} scans; disabling further VA walks for this session",
                    empty_count
                );
            } else {
                tracing::info!(
                    "driver shader cache trim: 0 mapped cache regions found (will re-check after next pipeline load + {} s cooldown)",
                    EMPTY_WALK_RETRY_MS / 1000
                );
            }
            return;
        }
        EMPTY_WALKS.store(0, Ordering::Relaxed);
        NEXT_EMPTY_RETRY_MS.store(0, Ordering::Relaxed);
        *KNOWN.lock().unwrap_or_else(|e| e.into_inner()) = regions.clone();

        let mapped: u64 = regions.iter().map(|&(_, len)| len as u64).sum();
        #[cfg(feature = "diagnostics")]
        let (before, _) = in_memory(&regions);

        let slices = unlock_slices(&regions, UNLOCK_CHUNK);
        let mut unlocked_chunks = 0usize;
        let mut unlocked_bytes = 0u64;
        let mut aborted = false;
        for (i, &(at, len)) in slices.iter().enumerate() {
            if !TRIMMED.load(Ordering::Relaxed) || crate::pipeline::quiet_ms().is_none() {
                aborted = true;
                break;
            }
            // SAFETY: `[at, at + len)` is a committed `MEM_MAPPED` driver shader cache region.
            // `VirtualUnlock` on unlocked pages fails benignly while trimming resident pages out
            // of the process working set.
            unsafe { VirtualUnlock(at as *const _, len) };
            unlocked_chunks += 1;
            unlocked_bytes = unlocked_bytes.saturating_add(len as u64);
            if i % 2 == 1 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        if !aborted {
            COMPLETED_TRIMS.fetch_add(1, Ordering::Relaxed);
        }

        let ms = began.elapsed().as_millis();
        #[cfg(feature = "diagnostics")]
        {
            let (after, _) = in_memory(&regions);
            let released = before.saturating_sub(after);
            let trims = TRIMS[0].fetch_add(1, Ordering::Relaxed) + 1;
            let total_released = TRIMS[1].fetch_add(released, Ordering::Relaxed) + released;
            tracing::info!(
                "driver shader cache trimmed: {} MB -> {} MB resident of {} MB mapped ({} regions, {} chunks, {} ms, walked={}, aborted={}, trims={}, total_released={} MB)",
                before >> 20,
                after >> 20,
                mapped >> 20,
                regions.len(),
                unlocked_chunks,
                ms,
                walked,
                aborted,
                trims,
                total_released >> 20,
            );
            crate::host::trail(|| {
                format!(
                    "driver shader cache trimmed: {} MB -> {} MB of {} MB mapped ({ms} ms)",
                    before >> 20,
                    after >> 20,
                    mapped >> 20,
                )
            });
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let trims = TRIMS[0].fetch_add(1, Ordering::Relaxed) + 1;
            let _ = TRIMS[1].fetch_add(unlocked_bytes, Ordering::Relaxed);
            tracing::info!(
                "driver shader cache trimmed: {} MB unlocked of {} MB mapped ({} regions, {} chunks, {} ms, walked={}, aborted={}, trims={})",
                unlocked_bytes >> 20,
                mapped >> 20,
                regions.len(),
                unlocked_chunks,
                ms,
                walked,
                aborted,
                trims,
            );
            crate::host::trail(|| {
                format!(
                    "driver shader cache trimmed: {} MB unlocked of {} MB mapped ({ms} ms)",
                    unlocked_bytes >> 20,
                    mapped >> 20,
                )
            });
        }
    };

    if std::thread::Builder::new()
        .name("victory-driver-trim".into())
        .spawn(work)
        .is_err()
    {
        TRIMMED.store(false, Ordering::Relaxed);
        RUNNING.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_trim_defaults_on_one_shot() {
        assert!(driver_trim_enabled(None));
        assert!(driver_trim_enabled(Some("")));
        assert!(driver_trim_enabled(Some("1")));
        assert!(!driver_trim_enabled(Some("0")));
        assert!(!driver_trim_enabled(Some(" 0 ")));
    }

    #[test]
    fn cache_path_matcher_identifies_driver_caches_only() {
        assert!(is_driver_shader_cache_path(
            r"\Device\HarddiskVolume3\Users\Test\AppData\LocalLow\NVIDIA\PerDriverVersion\DXCache\abcd1234.nvph"
        ));
        assert!(is_driver_shader_cache_path(
            r"\Device\HarddiskVolume3\Users\Test\AppData\Local\D3DSCache\fdd168019f5c2672\6F75932F_VEN_10DE.dxcache"
        ));
        assert!(is_driver_shader_cache_path(
            r"C:/Users/Test/AppData/Local/NVIDIA/DXCache/cache.bin"
        ));
        assert!(is_driver_shader_cache_path(
            r"C:\Users\Test\AppData\Local\AMD\DxCache\shader.bin"
        ));
        assert!(is_driver_shader_cache_path(
            r"C:\Users\Test\AppData\Local\AMD\DxcCache\0123456789abcdef.parc"
        ));
        assert!(is_driver_shader_cache_path(
            r"C:\Users\Test\AppData\Local\Intel\ShaderCache\cache.db"
        ));
        assert!(!is_driver_shader_cache_path(
            r"C:\Users\Test\AppData\Local\victory\pipelines\host-pipelines.bin"
        ));
        assert!(!is_driver_shader_cache_path(
            r"C:\Users\Test\AppData\Local\D3DSCache\fdd168019f5c2672\F4EB2D6C.dxcache-shm"
        ));
        assert!(!is_driver_shader_cache_path(
            r"C:\Users\Test\AppData\Local\NVIDIA\DXCache\index.toc"
        ));
        assert!(!is_driver_shader_cache_path(r"C:\Windows\System32\d3d12.dll"));
    }

    #[test]
    fn filter_cache_regions_ignores_small_files_and_sorts_by_address() {
        let filtered = filter_cache_regions([
            (true, 4 << 20, vec![(0x1000, 4 << 20)]),
            (false, 512 << 20, vec![(0x2000, 512 << 20)]),
            (true, 128 << 20, vec![(0x9000_0000, 64 << 20), (0x5000_0000, 64 << 20)]),
        ]);
        assert_eq!(filtered, vec![(0x5000_0000, 64 << 20), (0x9000_0000, 64 << 20)]);
    }

    #[test]
    fn unlock_slices_chunks_large_regions_cleanly() {
        let slices = unlock_slices(&[(0x1000_0000, 150 << 20), (0x8000_0000, 32 << 20)], UNLOCK_CHUNK);
        assert_eq!(
            slices,
            vec![
                (0x1000_0000, 64 << 20),
                (0x1400_0000, 64 << 20),
                (0x1800_0000, 22 << 20),
                (0x8000_0000, 32 << 20),
            ]
        );
    }

    #[test]
    fn effective_quiet_ms_enforces_five_second_floor() {
        assert_eq!(effective_quiet_ms(2_000), 5_000);
        assert_eq!(effective_quiet_ms(5_000), 5_000);
        assert_eq!(effective_quiet_ms(10_000), 10_000);
        assert_eq!(effective_quiet_ms(300_000), 300_000);
    }

    #[test]
    fn trim_stops_after_max_completions() {
        assert!(should_trim(0));
        assert!(should_trim(1));
        assert!(!should_trim(2));
    }
}
