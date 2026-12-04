//! Keeps the card's clocks up between submissions (`VICTORY_CARD_AWAKE=1`; off
//! by default). When the main drawing queue (`Q[0]`) drains between submissions,
//! the driver can take the idle gap for a light load and lower SCLK.
//!
//! One group of 64 threads counts on a compute queue, **gated on `Q[0]` being
//! genuinely idle** (via [`queue_busy`] / [`queue_idle`] driven by `CardClock`
//! in `host.rs`). During busy frames (`Q[0]` active), zero dummy dispatches run
//! on `Q[3]` (eliminating the `-0.1..0.3 ms` busy-frame tax). Nothing is sent
//! once no submission has gone out for a quarter of a second. Use
//! `VICTORY_CARD_AWAKE=always` to restore the legacy always-on behavior.

use std::sync::{Condvar, LazyLock, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

/// About 1.2–1.4 ms at full clocks on RX 6800: short enough to overlap minimally
/// when `Q[0]` resumes, long enough to keep SCLK boosted across idle gaps.
const COUNT: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer sum : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    [loop] for (uint i = 0; i < 100000u; i++) x = x * 1664525u + 1013904223u;
    sum.Store(id.x * 4u, x);
}
"#;

/// Quiet this long after the last submission.
const QUIET_MS: u64 = 250;

/// Minimum `Q[0]` idle duration before dispatching an SCLK keep-alive wave
/// (filters sub-200 µs back-to-back submission handoffs).
const IDLE_THRESHOLD_US: u64 = 200;

fn start_instant() -> &'static std::time::Instant {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now)
}

fn now_ms() -> u64 {
    start_instant().elapsed().as_millis() as u64
}

fn now_us() -> u64 {
    start_instant().elapsed().as_micros() as u64
}

/// When a submission was last sent ([`now_ms`] plus one; 0: never).
static LAST: AtomicU64 = AtomicU64::new(0);

/// When `Q[0]` drained idle ([`now_us`].max(1); 0: `Q[0]` currently busy).
static IDLE_SINCE_US: AtomicU64 = AtomicU64::new(0);

/// Wakeup signal for the `victory-card-awake` thread when `Q[0]` transitions to idle.
static WAKE: LazyLock<(Mutex<u64>, Condvar)> = LazyLock::new(|| (Mutex::new(0), Condvar::new()));

fn notify_wake() {
    let mut epoch = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    *epoch = epoch.wrapping_add(1);
    WAKE.1.notify_all();
}

/// Pure decision predicate for [`wanted`] (unit-tested).
fn should_keep_awake(mode: Mode, last_ms: u64, now_ms: u64, idle_since_us: u64, now_us: u64) -> bool {
    if mode == Mode::Off || last_ms == 0 || now_ms + 1 >= last_ms + QUIET_MS {
        return false;
    }
    if mode == Mode::ByTurns && (now_ms / TURN_MS) % 2 != 1 {
        return false;
    }
    if mode == Mode::Always {
        return true;
    }
    idle_since_us != 0 && now_us.saturating_sub(idle_since_us) >= IDLE_THRESHOLD_US
}

fn wanted() -> bool {
    should_keep_awake(
        mode(),
        LAST.load(Ordering::Relaxed),
        now_ms(),
        IDLE_SINCE_US.load(Ordering::Acquire),
        now_us(),
    )
}

/// With `VICTORY_CARD_AWAKE=turns`: this long on, this long off.
const TURN_MS: u64 = 20_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    /// Idle-gated keep-alive (`VICTORY_CARD_AWAKE=1`).
    On,
    /// Legacy continuous keep-alive (`VICTORY_CARD_AWAKE=always`).
    Always,
    /// Idle-gated on and off by turns, to compare in one run.
    ByTurns,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_CARD_AWAKE").as_deref() {
        Ok("1") => Mode::On,
        Ok("always") => Mode::Always,
        Ok("turns") => Mode::ByTurns,
        _ => Mode::Off,
    })
}

/// Marks the main drawing queue (`Q[0]`) as busy so no keep-alive compute work
/// contends with active rendering.
pub(super) fn queue_busy() {
    if IDLE_SINCE_US.load(Ordering::Relaxed) != 0 {
        IDLE_SINCE_US.store(0, Ordering::Release);
    }
}

/// Marks the main drawing queue (`Q[0]`) as idle (`CardClock` caught up to the
/// newest signal) and wakes the keep-alive thread immediately.
pub(super) fn queue_idle() {
    if mode() == Mode::Off {
        return;
    }
    let now = now_us().max(1);
    if IDLE_SINCE_US
        .compare_exchange(0, now, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        notify_wake();
    }
}

/// A submission of the title's goes to `device`'s drawing queue.
pub(super) fn sent(device: &ID3D12Device) {
    if mode() == Mode::Off {
        return;
    }
    queue_busy();
    let now = now_ms();
    let before = LAST.swap(now + 1, Ordering::Relaxed);
    if mode() == Mode::ByTurns && before.saturating_sub(1) / TURN_MS != now / TURN_MS {
        tracing::info!(on = now / TURN_MS % 2 == 1, "the card is kept awake, by turns");
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // Runs as long as the process does.
        std::mem::forget(start(device, wanted));
    });
}

/// The thread that keeps the card busy; it ends when this is dropped.
pub(crate) struct Awake {
    stop: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Awake {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        notify_wake();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Keeps the card of `device` busy while `wanted`.
pub(crate) fn start(device: &ID3D12Device, wanted: impl Fn() -> bool + Send + 'static) -> Option<Awake> {
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (device, ended) = (device.clone(), stop.clone());
    let thread = std::thread::Builder::new()
        .name("victory-card-awake".into())
        .spawn(move || {
            if let Err(e) = run(&device, &wanted, &ended) {
                tracing::warn!(error = %e, "the card is not kept awake");
            }
        })
        .ok()?;
    Some(Awake {
        stop,
        thread: Some(thread),
    })
}

fn run(device: &ID3D12Device, wanted: &dyn Fn() -> bool, stop: &AtomicBool) -> windows::core::Result<()> {
    let code = super::compile(COUNT, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
    // SAFETY: plain object creation; the code lives through the calls, the
    // root signature is inside it. Two closed lists, sent in turn, whose
    // objects live until what was sent last has run.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            ..Default::default()
        })?;
        let mut sum: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut sum,
        )?;
        let sum = sum.ok_or_else(windows::core::Error::empty)?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let mut lists = Vec::new();
        for _ in 0..2 {
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, &pso)?;
            list.SetComputeRootSignature(&root);
            list.SetComputeRootUnorderedAccessView(0, sum.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.Close()?;
            lists.push(Some(list.cast::<ID3D12CommandList>()?));
        }
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let mut value = 0u64;
        let mut result = Ok(());
        let mut wake_epoch = *WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        while !stop.load(Ordering::Acquire) && result.is_ok() {
            if !wanted() {
                let idle_since = IDLE_SINCE_US.load(Ordering::Acquire);
                let wait = if idle_since != 0 {
                    // `Q[0]` just went idle; wake promptly once IDLE_THRESHOLD_US elapses.
                    Duration::from_micros(IDLE_THRESHOLD_US.saturating_sub(now_us().saturating_sub(idle_since)).max(50))
                } else {
                    Duration::from_millis(2)
                };
                let guard = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
                if *guard == wake_epoch && !stop.load(Ordering::Acquire) {
                    let (guard, _) = WAKE.1.wait_timeout(guard, wait).unwrap_or_else(|e| e.into_inner());
                    wake_epoch = *guard;
                } else {
                    wake_epoch = *guard;
                }
                continue;
            }
            // Keep at most one keep-alive dispatch in flight so when `Q[0]`
            // resumes busy work, zero queued follow-up waves contend with it.
            if value >= 1 && fence.GetCompletedValue() < value {
                result = fence.SetEventOnCompletion(value, event);
                if result.is_ok() {
                    WaitForSingleObject(event, 1000);
                    result = device.GetDeviceRemovedReason();
                }
                continue;
            }
            queue.ExecuteCommandLists(&lists[(value % 2) as usize..][..1]);
            value += 1;
            result = queue.Signal(&fence, value);
        }
        if result.is_ok() && fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok() {
            WaitForSingleObject(event, INFINITE);
        }
        let _ = CloseHandle(event);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Card memory the CPU maps holds what the CPU wrote, with the card kept
    /// awake meanwhile; the thread ends when it is let go.
    #[test]
    fn mapped_card_memory_is_written_by_the_cpu_and_read_by_the_card() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let awake = start(&host.device, || true);
        assert!(awake.is_some());
        let Some((buffer, data)) = host.mapped_card_buffer(4096, true) else {
            return;
        };
        let (seen, back) = host.shared_buffer(4096).unwrap();
        // SAFETY: mappings of 4096 bytes; a list, a queue and a fence of the
        // test's own, and nothing is read before the copy has run.
        let read = unsafe {
            for i in 0..4096 {
                data.add(i).write((i * 7 + i / 251) as u8);
            }
            let device = &host.device;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.CopyBufferRegion(&seen, 0, &buffer, 0, 4096);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            // No event: returns when the fence is there.
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            std::slice::from_raw_parts(back, 4096).to_vec()
        };
        assert!(read.iter().enumerate().all(|(i, &b)| b == (i * 7 + i / 251) as u8));
        drop(awake);
    }

    #[test]
    fn idle_gate_suppresses_busy_frames_and_fires_on_idle_gaps() {
        // Off never dispatches.
        assert!(!should_keep_awake(Mode::Off, 100, 100, 1000, 5000));
        // Never submitted (`last == 0`) never dispatches.
        assert!(!should_keep_awake(Mode::On, 0, 100, 1000, 5000));
        // Busy GPU (`idle_since_us == 0`) suppresses dummy CS in idle-gated mode.
        assert!(!should_keep_awake(Mode::On, 100, 110, 0, 110_000));
        // Sub-threshold idle gap (< IDLE_THRESHOLD_US) suppresses dummy CS.
        assert!(!should_keep_awake(Mode::On, 100, 110, 10_000, 10_000 + IDLE_THRESHOLD_US - 1));
        // Idle gap >= IDLE_THRESHOLD_US fires SCLK keep-alive.
        assert!(should_keep_awake(Mode::On, 100, 110, 10_000, 10_000 + IDLE_THRESHOLD_US));
        // Quiet cutoff (>= QUIET_MS since last submit) suppresses dummy CS even when idle.
        assert!(!should_keep_awake(Mode::On, 100, 100 + QUIET_MS, 10_000, 10_000 + IDLE_THRESHOLD_US));
        // Legacy `Always` mode still fires while busy (within QUIET_MS).
        assert!(should_keep_awake(Mode::Always, 100, 110, 0, 110_000));
        assert!(!should_keep_awake(Mode::Always, 100, 100 + QUIET_MS, 0, 500_000));
        // ByTurns honors turn parity and idle gating together.
        assert!(!should_keep_awake(Mode::ByTurns, 100, 100, 10_000, 10_000 + IDLE_THRESHOLD_US));
        assert!(should_keep_awake(Mode::ByTurns, TURN_MS + 100, TURN_MS + 100, 10_000, 10_000 + IDLE_THRESHOLD_US));
        assert!(!should_keep_awake(Mode::ByTurns, TURN_MS + 100, TURN_MS + 100, 0, 10_000 + IDLE_THRESHOLD_US));
    }
}
