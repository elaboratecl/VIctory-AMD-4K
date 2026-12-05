//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (after [`DEFAULT_FIRST_CHUNK`], then every [`DEFAULT_CHUNK`] words), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Default words before the first handover of a stream (`VICTORY_THIN_FIRST_CHUNK`)
/// so medium command lists begin worker translation earlier while the title still records.
const DEFAULT_FIRST_CHUNK: usize = 128;
/// Default words after which subsequent chunks are handed over (`VICTORY_THIN_CHUNK`).
/// 512 words (~130 calls / ~0.5 ms) yields speculative workers 2x faster to submitted
/// work and reduces tail-chunk stragglers during work-stealing.
const DEFAULT_CHUNK: usize = 512;

#[inline]
fn first_chunk() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_THIN_FIRST_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_FIRST_CHUNK)
            .clamp(32, 16384)
    })
}

#[inline]
fn chunk_size() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_THIN_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_CHUNK)
            .clamp(64, 65536)
    })
}

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    /// Inline upload blocks allocated since the last handover (avoids per-op `Box<Upload>`).
    uploads: Vec<Upload>,
    closed: bool,
    submitted: bool,
    handed_over: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.uploads.clear();
        drop_untranslated_uploads(&self.words);
        self.words.clear();
        self.handed_over = false;
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.handed_over = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn threshold(&self) -> usize {
        if self.handed_over { chunk_size() } else { first_chunk() }
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.reserve(1 + args.len());
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= self.threshold() {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things, without
    /// redundant zero-filling before `memcpy` (only partial trailing padding
    /// bytes of the final word are zeroed).
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let blob_words: usize = blobs.iter().map(|b| b.len().div_ceil(8)).sum();
        let payload_len = args.len() + blob_words;
        self.words.reserve(1 + payload_len);
        self.words.push(op | (payload_len as u64) << 16);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let n_words = blob.len().div_ceil(8);
            if n_words == 0 {
                continue;
            }
            let from = self.words.len();
            // SAFETY: capacity for `from + n_words` was reserved above; every
            // byte in `[0..blob.len())` is overwritten by `copy_nonoverlapping`
            // and any trailing padding bytes in the final `u64` are zeroed first.
            unsafe {
                let dst = self.words.as_mut_ptr().add(from);
                if (blob.len() & 7) != 0 {
                    dst.add(n_words - 1).write(0);
                }
                std::ptr::copy_nonoverlapping(blob.as_ptr(), dst.cast::<u8>(), blob.len());
                self.words.set_len(from + n_words);
            }
        }
        if self.words.len() >= self.threshold() {
            self.hand_over();
        }
    }

    /// Encodes `OMSetRenderTargets` directly into `self.words` in one copy
    /// without an intermediate 360-byte stack buffer.
    fn put_targets(&mut self, count: usize, handles: *const u64, one_range: i32, depth: u64) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let total_records = count + 1;
        let payload_len = 3 + total_records * RECORD;
        self.words.reserve(1 + payload_len);
        let at = self.words.len();
        self.words.push(TARGETS | (payload_len as u64) << 16);
        self.words.push(count as u64);
        let present_idx = self.words.len();
        self.words.push(0);
        self.words.push(u64::from(depth != 0));
        let mut present = 0u64;
        let rec_bytes = size_of::<RtvRecord>();
        let rec_from = self.words.len();
        // SAFETY: capacity for `rec_from + total_records * RECORD` was reserved above.
        unsafe {
            let base = self.words.as_mut_ptr().add(rec_from);
            let write_record = |slot: usize, handle: u64| {
                let dst = base.add(slot * RECORD);
                if handle == 0 {
                    std::ptr::write_bytes(dst, 0, RECORD);
                } else {
                    if (rec_bytes & 7) != 0 {
                        dst.add(RECORD - 1).write(0);
                    }
                    std::ptr::copy_nonoverlapping(handle as *const u8, dst.cast::<u8>(), rec_bytes);
                }
            };
            for i in 0..count {
                // SAFETY: the title passes `count` handles, or the first of a range
                // of views of 128 bytes.
                let handle = if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) };
                present |= u64::from(handle != 0) << i;
                write_record(i, handle);
            }
            write_record(count, depth);
            self.words.set_len(rec_from + total_records * RECORD);
        }
        debug_assert_eq!(self.words.len() - at - 1, payload_len);
        self.words[present_idx] = present;
        if self.words.len() >= self.threshold() {
            self.hand_over();
        }
    }

    /// Moves buffered words into the recording's chunk queue; returns the
    /// recording if this call transitioned `inner.scheduled` from `false` to
    /// `true` and the caller must enqueue it into `READY`.
    fn hand_over_deferred(&mut self) -> Option<Arc<Recording>> {
        let recording = self.recording.as_ref()?;
        if self.words.is_empty() && self.uploads.is_empty() {
            return None;
        }
        self.handed_over = true;
        let fresh = take_words();
        let words = std::mem::replace(&mut self.words, fresh);
        let words_len = words.len();
        CHUNKS.0.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            if !self.uploads.is_empty() {
                inner.uploads.append(&mut self.uploads);
            }
            inner.chunks.push_back(words);
            recording.pending_chunks.store(inner.chunks.len(), Release);
            recording.pending_words.fetch_add(words_len, Release);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        schedule.then(|| recording.clone())
    }

    fn hand_over(&mut self) {
        if let Some(recording) = self.hand_over_deferred() {
            let (to_wake, waiters) = {
                let mut ready = held(&READY);
                if recording.priority.load(Acquire) {
                    ready.push_submitted_back(recording);
                } else {
                    ready.speculative.push_back(recording);
                }
                ready.wake_plan(1)
            };
            notify_workers(to_wake, waiters);
        }
    }

    /// Closes this list and hands over its trailing chunk without acquiring
    /// `READY`, returning `Some(recording)` when the caller must enqueue it.
    fn close_for_submit(&mut self) -> Option<Arc<Recording>> {
        if self.closed {
            return None;
        }
        // Empty recording (only initial `[RESET, pipeline]`, zero commands/uploads recorded):
        // mark complete without allocating a D3D12 `HostList` / `ID3D12CommandAllocator`.
        // Eliminates 600+ idle ~5 MB AMD command allocators created on boot.
        if !self.handed_over && self.words.len() == 2 && self.uploads.is_empty() {
            self.closed = true;
            self.words.clear();
            if let Some(recording) = &self.recording {
                let wake = {
                    let mut inner = held(&recording.inner);
                    inner.closed = true;
                    recording.has_close.store(true, Release);
                    recording.done.store(true, Release);
                    inner.waiters > 0 || inner.waiting_for_back
                };
                if wake {
                    recording.moved.notify_all();
                }
            }
            return None;
        }
        if let Some(recording) = &self.recording {
            self.words.push(CLOSE);
            recording.has_close.store(true, Release);
        }
        self.closed = true;
        self.hand_over_deferred()
    }

    fn close(&mut self) {
        if let Some(recording) = self.close_for_submit() {
            let (to_wake, waiters) = {
                let mut ready = held(&READY);
                if recording.priority.load(Acquire) {
                    ready.push_submitted_back(recording);
                } else {
                    ready.speculative.push_back(recording);
                }
                ready.wake_plan(1)
            };
            notify_workers(to_wake, waiters);
        }
    }
}

/// Cache-line-isolated atomic wrapper preventing cross-core false sharing
/// across 5–6+ concurrent `victory-list-*` workers, title threads, and `victory-submit`.
#[repr(align(64))]
struct CachePadded<T>(T);

/// Mirror of `READY.submitted.len()` updated under the `READY` lock so workers
/// can check lock-free whether priority submitted work is waiting.
static SUBMITTED_READY: CachePadded<AtomicUsize> = CachePadded(AtomicUsize::new(0));

struct ReadyQueue {
    submitted: VecDeque<Arc<Recording>>,
    speculative: VecDeque<Arc<Recording>>,
    /// Number of `victory-list-*` workers currently parked on [`WORK`].
    /// Updated strictly under the [`READY`] lock so producers wake ONLY as many
    /// sleeping workers as newly available recordings and emit 0 wakeups when
    /// all workers are already active.
    waiters: usize,
}

impl ReadyQueue {
    const fn new() -> Self {
        Self {
            submitted: VecDeque::new(),
            speculative: VecDeque::new(),
            waiters: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.submitted.is_empty() && self.speculative.is_empty()
    }

    #[inline]
    fn wake_plan(&self, added: usize) -> (usize, usize) {
        (added.min(self.waiters), self.waiters)
    }

    fn push_submitted_back(&mut self, rec: Arc<Recording>) {
        self.submitted.push_back(rec);
        SUBMITTED_READY.0.store(self.submitted.len(), Release);
    }

    fn push_submitted_front(&mut self, rec: Arc<Recording>) {
        self.submitted.push_front(rec);
        SUBMITTED_READY.0.store(self.submitted.len(), Release);
    }

    fn pop_submitted_front(&mut self) -> Option<Arc<Recording>> {
        let rec = self.submitted.pop_front();
        if rec.is_some() {
            SUBMITTED_READY.0.store(self.submitted.len(), Release);
        }
        rec
    }

    fn remove_submitted(&mut self, idx: usize) -> Option<Arc<Recording>> {
        let rec = self.submitted.remove(idx);
        if rec.is_some() {
            SUBMITTED_READY.0.store(self.submitted.len(), Release);
        }
        rec
    }

    fn pop_next(&mut self) -> Option<Arc<Recording>> {
        self.pop_submitted_front().or_else(|| self.speculative.pop_front())
    }
}

/// Wakes `to_wake` sleeping workers AFTER the caller has released [`READY`],
/// avoiding both lock-convoy wakeups and 6-worker thundering herds.
#[inline]
fn notify_workers(to_wake: usize, waiters: usize) {
    if to_wake == 0 {
        return;
    }
    if to_wake >= waiters && to_wake > 1 {
        WORK.notify_all();
    } else {
        for _ in 0..to_wake {
            WORK.notify_one();
        }
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate (submitted prioritized ahead of speculative).
static READY: Mutex<ReadyQueue> = Mutex::new(ReadyQueue::new());
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed (stripped of `HostList` allocators).
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
const BACKS_MOST: usize = 64;

/// Active worker count translating thin recordings; unbounded during normal
/// operation, throttled during low commit or Shared GPU spikes so 4+ command
/// allocators never expand simultaneously into `E_OUTOFMEMORY`.
static ACTIVE_WORKERS: Mutex<usize> = Mutex::new(0);
static WORKER_DONE: Condvar = Condvar::new();

struct WorkPermit(bool);

impl WorkPermit {
    fn acquire() -> Self {
        let cap = crate::host::recording_concurrency_cap();
        if cap == usize::MAX {
            return WorkPermit(false);
        }
        let mut active = ACTIVE_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        let mut spins = 0u32;
        while *active >= cap && spins < 2 {
            spins += 1;
            let (guard, _) = WORKER_DONE
                .wait_timeout(active, std::time::Duration::from_millis(15))
                .unwrap_or_else(|e| e.into_inner());
            active = guard;
            if *active < crate::host::recording_concurrency_cap() {
                break;
            }
        }
        *active += 1;
        WorkPermit(true)
    }
}

impl Drop for WorkPermit {
    fn drop(&mut self) {
        if self.0 {
            let mut active = ACTIVE_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
            *active = active.saturating_sub(1);
            WORKER_DONE.notify_all();
        }
    }
}

pub(crate) fn trim_backs(keep: usize) {
    let gone: Vec<usize> = {
        let mut backs = held(&BACKS);
        let n = backs.len().saturating_sub(keep);
        backs.drain(..n).collect()
    };
    for ptr in gone {
        // SAFETY: pointers in `BACKS` are owned boxed `List`s.
        unsafe { drop(Box::from_raw(ptr as *mut List)) };
    }
}
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: CachePadded<AtomicU64> = CachePadded(AtomicU64::new(0));
static STATS: CachePadded<[AtomicU64; 4]> = CachePadded([const { AtomicU64::new(0) }; 4]);
/// Chunks stolen by `victory-submit` while waiting on `WAIT_LISTS` (0 extra OS threads).
static STOLEN: CachePadded<AtomicU64> = CachePadded(AtomicU64::new(0));

const WORKER_STATS_FLUSH_CHUNKS: u64 = 16;

thread_local! {
    /// Per-worker batched stats `[calls, us, lists, chunks_since_flush]` to avoid
    /// 6-way cross-core cache-line bouncing on global `STATS`.
    static TLS_STATS: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
}

#[inline]
fn record_stats(calls: u64, us: u64, closed: bool, flush_now: bool) {
    if flush_now {
        STATS.0[0].fetch_add(calls, Relaxed);
        STATS.0[1].fetch_add(us, Relaxed);
        if closed {
            STATS.0[2].fetch_add(1, Relaxed);
        }
        return;
    }
    TLS_STATS.with(|c| {
        let mut s = c.get();
        s[0] += calls;
        s[1] += us;
        s[2] += u64::from(closed);
        s[3] += 1;
        if s[3] >= WORKER_STATS_FLUSH_CHUNKS {
            STATS.0[0].fetch_add(s[0], Relaxed);
            STATS.0[1].fetch_add(s[1], Relaxed);
            if s[2] != 0 {
                STATS.0[2].fetch_add(s[2], Relaxed);
            }
            c.set([0; 4]);
        } else {
            c.set(s);
        }
    });
}

#[inline]
fn has_pending_worker_flush() -> bool {
    TLS_STATS.with(|c| c.get()[3] != 0) || TLS_WORDS.with(|c| !c.borrow().is_empty())
}
#[inline]
fn flush_worker_stats() {
    TLS_STATS.with(|c| {
        let s = c.get();
        if s[3] != 0 {
            STATS.0[0].fetch_add(s[0], Relaxed);
            STATS.0[1].fetch_add(s[1], Relaxed);
            if s[2] != 0 {
                STATS.0[2].fetch_add(s[2], Relaxed);
            }
            c.set([0; 4]);
        }
    });
}

fn submit_steal_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_STEAL").is_none_or(|v| v != "0"))
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Lock-free mirror of `inner.back` (`0` = none yet), written with `Release`
    /// under `inner` lock and read with `Acquire` in [`Self::back`].
    back: AtomicUsize,
    /// Lock-free mirror of `inner.chunks.len()` for bounded head-only final-chunk stealing.
    pending_chunks: AtomicUsize,
    /// Lock-free mirror of total untranslated `u64` words queued in `inner.chunks`
    /// for intra-batch LPT (longest-processing-time-first) worker scheduling.
    pending_words: AtomicUsize,
    /// Set once `CLOSE` has been appended to the final chunk.
    has_close: AtomicBool,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// Marked true when submitted to a queue so `victory-list` prioritizes it ahead of speculative lists.
    priority: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Inline first translated chunk so 1–2 chunk lists avoid heap-allocating `kept`.
    first_kept: Option<Vec<u64>>,
    /// Additional streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// Inline upload blocks handed over from `Front::uploads` (zero `Box<Upload>`).
    uploads: Vec<Upload>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The title needs the open back list for a synchronous host API call.
    waiting_for_back: bool,
    /// Number of callers parked in [`Recording::wait`] on `moved`.
    waiters: u32,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            back: AtomicUsize::new(0),
            pending_chunks: AtomicUsize::new(0),
            pending_words: AtomicUsize::new(0),
            has_close: AtomicBool::new(false),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            priority: AtomicBool::new(false),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// True iff this recording has been closed and has exactly its final chunk
    /// waiting to be translated (safe for bounded stealing by `victory-submit`).
    #[inline]
    fn is_final_chunk_ready(&self) -> bool {
        !self.done() && self.has_close.load(Acquire) && self.pending_chunks.load(Acquire) == 1
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        if self.done() {
            return;
        }
        let mut inner = held(&self.inner);
        inner.waiters = inner.waiters.saturating_add(1);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        inner.waiters = inner.waiters.saturating_sub(1);
    }

    /// The list of ours it went to (null: it was never begun).
    #[inline]
    pub(crate) fn back(&self) -> This {
        self.back.load(Acquire) as This
    }

    /// Translates what there is. Returns `true` iff this worker yielded a
    /// speculative multi-chunk recording early so the worker loop can re-enqueue
    /// it and pop priority `submitted` work under a single `READY` lock.
    fn run(self: &Arc<Self>) -> bool {
        let _permit = WorkPermit::acquire();
        loop {
            let (chunk, back, batch_uploads) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    self.pending_chunks.store(0, Release);
                    self.pending_words.store(0, Release);
                    inner.scheduled = false;
                    let wake = inner.waiting_for_back;
                    drop(inner);
                    if wake {
                        self.moved.notify_all();
                    }
                    return false;
                };
                self.pending_chunks.store(inner.chunks.len(), Release);
                let _ = self.pending_words.fetch_update(AcqRel, Acquire, |cur| {
                    Some(cur.saturating_sub(chunk.len()))
                });
                if inner.back == 0 {
                    let ptr = back_list(self.kind) as usize;
                    inner.back = ptr;
                    self.back.store(ptr, Release);
                }
                let uploads = if inner.uploads.is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut inner.uploads)
                };
                (chunk, inner.back as This, uploads)
            };
            let began = std::time::Instant::now();
            let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
            if !batch_uploads.is_empty() && !self.abandoned.load(Acquire) {
                // SAFETY: `back` is our list; `RESET` (if any in `chunk`) has already run.
                let uploads = unsafe { &(*back.cast::<List>()).uploads };
                held(uploads).extend(batch_uploads);
            }
            record_stats(calls, began.elapsed().as_micros() as u64, closed, false);
            let mut inner = held(&self.inner);
            if closed {
                inner.closed = true;
                let first_kept = inner.first_kept.take();
                let kept = std::mem::take(&mut inner.kept);
                let wake = inner.waiters > 0 || inner.waiting_for_back;
                self.done.store(true, Release);
                drop(inner);
                if wake {
                    self.moved.notify_all();
                }
                crate::queue::line_moved();
                give_back_chunks(chunk, first_kept, kept);
            } else {
                if inner.first_kept.is_none() {
                    inner.first_kept = Some(chunk);
                } else {
                    inner.kept.push(chunk);
                }
                if !inner.chunks.is_empty()
                    && !self.priority.load(Acquire)
                    && SUBMITTED_READY.0.load(Acquire) > 0
                {
                    // Yield speculative multi-chunk translation back to the worker loop
                    // so it re-enqueues `self` and pops priority `submitted` work under
                    // ONE `READY` lock acquisition (0 spurious wakeups).
                    inner.scheduled = true;
                    return true;
                }
            }
        }
    }

    /// Translates a single chunk for `victory-submit` work-stealing, re-queuing
    /// the recording if more chunks remain so `victory-submit` never blocks
    /// behind a multi-chunk list when other submissions become ready.
    fn run_one_chunk(self: &Arc<Self>) -> bool {
        let (chunk, back, batch_uploads) = {
            let mut inner = held(&self.inner);
            let Some(chunk) = inner.chunks.pop_front() else {
                self.pending_chunks.store(0, Release);
                self.pending_words.store(0, Release);
                inner.scheduled = false;
                let wake = inner.waiting_for_back;
                drop(inner);
                if wake {
                    self.moved.notify_all();
                }
                return false;
            };
            self.pending_chunks.store(inner.chunks.len(), Release);
            let _ = self.pending_words.fetch_update(AcqRel, Acquire, |cur| {
                Some(cur.saturating_sub(chunk.len()))
            });
            if inner.back == 0 {
                let ptr = back_list(self.kind) as usize;
                inner.back = ptr;
                self.back.store(ptr, Release);
            }
            let uploads = if inner.uploads.is_empty() {
                Vec::new()
            } else {
                std::mem::take(&mut inner.uploads)
            };
            (chunk, inner.back as This, uploads)
        };
        let began = std::time::Instant::now();
        let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
        if !batch_uploads.is_empty() && !self.abandoned.load(Acquire) {
            // SAFETY: `back` is our list; `RESET` (if any in `chunk`) has already run.
            let uploads = unsafe { &(*back.cast::<List>()).uploads };
            held(uploads).extend(batch_uploads);
        }
        record_stats(calls, began.elapsed().as_micros() as u64, closed, true);
        let mut inner = held(&self.inner);
        if closed {
            inner.closed = true;
            let first_kept = inner.first_kept.take();
            let kept = std::mem::take(&mut inner.kept);
            inner.scheduled = false;
            let wake = inner.waiters > 0 || inner.waiting_for_back;
            self.done.store(true, Release);
            drop(inner);
            if wake {
                self.moved.notify_all();
            }
            crate::queue::line_moved();
            give_back_chunks(chunk, first_kept, kept);
        } else {
            if inner.first_kept.is_none() {
                inner.first_kept = Some(chunk);
            } else {
                inner.kept.push(chunk);
            }
            if !inner.chunks.is_empty() {
                // Re-queue remaining chunks at the front of `submitted` so
                // `victory-list-*` workers finish this blocking list immediately.
                inner.scheduled = true;
                drop(inner);
                let (to_wake, waiters) = {
                    let mut ready = held(&READY);
                    if self.priority.load(Acquire) {
                        ready.push_submitted_front(self.clone());
                    } else {
                        ready.speculative.push_back(self.clone());
                    }
                    ready.wake_plan(1)
                };
                notify_workers(to_wake, waiters);
            } else {
                inner.scheduled = false;
                let wake = inner.waiting_for_back;
                drop(inner);
                if wake {
                    self.moved.notify_all();
                }
            }
        }
        true
    }
}

/// Panic-safe RAII guard that enables `TRANSLATING` on `victory-submit` while
/// executing a stolen chunk so `HOSTED_TLS` and `shadow::HELD` stay warm.
struct TranslatingGuard(bool);

impl TranslatingGuard {
    #[inline]
    fn enter() -> Self {
        Self(TRANSLATING.with(|c| c.replace(true)))
    }
}

impl Drop for TranslatingGuard {
    #[inline]
    fn drop(&mut self) {
        TRANSLATING.with(|c| c.set(self.0));
    }
}

/// Selects a stealable recording from `ready` restricted STRICTLY to blocking
/// head `targets` (preferring the heaviest target whose final chunk is ready
/// first, then the heaviest remaining incomplete blocking target so
/// `run_one_chunk()` drains tail stragglers first). Never falls back to
/// unrelated `ready.submitted` or `ready.speculative` work.
fn select_steal_target(ready: &mut ReadyQueue, targets: &[Arc<Recording>]) -> Option<Arc<Recording>> {
    if targets.is_empty() {
        return None;
    }
    let locate_in_ready = |ready: &ReadyQueue, target: &Arc<Recording>| -> Option<(bool, usize)> {
        if let Some(pos) = ready.submitted.iter().position(|r| Arc::ptr_eq(r, target)) {
            return Some((true, pos));
        }
        if let Some(pos) = ready.speculative.iter().position(|r| Arc::ptr_eq(r, target)) {
            return Some((false, pos));
        }
        None
    };
    let take_located = |ready: &mut ReadyQueue, loc: (bool, usize)| -> Option<Arc<Recording>> {
        if loc.0 {
            ready.remove_submitted(loc.1)
        } else {
            ready.speculative.remove(loc.1)
        }
    };
    // Pass 1: prefer blocking head target whose final chunk is ready (heaviest pending_words first).
    let mut best_final: Option<((bool, usize), usize)> = None;
    for target in targets {
        if target.is_final_chunk_ready()
            && let Some(loc) = locate_in_ready(ready, target)
        {
            let w = target.pending_words.load(Acquire);
            if best_final.is_none_or(|(_, bw)| w > bw) {
                best_final = Some((loc, w));
            }
        }
    }
    if let Some((loc, _)) = best_final {
        return take_located(ready, loc);
    }
    // Pass 2: steal 1 bounded chunk from the heaviest remaining incomplete blocking head target.
    let mut best_multi: Option<((bool, usize), usize)> = None;
    for target in targets {
        if !target.done()
            && let Some(loc) = locate_in_ready(ready, target)
        {
            let w = target.pending_words.load(Acquire);
            if best_multi.is_none_or(|(_, bw)| w > bw) {
                best_multi = Some((loc, w));
            }
        }
    }
    if let Some((loc, _)) = best_multi {
        return take_located(ready, loc);
    }
    None
}

/// Called by `victory-submit` during `WAIT_LISTS`: steals and translates one
/// bounded chunk STRICTLY from blocking head `targets` (preferring final-chunk
/// targets first, never stealing unrelated `ready.submitted` or `ready.speculative`).
pub(crate) fn steal_blocking(targets: &[Arc<Recording>]) -> bool {
    if targets.is_empty() || !submit_steal_on() || !on() {
        return false;
    }
    if crate::host::recording_concurrency_cap() != usize::MAX {
        return false;
    }
    let rec = {
        let mut ready = held(&READY);
        select_steal_target(&mut ready, targets)
    };
    let Some(rec) = rec else {
        return false;
    };
    let _translating = TranslatingGuard::enter();
    if rec.run_one_chunk() {
        STOLEN.0.fetch_add(1, Relaxed);
        true
    } else {
        false
    }
}

/// Drops any TLS caches warmed by `victory-submit` during work-stealing so
/// VRAM/resource refcounts stay accurate for idle eviction.
pub(crate) fn flush_steal_tls() {
    flush_worker_stats();
    TLS_WORDS.with(|c| c.borrow_mut().clear());
    crate::host::flush_retired_tls();
    crate::shadow::let_go_held();
    crate::resource::let_go_hosted_tls();
    crate::descriptor::host::let_go_ephemeral_mru();
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        inner.uploads.clear();
        for chunk in &inner.chunks {
            drop_untranslated_uploads(chunk);
        }
        give_back(
            inner
                .chunks
                .drain(..)
                .chain(inner.first_kept.take())
                .chain(inner.kept.drain(..)),
        );
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS.0[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            // Never park a `HostList` (`ID3D12CommandAllocator`) or `draw::State`
            // (`Arc<Shadow>` refs) inside `BACKS`: recycle any remaining `HostList`
            // to the single bounded `list::IDLE` pool and keep `BACKS` shell-only.
            super::strip_back_host(inner.back as This);
            let limit = if crate::host::emergency_pressure() { 2 } else { BACKS_MOST };
            let mut backs = held(&BACKS);
            if backs.len() < limit {
                backs.push(inner.back);
            } else {
                drop(backs);
                // SAFETY: owned boxed `List`.
                unsafe { drop(Box::from_raw(inner.back as *mut List)) };
            }
        }
    }
}

/// Drops any untranslated boxed `UPLOAD` ops in an abandoned or reset chunk so
/// their `Upload` arena slots return immediately instead of leaking.
fn drop_untranslated_uploads(stream: &[u64]) {
    let mut i = 0;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        if op == UPLOAD && len >= 1 && i + 1 < stream.len() {
            // SAFETY: boxed by `allocate_upload` and never consumed by `translate`.
            drop(unsafe { Box::from_raw(stream[i + 1] as *mut Upload) });
        }
        i += 1 + len;
    }
}

const TLS_WORDS_MAX: usize = 8;
/// Number of word buffers a recording thread pulls from global `WORDS` in one
/// lock acquisition when its TLS pool runs dry (cuts producer `WORDS` locks 4x).
const TLS_REFILL_BATCH: usize = 4;
/// Number of recycled word buffers a translation worker accumulates in TLS
/// before returning the whole batch to global `WORDS` in ONE lock acquisition
/// (fixes producer/consumer TLS asymmetry across 5–6+ workers).
const WORKER_WORDS_BATCH: usize = 8;
const WORDS_POOL_CAP: usize = 1024;

thread_local! {
    /// Per-thread word buffer cache: recording threads bulk-refill here, while
    /// translation workers batch-return completed chunks to global `WORDS`.
    static TLS_WORDS: std::cell::RefCell<Vec<Vec<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_words() -> Vec<u64> {
    if let Some(buf) = TLS_WORDS.with(|c| c.borrow_mut().pop()) {
        return buf;
    }
    let mut pulled: [Option<Vec<u64>>; TLS_REFILL_BATCH] = [const { None }; TLS_REFILL_BATCH];
    let mut got = 0usize;
    {
        let mut words = held(&WORDS);
        while got < TLS_REFILL_BATCH {
            let Some(buf) = words.pop() else {
                break;
            };
            pulled[got] = Some(buf);
            got += 1;
        }
    }
    if got == 0 {
        return Vec::with_capacity(chunk_size() + 256);
    }
    let first = pulled[0].take().unwrap();
    if got > 1 {
        TLS_WORDS.with(|c| {
            let mut tls = c.borrow_mut();
            for slot in &mut pulled[1..got] {
                if let Some(buf) = slot.take()
                    && tls.len() < TLS_WORDS_MAX
                {
                    tls.push(buf);
                }
            }
        });
    }
    first
}

/// Returns all buffered worker chunks in `TLS_WORDS` back to global `WORDS` in
/// one lock acquisition so title threads always find recycled buffers available.
fn flush_worker_words() {
    let batch: Vec<Vec<u64>> = TLS_WORDS.with(|c| {
        let mut tls = c.borrow_mut();
        if tls.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut *tls)
        }
    });
    if batch.is_empty() {
        return;
    }
    let mut words = held(&WORDS);
    let room = WORDS_POOL_CAP.saturating_sub(words.len());
    if room > 0 {
        words.extend(batch.into_iter().take(room));
    }
}

fn give_back_one(mut s: Vec<u64>) {
    let max_cap = 16 * chunk_size();
    if s.capacity() == 0 || s.capacity() > max_cap {
        return;
    }
    s.clear();
    if translating() {
        let flush = TLS_WORDS.with(|c| {
            let mut tls = c.borrow_mut();
            tls.push(s);
            if tls.len() >= WORKER_WORDS_BATCH {
                Some(std::mem::take(&mut *tls))
            } else {
                None
            }
        });
        if let Some(batch) = flush {
            let mut words = held(&WORDS);
            let room = WORDS_POOL_CAP.saturating_sub(words.len());
            if room > 0 {
                words.extend(batch.into_iter().take(room));
            }
        }
        return;
    }
    let spilled = TLS_WORDS.with(|c| {
        let mut tls = c.borrow_mut();
        if tls.len() < TLS_WORDS_MAX {
            tls.push(s);
            None
        } else {
            Some(s)
        }
    });
    if let Some(s) = spilled {
        let mut words = held(&WORDS);
        if words.len() < WORDS_POOL_CAP {
            words.push(s);
        }
    }
}

/// Returns all completed chunks of a closed recording (`chunk`, `first_kept`,
/// `kept`) in a single batched pass instead of up to 3 separate `WORDS` locks.
fn give_back_chunks(chunk: Vec<u64>, first_kept: Option<Vec<u64>>, kept: Vec<Vec<u64>>) {
    if first_kept.is_none() && kept.is_empty() {
        give_back_one(chunk);
    } else {
        give_back(std::iter::once(chunk).chain(first_kept).chain(kept));
    }
}

fn give_back(streams: impl IntoIterator<Item = Vec<u64>>) {
    let max_cap = 16 * chunk_size();
    if translating() {
        let flush = TLS_WORDS.with(|c| {
            let mut tls = c.borrow_mut();
            for mut s in streams {
                if s.capacity() == 0 || s.capacity() > max_cap {
                    continue;
                }
                s.clear();
                tls.push(s);
            }
            if tls.len() >= WORKER_WORDS_BATCH {
                Some(std::mem::take(&mut *tls))
            } else {
                None
            }
        });
        if let Some(batch) = flush {
            let mut words = held(&WORDS);
            let room = WORDS_POOL_CAP.saturating_sub(words.len());
            if room > 0 {
                words.extend(batch.into_iter().take(room));
            }
        }
        return;
    }
    let mut spill = None;
    for mut s in streams {
        if s.capacity() == 0 || s.capacity() > max_cap {
            continue;
        }
        s.clear();
        let overflow = TLS_WORDS.with(|c| {
            let mut tls = c.borrow_mut();
            if tls.len() < TLS_WORDS_MAX {
                tls.push(s);
                None
            } else {
                Some(s)
            }
        });
        if let Some(s) = overflow {
            let words = spill.get_or_insert_with(|| held(&WORDS));
            if words.len() < WORDS_POOL_CAP {
                words.push(s);
            }
        }
    }
}

/// Drops excess pooled thin-list word buffers under host pressure.
pub(crate) fn trim_words(keep: usize) {
    let gone: Vec<Vec<u64>> = {
        let mut words = held(&WORDS);
        if words.len() <= keep {
            return;
        }
        words.split_off(keep)
    };
    drop(gone);
}

/// A shell list of ours with `host: None` (`RESET` immediately acquires a
/// pooled `HostList` from `fresh_list()`).
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    Box::into_raw(super::boxed_no_host(kind)).cast_const().cast()
}

thread_local! {
    /// True on `victory-list-*` command-list translation threads.
    static TRANSLATING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current thread is one of our `victory-list-*` translation workers.
#[inline]
pub(crate) fn translating() -> bool {
    TRANSLATING.with(|c| c.get())
}

static TLS_FLUSH_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Requests `victory-list` workers to drop their warm TLS caches before the
/// next sweep check so idle eviction sees true refcounts without thrashing
/// caches on every inter-wave pause.
pub(crate) fn request_tls_flush() {
    TLS_FLUSH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Current TLS flush epoch bumped by [`request_tls_flush`].
#[inline]
pub(crate) fn tls_flush_epoch() -> u64 {
    TLS_FLUSH_EPOCH.load(std::sync::atomic::Ordering::Relaxed)
}

fn start() {
    let threads = std::env::var("VICTORY_THIN_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8usize).clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            TRANSLATING.with(|c| c.set(true));
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            let mut tls_warm = false;
            let mut seen_epoch = TLS_FLUSH_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
            let flush_tls = |warm: &mut bool| {
                TLS_WORDS.with(|c| c.borrow_mut().clear());
                crate::shadow::let_go_held();
                crate::resource::let_go_hosted_tls();
                crate::descriptor::host::let_go_ephemeral_mru();
                *warm = false;
            };
            let mut yielded: Option<Arc<Recording>> = None;
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    let mut wake_after = (0usize, 0usize);
                    if let Some(prev) = yielded.take() {
                        if prev.priority.load(Acquire) {
                            ready.push_submitted_front(prev);
                        } else {
                            ready.speculative.push_back(prev);
                        }
                        wake_after = ready.wake_plan(1);
                    }
                    loop {
                        let next = ready.pop_next();
                        match next {
                            Some(r) => {
                                let (to_wake, waiters) = if wake_after.0 > 0 && !ready.is_empty() {
                                    wake_after
                                } else {
                                    (0, 0)
                                };
                                drop(ready);
                                notify_workers(to_wake, waiters);
                                break r;
                            }
                            None => {
                                // Flush batched worker stats and recycled word chunks before
                                // parking (only drops/reacquires READY when something is buffered).
                                if has_pending_worker_flush() {
                                    drop(ready);
                                    flush_worker_stats();
                                    flush_worker_words();
                                    ready = held(&READY);
                                    if let Some(r) = ready.pop_next() {
                                        break r;
                                    }
                                }
                                if tls_warm {
                                    ready.waiters += 1;
                                    let (r, wait_res) = WORK
                                        .wait_timeout(ready, std::time::Duration::from_secs(2))
                                        .unwrap_or_else(|e| e.into_inner());
                                    ready = r;
                                    ready.waiters -= 1;
                                    let cur = TLS_FLUSH_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
                                    if cur == seen_epoch && (!ready.is_empty() || !wait_res.timed_out()) {
                                        continue;
                                    }
                                    seen_epoch = cur;
                                    drop(ready);
                                    flush_tls(&mut tls_warm);
                                    ready = held(&READY);
                                    if !ready.is_empty() {
                                        continue;
                                    }
                                }
                                ready.waiters += 1;
                                ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner());
                                ready.waiters -= 1;
                            }
                        }
                    }
                };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())) {
                    Ok(true) => {
                        yielded = Some(recording);
                    }
                    Ok(false) => {}
                    Err(_) => {
                        crate::host::fail(format_args!("a thread that translates lists panicked"));
                    }
                }
                tls_warm = true;
                let cur = TLS_FLUSH_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
                if cur != seen_epoch {
                    seen_epoch = cur;
                    flush_worker_stats();
                    flush_tls(&mut tls_warm);
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// Enqueues/promotes a single `ExecuteCommandLists` batch into `ready.submitted`
/// ordered by descending `pending_words` (LPT makespan scheduling) so heavy
/// lists start on workers first and never become tail stragglers, while leaving
/// the caller's D3D12 execution slice `out` in exact original submission order.
///
/// Snapshots `pending_words` ONCE per item before sorting so concurrent
/// `victory-list-*` decrements can never violate strict weak ordering inside
/// Rust's sort comparator.
fn enqueue_submitted_lpt(ready: &mut ReadyQueue, out: &[Arc<Recording>], newly_scheduled: &[bool]) -> usize {
    let n = out.len();
    if n == 0 {
        return 0;
    }
    let mut idx_stack = [(0usize, 0usize); 32];
    let mut idx_heap = Vec::new();
    let order: &mut [(usize, usize)] = if n <= idx_stack.len() {
        for (i, slot) in idx_stack[..n].iter_mut().enumerate() {
            *slot = (i, out[i].pending_words.load(Acquire));
        }
        &mut idx_stack[..n]
    } else {
        idx_heap.reserve(n);
        for (i, rec) in out.iter().enumerate() {
            idx_heap.push((i, rec.pending_words.load(Acquire)));
        }
        &mut idx_heap[..]
    };
    if n > 1 {
        // Strict total order on immutable snapshots: descending pending_words,
        // ties broken by ascending original submission index.
        order.sort_unstable_by(|&(ai, aw), &(bi, bw)| bw.cmp(&aw).then_with(|| ai.cmp(&bi)));
    }
    let mut added = 0usize;
    for &(i, _) in order.iter() {
        let rec = &out[i];
        if newly_scheduled[i] {
            ready.push_submitted_back(rec.clone());
            added += 1;
        } else if let Some(pos) = ready
            .speculative
            .iter()
            .position(|r| Arc::ptr_eq(r, rec))
        {
            if let Some(promoted) = ready.speculative.remove(pos) {
                ready.push_submitted_back(promoted);
                added += 1;
            }
        }
    }
    added
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out). Marks all recordings priority and promotes/enqueues them into
/// `READY.submitted` in LPT order (heaviest list first within the batch) under
/// a single `READY` lock, while returning recordings in exact D3D12 submission order.
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    let mut out: Vec<Arc<Recording>> = Vec::with_capacity(lists.len());
    let mut sched_stack = [false; 32];
    let mut sched_heap: Vec<bool> = Vec::new();
    let use_heap = lists.len() > sched_stack.len();
    if use_heap {
        sched_heap.reserve(lists.len());
    }
    for &l in lists {
        if l.is_null() {
            continue;
        }
        // SAFETY: the title passes its lists, which nobody records into now.
        let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
        if let Some(rec) = &front.recording {
            rec.priority.store(true, Release);
        }
        let schedule = front.close_for_submit().is_some();
        front.submitted = true;
        if let Some(rec) = front.recording.clone() {
            let idx = out.len();
            out.push(rec);
            if use_heap {
                sched_heap.push(schedule);
            } else {
                sched_stack[idx] = schedule;
            }
        }
    }
    if !out.is_empty() {
        let newly_scheduled = if use_heap { &sched_heap[..] } else { &sched_stack[..out.len()] };
        let (to_wake, waiters) = {
            let mut ready = held(&READY);
            let added = enqueue_submitted_lpt(&mut ready, &out, newly_scheduled);
            ready.wake_plan(added)
        };
        notify_workers(to_wake, waiters);
    }
    Arc::from(out)
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.0.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    let stolen = STOLEN.0.swap(0, Relaxed) as f64 / frames;
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces (stolen {:.1}); left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.0.swap(0, Relaxed) as f64 / frames,
        stolen,
        s[3]
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Lets a host API record at the current position of the title's open list.
/// The caller is the sole writer of this list until its API call returns.
/// Only preceding chunks of this recording have to finish translation.
pub(crate) fn for_external(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    if super::host_list(this).is_some() {
        return Some(this);
    }
    let front = front(this);
    if front.closed {
        return None;
    }
    front.hand_over();
    let recording = front.recording.as_ref()?;
    let mut inner = held(&recording.inner);
    if inner.scheduled {
        inner.waiting_for_back = true;
        inner = recording.moved.wait_while(inner, |i| i.scheduled).unwrap_or_else(|e| e.into_inner());
        inner.waiting_for_back = false;
    }
    (inner.back != 0).then_some(inner.back as This)
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: generates the opcode
/// discriminant (`Plain`), dense `u64` match constants (`plain_op`), and the
/// title-facing `extern "system"` recording thunks.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        #[allow(clippy::upper_case_acronyms)]
        mod plain_op {
            use super::Plain;
            $(pub(super) const $op: u64 = Plain::$op as u64;)*
        }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
const BUILD_RTAS: u64 = after(17);
const REHYDRATE_RTAS: u64 = after(18);
const COPY_RTAS: u64 = after(19);

impl Front {
    /// Encodes a `BUILD_RTAS` or `REHYDRATE_RTAS` op with its cloned `RawGeometryDesc` slice into `self.words`.
    fn put_rtas_build(
        &mut self,
        op: u64,
        hdr: &crate::rtas::EncodedRtasBuildHeader,
        geoms: &[crate::rtas::RawGeometryDesc],
    ) {
        let geom_count = geoms.len() as u32;
        let args = [
            hdr.dest_va,
            hdr.src_va,
            hdr.scratch_va,
            hdr.instance_descs_va,
            u64::from(hdr.kind) | (u64::from(hdr.flags) << 32),
            u64::from(hdr.num_descs) | (u64::from(geom_count) << 32),
        ];
        self.put_with(op, &args, &[bytes_of(geoms.as_ptr(), geoms.len())]);
    }

    /// Encodes a `COPY_RTAS` op into `self.words`.
    fn put_rtas_copy(&mut self, dest: u64, src: u64, mode: u32) {
        self.put(COPY_RTAS, &[dest, src, u64::from(mode)]);
    }
}

/// Decodes a `BUILD_RTAS` / `REHYDRATE_RTAS` payload slice from a thin stream chunk.
fn decode_rtas_build(
    w: &[u64],
) -> Option<(crate::rtas::EncodedRtasBuildHeader, &[crate::rtas::RawGeometryDesc])> {
    if w.len() < 6 {
        return None;
    }
    let geom_count = (w[5] >> 32) as usize;
    let geom_words = (geom_count * size_of::<crate::rtas::RawGeometryDesc>()).div_ceil(8);
    if w.len() < 6 + geom_words {
        return None;
    }
    let hdr = crate::rtas::EncodedRtasBuildHeader {
        dest_va: w[0],
        src_va: w[1],
        scratch_va: w[2],
        instance_descs_va: w[3],
        kind: w[4] as u32,
        flags: (w[4] >> 32) as u32,
        num_descs: w[5] as u32,
        geom_count: geom_count as u32,
    };
    let geoms = if geom_count == 0 {
        &[][..]
    } else {
        // SAFETY: `RawGeometryDesc` is 56B (7 u64s, align 8), serialized contiguously at `w[6..]`.
        unsafe {
            std::slice::from_raw_parts(
                w[6..].as_ptr().cast::<crate::rtas::RawGeometryDesc>(),
                geom_count,
            )
        }
    };
    Some((hdr, geoms))
}

/// Enqueues `BUILD_RTAS` or `REHYDRATE_RTAS` into `Front::words` (`VICTORY_THIN=1`) so thin
/// workers replay it in exact submission order, or executes directly on `HostList` (`VICTORY_THIN=0`).
pub(crate) fn enqueue_build_rtas(
    this: This,
    hdr: &crate::rtas::EncodedRtasBuildHeader,
    geoms: &[crate::rtas::RawGeometryDesc],
    rehydrate: bool,
) {
    if this.is_null() {
        return;
    }
    if let Some(hl) = super::host_list(this) {
        crate::rtas::execute_build_rtas(hl, hdr, geoms, rehydrate);
        return;
    }
    let op = if rehydrate { REHYDRATE_RTAS } else { BUILD_RTAS };
    front(this).put_rtas_build(op, hdr, geoms);
}

/// Enqueues `COPY_RTAS` into `Front::words` (`VICTORY_THIN=1`) or executes directly (`VICTORY_THIN=0`).
pub(crate) fn enqueue_copy_rtas(this: This, dest: u64, src: u64, mode: u32) {
    if this.is_null() {
        return;
    }
    if let Some(hl) = super::host_list(this) {
        crate::rtas::execute_copy_rtas(hl, dest, src, mode);
        return;
    }
    front(this).put_rtas_copy(dest, src, mode);
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
#[inline(always)]
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
#[inline(always)]
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.uploads.push(block);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
/// Diagnostic probe #5: live composition of Enhanced Barrier `+0x490` calls
/// `[calls, global_groups, texture_groups, buffer_groups, other_groups]`.
static BARRIER_GROUPS_HIST: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn take_barrier_groups_hist() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| BARRIER_GROUPS_HIST[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Summary bits returned by [`classify_barrier_groups`].
pub(super) const BG_NEED_GLOBAL_UAV: u64 = 1;
pub(super) const BG_NEED_SYNCED: u64 = 2;
/// Fail-closed flag: resource identities could not be resolved exhaustively
/// (global barrier, unknown group type, null/unresolved `pResource`, invalid
/// buffer slice, or inline key overflow). Disables disjoint-UAV elision.
pub(super) const BG_RES_OPAQUE: u64 = 4;
/// One or more Pool-2 aliased `UNDEFINED` acquire texture barriers were
/// preserved and appended after `buf_va` in the `BARRIER_GROUPS` stream.
pub(super) const BG_HAS_POOL2_ACQUIRE: u64 = 8;

/// Inline capacity for capture-time resolved host texture pointers and title
/// buffer VA intervals serialized per `+0x490` call.
pub(super) const MAX_BG_TEX: usize = 8;
pub(super) const MAX_BG_BUF: usize = 8;
/// Inline capacity for preserved Pool-2 aliased `UNDEFINED` acquire barriers
/// serialized per `+0x490` call when `VICTORY_POOL2_ALIAS=1`.
pub(super) const MAX_BG_POOL2: usize = 16;

/// One preserved Pool-2 aliased texture acquire barrier (`LayoutBefore == UNDEFINED`
/// or `SyncBefore == NONE && AccessBefore == NO_ACCESS`) captured from `+0x490`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Pool2AcquireEntry {
    /// Title `ID3D12Resource*` (`This`) — resolved to `Arc<HostTexture>` on translate.
    pub(crate) resource: usize,
    /// Target legacy `D3D12_RESOURCE_STATES` derived from `LayoutAfter`/`AccessAfter`.
    pub(crate) after_state: u32,
}

/// Homogeneous split-group buckets inside a `+0x490` `Barrier` call so
/// exclusive writes (`RT` / `COPY_DEST` / `DSW` / `RESOLVE_DEST`) never poison
/// pure-CS `UAV` into `SYNC_ALL + COMMON`.
pub(super) const BUCKET_UAV_SHADING: usize = 0;
pub(super) const BUCKET_COPY_DEST: usize = 1;
pub(super) const BUCKET_RENDER_TARGET: usize = 2;
pub(super) const BUCKET_OTHER: usize = 3;

/// One homogeneous synchronization bucket inside a `+0x490` `Barrier` call.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct BarrierBucket {
    pub(crate) active: bool,
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) acc_before: u32,
    pub(crate) acc_after: u32,
}

/// Parsed split-group synchronization summary + capture-time resolved resource
/// identities of one `+0x490` `Barrier(count, groups)` call.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct BarrierSummary {
    pub(super) flags: u64,
    pub(super) buckets: [BarrierBucket; 4],
    pub(super) tex_ptrs: [usize; MAX_BG_TEX],
    pub(super) tex_len: u8,
    pub(super) buf_va: [(u64, u64); MAX_BG_BUF],
    pub(super) buf_len: u8,
    pub(super) pool2_acquires: [Pool2AcquireEntry; MAX_BG_POOL2],
    pub(super) pool2_len: u8,
}

impl BarrierSummary {
    pub(super) fn conservative() -> Self {
        let mut s = Self {
            flags: BG_NEED_GLOBAL_UAV | BG_NEED_SYNCED | BG_RES_OPAQUE,
            ..Default::default()
        };
        s.buckets[BUCKET_OTHER] = BarrierBucket {
            active: true,
            sync_before: 0,
            sync_after: 0,
            acc_before: 0,
            acc_after: 0,
        };
        s
    }

    pub(super) fn tex_slice(&self) -> &[usize] {
        &self.tex_ptrs[..(self.tex_len as usize).min(MAX_BG_TEX)]
    }

    pub(super) fn buf_slice(&self) -> &[(u64, u64)] {
        &self.buf_va[..(self.buf_len as usize).min(MAX_BG_BUF)]
    }

    pub(super) fn pool2_slice(&self) -> &[Pool2AcquireEntry] {
        &self.pool2_acquires[..(self.pool2_len as usize).min(MAX_BG_POOL2)]
    }

    pub(super) fn bucket_mask(&self) -> u8 {
        let mut m = 0u8;
        for (i, b) in self.buckets.iter().enumerate() {
            if b.active {
                m |= 1u8 << i;
            }
        }
        m
    }
}

/// Summarizes `count` `D3D12_BARRIER_GROUP` entries into split homogeneous
/// sync/access buckets plus optional capture-time resolved host texture
/// pointers and title buffer VA intervals (never raw title `pResource`).
/// Pure non-UAV layout transitions (`RENDER_TARGET -> SHADER_RESOURCE`, etc.)
/// are already handled by `list::ensure_state` and skip the GPU barrier.
#[cfg(test)]
pub(super) fn classify_barrier_groups(count: u32, groups: *const u8) -> BarrierSummary {
    classify_barrier_groups_with(count, groups, true)
}

pub(super) fn classify_barrier_groups_with(
    count: u32,
    groups: *const u8,
    resolve_keys: bool,
) -> BarrierSummary {
    classify_barrier_groups_full(count, groups, resolve_keys, crate::resource::pool2_alias_enabled())
}

pub(super) fn classify_barrier_groups_full(
    count: u32,
    groups: *const u8,
    resolve_keys: bool,
    pool2_alias: bool,
) -> BarrierSummary {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;
    const _: () = assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, LayoutBefore) == 16);
    const _: () = assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, LayoutAfter) == 20);
    const _: () = assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource) == 24);
    const _: () = assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, Flags) == 56);
    const _: () = assert!(std::mem::offset_of!(D3D12_BUFFER_BARRIER, pResource) == 16);
    const _: () = assert!(std::mem::offset_of!(D3D12_BUFFER_BARRIER, Offset) == 24);
    const _: () = assert!(std::mem::offset_of!(D3D12_BUFFER_BARRIER, Size) == 32);

    if count == 0 {
        return BarrierSummary::default();
    }
    if groups.is_null() {
        return BarrierSummary::conservative();
    }
    const ACCESS_RT: u32 = D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32;
    const ACCESS_UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    const ACCESS_DSW: u32 = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
    const ACCESS_COPY_DEST: u32 = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
    const ACCESS_RES_DEST: u32 = D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32;
    const ACCESS_EXCL_WRITE: u32 = ACCESS_RT | ACCESS_DSW | ACCESS_COPY_DEST | ACCESS_RES_DEST;
    const ACCESS_INDIRECT: u32 = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32;
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    const LAYOUT_UNDEFINED: u32 = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
    const SYNC_SHADING_OR_ALL: u32 = (D3D12_BARRIER_SYNC_ALL.0
        | D3D12_BARRIER_SYNC_DRAW.0
        | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
        | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
        | D3D12_BARRIER_SYNC_RAYTRACING.0
        | D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0) as u32;
    const SYNC_COPY: u32 = D3D12_BARRIER_SYNC_COPY.0 as u32;

    #[derive(Clone, Copy, Default)]
    struct BucketAcc {
        active: bool,
        sync_b: u32,
        sync_a: u32,
        acc_b: u32,
        acc_a: u32,
        any_common_b: bool,
        any_common_a: bool,
    }
    impl BucketAcc {
        #[inline]
        fn push(&mut self, sb: u32, sa: u32, ab: u32, aa: u32) {
            self.active = true;
            self.sync_b |= sb;
            self.sync_a |= sa;
            if ab == 0 {
                self.any_common_b = true;
            } else {
                self.acc_b |= ab;
            }
            if aa == 0 {
                self.any_common_a = true;
            } else {
                self.acc_a |= aa;
            }
        }
        #[inline]
        fn finish(self) -> BarrierBucket {
            BarrierBucket {
                active: self.active,
                sync_before: self.sync_b,
                sync_after: self.sync_a,
                acc_before: if self.any_common_b { 0 } else { self.acc_b },
                acc_after: if self.any_common_a { 0 } else { self.acc_a },
            }
        }
    }

    let mut flags = 0u64;
    let mut accs = [BucketAcc::default(); 4];
    let mut tex_ptrs = [0usize; MAX_BG_TEX];
    let mut tex_len = 0usize;
    let mut buf_va = [(0u64, 0u64); MAX_BG_BUF];
    let mut buf_len = 0usize;
    let mut pool2_acquires = [Pool2AcquireEntry::default(); MAX_BG_POOL2];
    let mut pool2_len = 0usize;
    let mut counts = [0u64; 4];

    let push_pool2 = |resource: usize,
                      after_state: u32,
                      pool2_acquires: &mut [Pool2AcquireEntry; MAX_BG_POOL2],
                      pool2_len: &mut usize,
                      flags: &mut u64| {
        if resource == 0 {
            return;
        }
        let entry = Pool2AcquireEntry {
            resource,
            after_state,
        };
        if pool2_acquires[..*pool2_len].contains(&entry) {
            return;
        }
        if *pool2_len < MAX_BG_POOL2 {
            pool2_acquires[*pool2_len] = entry;
            *pool2_len += 1;
            *flags |= BG_HAS_POOL2_ACQUIRE;
        }
    };

    let push_tex = |raw: usize, tex_ptrs: &mut [usize; MAX_BG_TEX], tex_len: &mut usize, flags: &mut u64| {
        if raw == 0 {
            *flags |= BG_RES_OPAQUE;
            return;
        }
        if tex_ptrs[..*tex_len].contains(&raw) {
            return;
        }
        if *tex_len < MAX_BG_TEX {
            tex_ptrs[*tex_len] = raw;
            *tex_len += 1;
        } else {
            *flags |= BG_RES_OPAQUE;
        }
    };

    let push_buf = |start: u64, end: u64, buf_va: &mut [(u64, u64); MAX_BG_BUF], buf_len: &mut usize, flags: &mut u64| {
        if end <= start {
            *flags |= BG_RES_OPAQUE;
            return;
        }
        if buf_va[..*buf_len].contains(&(start, end)) {
            return;
        }
        if *buf_len < MAX_BG_BUF {
            buf_va[*buf_len] = (start, end);
            *buf_len += 1;
        } else {
            *flags |= BG_RES_OPAQUE;
        }
    };

    for i in 0..(count as usize) {
        // D3D12_BARRIER_GROUP (16 B): `{ Type: u32, NumBarriers: u32, pBarriers: *const u8 }`.
        // SAFETY: title passed `count` valid D3D12_BARRIER_GROUP entries.
        let gp = unsafe { groups.add(i * 16) };
        let ty = unsafe { (gp as *const u32).read_unaligned() };
        let num = unsafe { (gp.add(4) as *const u32).read_unaligned() } as usize;
        let ptr = unsafe { (gp.add(8) as *const usize).read_unaligned() } as *const u8;
        let bucket = match ty {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 3,
        };
        counts[bucket] += 1;
        if num == 0 {
            continue;
        }
        if ptr.is_null() {
            flags |= BG_NEED_GLOBAL_UAV | BG_NEED_SYNCED | BG_RES_OPAQUE;
            accs[BUCKET_OTHER].push(
                D3D12_BARRIER_SYNC_ALL.0 as u32,
                D3D12_BARRIER_SYNC_ALL.0 as u32,
                0,
                0,
            );
            continue;
        }
        match ty {
            0 => {
                // GLOBAL barrier = 16 B (`D3D12_GLOBAL_BARRIER`): `{ SyncBefore, SyncAfter, AccessBefore, AccessAfter }`.
                let stride = size_of::<D3D12_GLOBAL_BARRIER>();
                for j in 0..num {
                    // SAFETY: `ptr` points to `num` D3D12_GLOBAL_BARRIER entries.
                    let bp = unsafe { ptr.add(j * stride) };
                    let sb = unsafe { (bp as *const u32).read_unaligned() };
                    let sa = unsafe { (bp.add(4) as *const u32).read_unaligned() };
                    let ab = unsafe { (bp.add(8) as *const u32).read_unaligned() };
                    let aa = unsafe { (bp.add(12) as *const u32).read_unaligned() };
                    flags |= BG_NEED_GLOBAL_UAV | BG_NEED_SYNCED | BG_RES_OPAQUE;
                    let bidx = if (ab & ACCESS_EXCL_WRITE) == 0 && (aa & ACCESS_EXCL_WRITE) == 0 {
                        BUCKET_UAV_SHADING
                    } else if (ab & ACCESS_COPY_DEST) != 0 && (aa & ACCESS_EXCL_WRITE) == 0 {
                        BUCKET_COPY_DEST
                    } else if ab == ACCESS_RT && (aa & ACCESS_EXCL_WRITE) == 0 {
                        BUCKET_RENDER_TARGET
                    } else {
                        BUCKET_OTHER
                    };
                    accs[bidx].push(sb, sa, ab, aa);
                }
            }
            1 | 2 => {
                // TEXTURE barrier = 64 B (`pResource` +24); BUFFER barrier = 40 B (`pResource` +16, `Offset` +24, `Size` +32).
                // Both begin with `{ SyncBefore (+0), SyncAfter (+4), AccessBefore (+8), AccessAfter (+12) }`.
                let stride = if ty == 1 {
                    size_of::<D3D12_TEXTURE_BARRIER>()
                } else {
                    size_of::<D3D12_BUFFER_BARRIER>()
                };
                for j in 0..num {
                    // SAFETY: `ptr` points to `num` entries of size `stride`.
                    let bp = unsafe { ptr.add(j * stride) };
                    let sb = unsafe { (bp as *const u32).read_unaligned() };
                    let sa = unsafe { (bp.add(4) as *const u32).read_unaligned() };
                    let ab = unsafe { (bp.add(8) as *const u32).read_unaligned() };
                    let aa = unsafe { (bp.add(12) as *const u32).read_unaligned() };
                    if (ab & (ACCESS_UAV | ACCESS_COPY_DEST)) != 0 || (aa & ACCESS_INDIRECT) != 0 {
                        flags |= BG_NEED_SYNCED;
                    }
                    // Pure init/acquire from uninitialized (`SyncBefore == NONE && AccessBefore == NO_ACCESS`)
                    // has no prior GPU work to wait on.
                    // When `VICTORY_POOL2_ALIAS=1`, preserve `UNDEFINED` / `sb == 0 && ab == NO_ACCESS`
                    // acquire barriers on Pool-2 aliased textures so `translate` consults
                    // `Pool2AliasTracker::acquire` and emits the RX 6800 Enhanced `DISCARD`
                    // barrier to re-initialize DCC/HTILE/CMASK metadata. Zero overhead when
                    // `VICTORY_POOL2_ALIAS=0`.
                    if ty == 1 && pool2_alias {
                        let lb = unsafe { (bp.add(16) as *const u32).read_unaligned() };
                        if (sb == 0 && ab == ACCESS_NO_ACCESS) || lb == LAYOUT_UNDEFINED {
                            let res = unsafe { (bp.add(24) as *const This).read_unaligned() };
                            if crate::resource::is_pool2_aliased_for(res, true) {
                                let la = unsafe { (bp.add(20) as *const u32).read_unaligned() };
                                let after_state =
                                    crate::host::rec::enhanced_layout_to_legacy_state(la, aa);
                                push_pool2(
                                    res as usize,
                                    after_state,
                                    &mut pool2_acquires,
                                    &mut pool2_len,
                                    &mut flags,
                                );
                                crate::resource::record_pool2_discard_preserved();
                                if (aa & ACCESS_UAV) != 0 {
                                    flags |= BG_NEED_SYNCED;
                                }
                                continue;
                            }
                        }
                    }
                    if sb == 0 && ab == ACCESS_NO_ACCESS {
                        continue;
                    }
                    let uav_involved = (ab & ACCESS_UAV) != 0 || (aa & ACCESS_UAV) != 0;
                    // `AccessBefore == COMMON (0)` only covers prior UAV work when `SyncBefore`
                    // includes a shading/ALL stage (or buffer COPY_DEST -> shader/indirect).
                    let common_shading = ab == 0 && (sb & SYNC_SHADING_OR_ALL) != 0;
                    let buf_copy_sync = ty == 2 && ((ab & ACCESS_COPY_DEST) != 0 || (ab == 0 && (sb & SYNC_COPY) != 0));
                    if !(uav_involved || common_shading || buf_copy_sync) {
                        continue;
                    }

                    // Depth-texture `DEPTH_STENCIL_WRITE -> UAV` on PC D3D12 is already
                    // synchronized by `HostList::twin_copy` + `ensure_state` (depth textures
                    // cannot be bound as UAV directly). Skipping it here prevents `A_DSW`
                    // from poisoning global barriers into `SYNC_ALL + COMMON`.
                    if ty == 1 && (ab & ACCESS_UAV) == 0 && (ab & ACCESS_DSW) != 0 {
                        let res = unsafe { (bp.add(24) as *const This).read_unaligned() };
                        if !res.is_null() && crate::resource::made_copy(res).is_some() {
                            flags |= BG_NEED_SYNCED;
                            continue;
                        }
                    }

                    flags |= BG_NEED_GLOBAL_UAV | BG_NEED_SYNCED;
                    let bidx = if buf_copy_sync && (ab & ACCESS_UAV) == 0 && (aa & ACCESS_EXCL_WRITE) == 0 {
                        BUCKET_COPY_DEST
                    } else if (ab & ACCESS_EXCL_WRITE) == 0 && (aa & ACCESS_EXCL_WRITE) == 0 {
                        BUCKET_UAV_SHADING
                    } else if ab == ACCESS_RT && (aa & ACCESS_EXCL_WRITE) == 0 {
                        BUCKET_RENDER_TARGET
                    } else {
                        BUCKET_OTHER
                    };
                    accs[bidx].push(sb, sa, ab, aa);

                    // Capture-time resource identity resolution for `BUCKET_UAV_SHADING`
                    // (NEVER treat raw title `pResource` as host `ID3D12Resource*`!).
                    // Only runs when `resolve_keys` (`VICTORY_UAV_ELIDE=1` or unit tests)
                    // is enabled to keep the default recording path zero-overhead.
                    if bidx == BUCKET_UAV_SHADING && (flags & BG_RES_OPAQUE) == 0 {
                        if !resolve_keys {
                            flags |= BG_RES_OPAQUE;
                        } else if ty == 1 {
                            let res = unsafe { (bp.add(24) as *const This).read_unaligned() };
                            if res.is_null() {
                                flags |= BG_RES_OPAQUE;
                            } else if let Some(host_tex) = crate::resource::made_copy(res) {
                                push_tex(host_tex.texture.as_raw() as usize, &mut tex_ptrs, &mut tex_len, &mut flags);
                                if let Some(twin) = crate::resource::twin_resource(res) {
                                    push_tex(twin.as_raw() as usize, &mut tex_ptrs, &mut tex_len, &mut flags);
                                }
                                if let Some(plane) = crate::resource::twin_plane_resource(res) {
                                    push_tex(plane.as_raw() as usize, &mut tex_ptrs, &mut tex_len, &mut flags);
                                }
                            } else {
                                flags |= BG_RES_OPAQUE;
                            }
                        } else {
                            let res = unsafe { (bp.add(16) as *const This).read_unaligned() };
                            let off = unsafe { (bp.add(24) as *const u64).read_unaligned() };
                            let size = unsafe { (bp.add(32) as *const u64).read_unaligned() };
                            if let Some((base, buf_size)) = (!res.is_null()).then(|| crate::resource::buffer_bytes(res)).flatten() {
                                let base_va = base as u64;
                                if base_va == 0 || buf_size == 0 || off >= buf_size {
                                    flags |= BG_RES_OPAQUE;
                                } else {
                                    let avail = buf_size - off;
                                    let clamped = if size == u64::MAX || size == 0 || size > avail {
                                        avail
                                    } else {
                                        size
                                    };
                                    if let Some(start) = base_va.checked_add(off)
                                        && let Some(end) = start.checked_add(clamped)
                                    {
                                        push_buf(start, end, &mut buf_va, &mut buf_len, &mut flags);
                                    } else {
                                        flags |= BG_RES_OPAQUE;
                                    }
                                }
                            } else {
                                flags |= BG_RES_OPAQUE;
                            }
                        }
                    }
                }
            }
            _ => {
                flags |= BG_NEED_GLOBAL_UAV | BG_NEED_SYNCED | BG_RES_OPAQUE;
                accs[BUCKET_OTHER].push(
                    D3D12_BARRIER_SYNC_ALL.0 as u32,
                    D3D12_BARRIER_SYNC_ALL.0 as u32,
                    0,
                    0,
                );
            }
        }
    }
    for (i, c) in counts.into_iter().enumerate() {
        if c != 0 {
            BARRIER_GROUPS_HIST[i + 1].fetch_add(c, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let buckets = [
        accs[0].finish(),
        accs[1].finish(),
        accs[2].finish(),
        accs[3].finish(),
    ];
    BarrierSummary {
        flags,
        buckets,
        tex_ptrs,
        tex_len: tex_len as u8,
        buf_va,
        buf_len: buf_len as u8,
        pool2_acquires,
        pool2_len: pool2_len as u8,
    }
}

const MAX_BG_WORDS: usize = 1 + 4 * 2 + MAX_BG_TEX + MAX_BG_BUF * 2 + 1 + MAX_BG_POOL2 * 2;

fn encode_barrier_groups(count: u32, s: &BarrierSummary, words: &mut [u64; MAX_BG_WORDS]) -> usize {
    let bmask = s.bucket_mask();
    let opaque = (s.flags & BG_RES_OPAQUE) != 0;
    let tlen = if opaque { 0 } else { (s.tex_len as usize).min(MAX_BG_TEX) };
    let blen = if opaque { 0 } else { (s.buf_len as usize).min(MAX_BG_BUF) };
    let p2len = if (s.flags & BG_HAS_POOL2_ACQUIRE) != 0 {
        (s.pool2_len as usize).min(MAX_BG_POOL2)
    } else {
        0
    };
    let eff_flags = if p2len > 0 {
        s.flags | BG_HAS_POOL2_ACQUIRE
    } else {
        s.flags & !BG_HAS_POOL2_ACQUIRE
    };
    words[0] = u64::from(count)
        | ((eff_flags & 0xff) << 32)
        | (u64::from(bmask) << 40)
        | ((tlen as u64) << 48)
        | ((blen as u64) << 56);
    let mut n = 1usize;
    for (idx, b) in s.buckets.iter().enumerate() {
        if (bmask & (1u8 << idx)) != 0 {
            words[n] = u64::from(b.sync_before) | (u64::from(b.sync_after) << 32);
            words[n + 1] = u64::from(b.acc_before) | (u64::from(b.acc_after) << 32);
            n += 2;
        }
    }
    for &p in &s.tex_ptrs[..tlen] {
        words[n] = p as u64;
        n += 1;
    }
    for &(start, end) in &s.buf_va[..blen] {
        words[n] = start;
        words[n + 1] = end;
        n += 2;
    }
    if p2len > 0 {
        words[n] = p2len as u64;
        n += 1;
        for acq in &s.pool2_acquires[..p2len] {
            words[n] = acq.resource as u64;
            words[n + 1] = u64::from(acq.after_state);
            n += 2;
        }
    }
    n
}

fn decode_barrier_groups(w: &[u64]) -> (u32, BarrierSummary) {
    let count = w[0] as u32;
    let flags = (w[0] >> 32) & 0xff;
    let bmask = ((w[0] >> 40) & 0xf) as u8;
    let tlen = (((w[0] >> 48) & 0xff) as usize).min(MAX_BG_TEX);
    let blen = (((w[0] >> 56) & 0xff) as usize).min(MAX_BG_BUF);
    let needed = 1 + (bmask.count_ones() as usize) * 2 + tlen + blen * 2;
    if w.len() < needed {
        return (count, BarrierSummary::conservative());
    }
    let mut s = BarrierSummary {
        flags,
        tex_len: tlen as u8,
        buf_len: blen as u8,
        ..Default::default()
    };
    let mut cur = 1usize;
    for idx in 0..4 {
        if (bmask & (1u8 << idx)) != 0 {
            s.buckets[idx] = BarrierBucket {
                active: true,
                sync_before: w[cur] as u32,
                sync_after: (w[cur] >> 32) as u32,
                acc_before: w[cur + 1] as u32,
                acc_after: (w[cur + 1] >> 32) as u32,
            };
            cur += 2;
        }
    }
    for k in 0..tlen {
        s.tex_ptrs[k] = w[cur] as usize;
        cur += 1;
    }
    for k in 0..blen {
        s.buf_va[k] = (w[cur], w[cur + 1]);
        cur += 2;
    }
    if (flags & BG_HAS_POOL2_ACQUIRE) != 0 && cur < w.len() {
        let p2len = (w[cur] as usize).min(MAX_BG_POOL2);
        cur += 1;
        if cur + p2len * 2 <= w.len() {
            for k in 0..p2len {
                s.pool2_acquires[k] = Pool2AcquireEntry {
                    resource: w[cur] as usize,
                    after_state: w[cur + 1] as u32,
                };
                cur += 2;
            }
            s.pool2_len = p2len as u8;
        }
    }
    (count, s)
}

/// Emits RX 6800-verified Enhanced `DISCARD` barriers for preserved Pool-2
/// aliased texture acquire barriers on `Initial`/`Reused` heap ownership.
fn emit_pool2_acquires(list: This, acquires: &[Pool2AcquireEntry]) {
    let Some(hl) = super::host_list(list) else { return };
    for acq in acquires {
        let res = acq.resource as This;
        if res.is_null() || !crate::resource::is_resource(res) {
            continue;
        }
        let Some(copy) = crate::resource::host_copy(res) else {
            continue;
        };
        if !copy.pool2_aliased {
            continue;
        }
        let legal_after = crate::host::legal_for(copy.flags(), acq.after_state);
        if copy.acquire_pool2_enhanced_discard().is_some() {
            // Register `copy` in `hl.states` so `Arc<HostTexture>` stays alive
            // past command-list execution and `hl`'s state tracker matches
            // `LayoutAfter`. `acquire_pool2_enhanced_discard()` already marked
            // `copy` active in `Pool2AliasTracker`, so `hl.transition` will not
            // emit a duplicate legacy ALIASING/DiscardResource.
            let prev_transition = hl.transition(res, legal_after);
            // SAFETY: open command list and `copy` is held alive in `hl.states`.
            let emitted = unsafe { hl.list.pool2_enhanced_discard(&copy.texture, legal_after) };
            if emitted {
                crate::resource::record_pool2_discard_emitted();
            } else {
                // Fallback for runtimes without `ID3D12GraphicsCommandList7`.
                hl.list.flush_barriers();
                // SAFETY: open command list and `copy` is held alive in `hl.states`.
                unsafe {
                    if let Some(b) = copy.pool2_aliasing_barrier() {
                        hl.list.raw().ResourceBarrier(&[b]);
                    }
                    if let Some((tex, before)) = prev_transition
                        && before != legal_after
                    {
                        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES;
                        hl.list.raw().ResourceBarrier(&[crate::host::transition(
                            tex,
                            D3D12_RESOURCE_STATES(before as i32),
                            D3D12_RESOURCE_STATES(legal_after as i32),
                        )]);
                    }
                    if crate::resource::pool2_discard_legal_in_state(copy.flags(), legal_after) {
                        hl.list.raw().DiscardResource(&copy.texture, None);
                    }
                }
                crate::resource::record_pool2_discard_emitted();
            }
        }
    }
}

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    BARRIER_GROUPS_HIST[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let s = classify_barrier_groups_with(count, groups, super::uav_elide_on());
    let mut words = [0u64; MAX_BG_WORDS];
    let n = encode_barrier_groups(count, &s, &mut words);
    front(this).put(BARRIER_GROUPS, &words[..n]);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    front(this).put_targets(count, handles, one_range, depth);
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

#[inline]
fn arg(w: &[u64], idx: usize) -> u64 {
    w.get(idx).copied().unwrap_or(0)
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
///
/// Holds `Mutex<draw::State>` across contiguous state-setter / draw / dispatch
/// calls within the chunk (50x-100x fewer Mutex locks/frame) and drops the guard
/// before any non-state op (`RESET`/`CLOSE`/`BARRIER`/`COPY_*`/etc.).
/// Dispatches every post-`UPLOAD` opcode (`0..=44`) through one dense match table.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    let mut held_state: Option<(&crate::host::HostList, std::sync::MutexGuard<'_, crate::draw::State>)> = None;
    macro_rules! with_held {
        (|$hl:ident, $st:ident| $body:expr) => {{
            if held_state.is_none() {
                held_state = super::lock_state(list);
            }
            if let Some(($hl, ref mut st_guard)) = held_state {
                let $st: &mut crate::draw::State = st_guard;
                $body
            }
        }};
    }
    while i < stream.len() {
        let header = stream[i];
        let (op, len) = (header & 0xffff, (header >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if (calls & 63) == 0 {
            skip = left();
        }
        if skip && op != CLOSE && op != RESET && op != UPLOAD {
            continue;
        }
        match op {
            // --- 15 plain state / draw / dispatch ops (keep `held_state`, slice-pattern zero-bounds) ---
            plain_op::GRAPHICS_TABLE => {
                if let [slot, handle, ..] = *w {
                    with_held!(|_hl, st| st.set_table(false, slot as u32, handle));
                }
            }
            plain_op::COMPUTE_TABLE => {
                if let [slot, handle, ..] = *w {
                    with_held!(|_hl, st| st.set_table(true, slot as u32, handle));
                }
            }
            plain_op::GRAPHICS_VIEW => {
                if let [slot, addr, ..] = *w {
                    with_held!(|_hl, st| st.set_view(false, slot as u32, addr));
                }
            }
            plain_op::COMPUTE_VIEW => {
                if let [slot, addr, ..] = *w {
                    with_held!(|_hl, st| st.set_view(true, slot as u32, addr));
                }
            }
            plain_op::GRAPHICS_CONSTANT => {
                if let [slot, val, off, ..] = *w {
                    let v = val as u32;
                    with_held!(|_hl, st| st.set_constants(false, slot as u32, &[v], off as u32));
                }
            }
            plain_op::COMPUTE_CONSTANT => {
                if let [slot, val, off, ..] = *w {
                    let v = val as u32;
                    with_held!(|_hl, st| st.set_constants(true, slot as u32, &[v], off as u32));
                }
            }
            plain_op::SET_PIPELINE => {
                let pipeline = w.first().copied().unwrap_or(0) as This;
                crate::pipeline::bound(pipeline);
                with_held!(|_hl, st| st.set_pipeline(pipeline));
            }
            plain_op::DRAW_INDEXED => {
                if let [indices, instances, first, base, first_inst, ..] = *w {
                    super::count_draw();
                    with_held!(|hl, st| st.draw_indexed(
                        hl,
                        indices as u32,
                        instances as u32,
                        first as u32,
                        base as i32,
                        first_inst as u32,
                    ));
                }
            }
            plain_op::DRAW => {
                if let [verts, instances, first, first_inst, ..] = *w {
                    super::count_draw();
                    with_held!(|hl, st| st.draw(
                        hl,
                        verts as u32,
                        instances as u32,
                        first as u32,
                        first_inst as u32,
                    ));
                }
            }
            plain_op::DISPATCH => {
                if let [x, y, z, ..] = *w {
                    super::count_dispatch();
                    with_held!(|hl, st| st.dispatch(hl, x as u32, y as u32, z as u32, 0));
                }
            }
            plain_op::DISPATCH_MESH => {
                if let [x, y, z, ..] = *w {
                    super::count_draw();
                    let (x, y, z) = (x as u32, y as u32, z as u32);
                    if y * z != 1 {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
                    }
                    with_held!(|hl, st| st.dispatch_mesh(hl, x));
                }
            }
            plain_op::DISPATCH_MESH_X => {
                if let [x, _, indirect, ..] = *w {
                    super::count_draw();
                    if indirect != 0 {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
                    } else {
                        with_held!(|hl, st| st.dispatch_mesh(hl, x as u32));
                    }
                }
            }
            plain_op::TOPOLOGY => {
                if let [v, ..] = *w {
                    with_held!(|hl, st| st.set_topology(hl, v as u32));
                }
            }
            plain_op::STENCIL_REF => {
                if let [v, ..] = *w {
                    with_held!(|hl, st| st.set_stencil_ref(hl, v as u32));
                }
            }
            plain_op::DEPTH_BOUNDS => {
                if let [min_w, max_w, ..] = *w {
                    with_held!(|hl, st| st.set_depth_bounds(hl, Word::unword(min_w), Word::unword(max_w)));
                }
            }
            UPLOAD => {
                if let [ptr, ..] = *w {
                    // SAFETY: made by `allocate_upload`, named once.
                    let block = *unsafe { Box::from_raw(ptr as *mut Upload) };
                    // SAFETY: a list of ours.
                    let uploads = unsafe { &(*list.cast::<List>()).uploads };
                    held(uploads).push(block);
                }
            }

            // --- 9 variable-length state ops (keep `held_state`) ---
            VIEWPORTS => {
                let n = arg(w, 0) as usize;
                let ptr: *const D3D12_VIEWPORT = at(w, 1, n);
                let slice = if ptr.is_null() || n == 0 {
                    &[]
                } else {
                    // SAFETY: serialized into stream by `viewports`.
                    unsafe { std::slice::from_raw_parts(ptr, n) }
                };
                with_held!(|hl, st| st.set_viewports(hl, slice));
            }
            SCISSORS => {
                let n = arg(w, 0) as usize;
                let ptr: *const RECT = at(w, 1, n);
                let slice = if ptr.is_null() || n == 0 {
                    &[]
                } else {
                    // SAFETY: serialized into stream by `scissors`.
                    unsafe { std::slice::from_raw_parts(ptr, n) }
                };
                with_held!(|hl, st| st.set_scissors(hl, slice));
            }
            BLEND_FACTOR => {
                let n = arg(w, 0) as usize;
                let ptr: *const [f32; 4] = at(w, 1, n);
                // SAFETY: serialized into stream by `blend_factor`.
                with_held!(|hl, st| st.set_blend_factor(hl, unsafe { ptr.as_ref() }));
            }
            HEAPS => {
                let n = arg(w, 0) as usize;
                let ptr: *const This = at(w, 1, n);
                let slice = if ptr.is_null() || n == 0 {
                    &[]
                } else {
                    // SAFETY: serialized into stream by `heaps`.
                    unsafe { std::slice::from_raw_parts(ptr, n) }
                };
                with_held!(|_hl, st| st.set_heaps(slice));
            }
            COMPUTE_CONSTANTS => {
                let cnt = w[1] as usize;
                let ptr: *const u32 = at(w, 2, cnt);
                let slice = if ptr.is_null() || cnt == 0 {
                    &[]
                } else {
                    // SAFETY: serialized into stream by `compute_constants`.
                    unsafe { std::slice::from_raw_parts(ptr, cnt) }
                };
                with_held!(|_hl, st| st.set_constants(true, w[0] as u32, slice, (w[0] >> 32) as u32));
            }
            GRAPHICS_CONSTANTS => {
                let cnt = w[1] as usize;
                let ptr: *const u32 = at(w, 2, cnt);
                let slice = if ptr.is_null() || cnt == 0 {
                    &[]
                } else {
                    // SAFETY: serialized into stream by `graphics_constants`.
                    unsafe { std::slice::from_raw_parts(ptr, cnt) }
                };
                with_held!(|_hl, st| st.set_constants(false, w[0] as u32, slice, (w[0] >> 32) as u32));
            }
            INDEX_BUFFER => {
                let n = arg(w, 0) as usize;
                let ptr: *const IndexView = at(w, 1, n);
                // SAFETY: serialized into stream by `index_buffer`.
                with_held!(|_hl, st| st.set_index_buffer(unsafe { ptr.as_ref() }));
            }
            VERTEX_BUFFERS => {
                let start = w[0] as u32;
                let count = (w[0] >> 32) as u32;
                let views: *const VertexView = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                with_held!(|_hl, st| {
                    if views.is_null() {
                        st.clear_vertex_buffers(start, count);
                    } else {
                        // SAFETY: serialized into stream by `vertex_buffers`.
                        st.set_vertex_buffers(start, unsafe { std::slice::from_raw_parts(views, count as usize) });
                    }
                });
            }
            TARGETS => {
                let n = arg(w, 0) as usize;
                let mut handles = [0u64; 8];
                let count = n.min(8);
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(count) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                with_held!(|hl, st| st.set_targets(hl, &handles[..count], depth));
            }

            // --- 13 plain non-state ops (drop `held_state` first) ---
            plain_op::DISPATCH_X => {
                held_state = None;
                super::dispatch_x(list, arg(w, 0) as u32, arg(w, 1) as u32, arg(w, 2) as u32, arg(w, 3) as u32);
            }
            plain_op::COPY_BUFFER => {
                held_state = None;
                super::copy_buffer_region(list, arg(w, 0) as This, arg(w, 1), arg(w, 2) as This, arg(w, 3), arg(w, 4));
            }
            plain_op::COPY_RESOURCE => {
                held_state = None;
                super::copy_resource(list, arg(w, 0) as This, arg(w, 1) as This);
            }
            plain_op::COPY_RESOURCE_X => {
                held_state = None;
                super::copy_resource_x(list, arg(w, 0) as This, arg(w, 1) as This, arg(w, 2) as u32);
            }
            plain_op::COPY_MEMORY => {
                held_state = None;
                super::copy_memory(list, arg(w, 0), arg(w, 1), arg(w, 2), arg(w, 3) as u32);
            }
            plain_op::RESOLVE => {
                held_state = None;
                super::resolve(
                    list,
                    arg(w, 0) as This,
                    arg(w, 1) as u32,
                    arg(w, 2) as This,
                    arg(w, 3) as u32,
                    arg(w, 4) as u32,
                );
            }
            plain_op::RESOLVE_QUERIES => {
                held_state = None;
                super::resolve_queries(
                    list,
                    arg(w, 0) as This,
                    arg(w, 1) as u32,
                    arg(w, 2) as u32,
                    arg(w, 3) as u32,
                    arg(w, 4) as This,
                    arg(w, 5),
                );
            }
            plain_op::EXECUTE_INDIRECT => {
                held_state = None;
                super::execute_indirect(
                    list,
                    arg(w, 0) as This,
                    arg(w, 1) as u32,
                    arg(w, 2) as This,
                    arg(w, 3),
                    arg(w, 4) as This,
                    arg(w, 5),
                );
            }
            plain_op::WRITE32 => {
                held_state = None;
                super::write32(list, arg(w, 0), arg(w, 1) as u32, arg(w, 2) as u32, arg(w, 3) as u32);
            }
            plain_op::WRITE64 => {
                held_state = None;
                super::write64(list, arg(w, 0), arg(w, 1), arg(w, 2) as u32, arg(w, 3) as u32);
            }
            plain_op::WAIT_VALUE => {
                held_state = None;
                super::wait_value(list, arg(w, 0), arg(w, 1) as u32, arg(w, 2));
            }
            plain_op::WAIT_VALUE64 => {
                held_state = None;
                super::wait_value64(list, arg(w, 0), arg(w, 1) as u32, arg(w, 2));
            }
            plain_op::SYNC => {
                held_state = None;
                super::sync(list, arg(w, 0) as u32, arg(w, 1) as u32, arg(w, 2), arg(w, 3));
            }

            // --- 7 variable-length non-state ops (drop `held_state` first) ---
            RESET => {
                held_state = None;
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                held_state = None;
                super::close(list);
                closed = true;
            }
            BARRIER => {
                held_state = None;
                let n = arg(w, 0) as usize;
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let count = w[0] as u32;
                if count == 0 {
                    continue;
                }
                held_state = None;
                let (count, summary) = decode_barrier_groups(w);
                super::barrier_groups_parsed(list, count, summary);
                if summary.pool2_len > 0 && crate::resource::pool2_alias_enabled() {
                    emit_pool2_acquires(list, summary.pool2_slice());
                }
            }
            CLEAR_RTV => {
                held_state = None;
                let n = arg(w, 0) as usize;
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                held_state = None;
                let n = arg(w, 0) as usize;
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                held_state = None;
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            BUILD_RTAS => {
                held_state = None;
                if let Some((hdr, geoms)) = decode_rtas_build(w)
                    && let Some(hl) = super::host_list(list)
                {
                    crate::rtas::execute_build_rtas(hl, &hdr, geoms, false);
                }
            }
            REHYDRATE_RTAS => {
                held_state = None;
                if let Some((hdr, geoms)) = decode_rtas_build(w)
                    && let Some(hl) = super::host_list(list)
                {
                    crate::rtas::execute_build_rtas(hl, &hdr, geoms, true);
                }
            }
            COPY_RTAS => {
                held_state = None;
                if let Some(hl) = super::host_list(list) {
                    crate::rtas::execute_copy_rtas(hl, arg(w, 0), arg(w, 1), arg(w, 2) as u32);
                }
            }
            _ => {
                held_state = None;
            }
        }
    }
    drop(held_state);
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }

    #[test]
    fn abandoned_upload_ops_reclaim_arena_slots() {
        let mut block = Upload::new(64 << 10).expect("upload block");
        let addr = block.start() as usize;
        let words = [UPLOAD | (1u64 << 16), Box::into_raw(Box::new(block)) as u64];
        drop_untranslated_uploads(&words);
        let mut reused = Upload::new(64 << 10).expect("reused upload block");
        assert_eq!(
            reused.start() as usize,
            addr,
            "dropped untranslated UPLOAD op should return its slot to upload::ARENAS"
        );
    }

    #[test]
    fn put_with_zeroes_only_partial_tail_and_put_targets_encodes_directly() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        // Odd-sized blob (5 bytes) must zero trailing 3 padding bytes in the final u64.
        let odd = [0x11u8, 0x22, 0x33, 0x44, 0x55];
        f.put_with(VIEWPORTS, &[7], &[&odd]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16, s[1]), (VIEWPORTS, 2, 7));
        assert_eq!(s[2], 0x0000_0055_4433_2211u64);

        // Direct `put_targets` encoding must match `TARGETS` decoder layout.
        let rtv0 = [0x5256_5476u64, 11, 22, 33, 44, 55, 66, 77, 88, 99, 100, 101, 102, 103, 104, 105];
        let dsv = [0x4453_5676u64, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215];
        let handles = [rtv0.as_ptr() as u64, 0u64];
        f.put_targets(2, handles.as_ptr(), 0, dsv.as_ptr() as u64);
        let t = std::mem::take(&mut f.words);
        assert_eq!(t[0] & 0xffff, TARGETS);
        assert_eq!(t[0] >> 16, (3 + 3 * RECORD) as u64);
        assert_eq!((t[1], t[2], t[3]), (2, 0b01, 1));
        assert_eq!(t[4], rtv0[0]);
        assert_eq!(t[4 + 1], rtv0[1]);
        // Null RTV slot 1 must be zeroed.
        assert!(t[4 + RECORD..4 + 2 * RECORD].iter().all(|&w| w == 0));
        // Depth record at slot 2.
        assert_eq!(t[4 + 2 * RECORD], dsv[0]);
        assert_eq!(t[4 + 2 * RECORD + 1], dsv[1]);
    }

    #[test]
    fn tls_words_and_inline_uploads_reuse_without_box_churn() {
        // Word chunk buffer returned via `give_back_one` is reused directly from TLS.
        TLS_WORDS.with(|c| c.borrow_mut().clear());
        let mut buf = Vec::with_capacity(chunk_size() + 256);
        buf.push(0xdead_beef);
        let ptr = buf.as_ptr() as usize;
        give_back_one(buf);
        let reused = take_words();
        assert_eq!(reused.as_ptr() as usize, ptr, "take_words should reuse TLS word buffer");
        assert!(reused.is_empty());

        // Inline `Front::uploads` reclaims arena slots on `leave()` with zero Box allocation.
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        let mut block = Upload::new(64 << 10).expect("inline upload block");
        let addr = block.start() as usize;
        f.uploads.push(block);
        f.leave();
        let mut again = Upload::new(64 << 10).expect("reused inline upload block");
        assert_eq!(
            again.start() as usize,
            addr,
            "Front::leave() must reclaim inline Upload slots immediately"
        );
    }

    #[test]
    fn head_only_steal_prefers_final_chunk_and_never_steals_unrelated() {
        let mut ready = ReadyQueue::new();

        // Unrelated submitted recording (ready, final chunk) NOT in `targets`.
        let unrelated = Arc::new(Recording::new(0));
        unrelated.has_close.store(true, Release);
        unrelated.pending_chunks.store(1, Release);
        ready.push_submitted_back(unrelated.clone());

        // Blocking target with 2 pending chunks (multi-chunk head).
        let multi_chunk = Arc::new(Recording::new(0));
        multi_chunk.has_close.store(true, Release);
        multi_chunk.pending_chunks.store(2, Release);
        ready.push_submitted_back(multi_chunk.clone());

        // Blocking target with 1 pending chunk + CLOSE (final chunk).
        let final_chunk = Arc::new(Recording::new(0));
        final_chunk.has_close.store(true, Release);
        final_chunk.pending_chunks.store(1, Release);
        ready.push_submitted_back(final_chunk.clone());

        // Empty targets -> steals nothing even though `ready.submitted` is non-empty!
        assert!(select_steal_target(&mut ready, &[]).is_none());
        assert_eq!(ready.submitted.len(), 3);

        // Targets `[multi_chunk, final_chunk]` -> Pass 1 prefers `final_chunk` first!
        let picked = select_steal_target(&mut ready, &[multi_chunk.clone(), final_chunk.clone()])
            .expect("final chunk target should be preferred first");
        assert!(Arc::ptr_eq(&picked, &final_chunk));
        assert_eq!(ready.submitted.len(), 2);

        // Pass 2 steals 1 bounded chunk from remaining multi-chunk blocking head target.
        let picked2 = select_steal_target(&mut ready, &[multi_chunk.clone(), final_chunk.clone()])
            .expect("multi-chunk blocking target should be stolen in Pass 2");
        assert!(Arc::ptr_eq(&picked2, &multi_chunk));
        assert_eq!(ready.submitted.len(), 1);
        assert!(Arc::ptr_eq(&ready.submitted[0], &unrelated));

        // When all blocking targets are already in-flight (not in `ready`), NEVER steal unrelated!
        assert!(select_steal_target(&mut ready, &[multi_chunk, final_chunk]).is_none());
        assert_eq!(ready.submitted.len(), 1);
        assert!(Arc::ptr_eq(&ready.submitted[0], &unrelated));
    }

    #[test]
    fn submitted_lpt_schedules_heaviest_first_and_steal_prefers_heaviest_tail() {
        let mut ready = ReadyQueue::new();
        let light = Arc::new(Recording::new(0));
        light.pending_words.store(32, Release);
        let medium = Arc::new(Recording::new(0));
        medium.pending_words.store(512, Release);
        let heavy = Arc::new(Recording::new(0));
        heavy.pending_words.store(4096, Release);
        // `medium` was already speculative; `light` and `heavy` are newly scheduled.
        ready.speculative.push_back(medium.clone());

        let out = [light.clone(), medium.clone(), heavy.clone()];
        let added = enqueue_submitted_lpt(&mut ready, &out, &[true, false, true]);
        assert_eq!(added, 3);
        assert!(ready.speculative.is_empty());
        // LPT order in `ready.submitted`: heavy (4096) -> medium (512) -> light (32),
        // while caller's `out` remains in original submission order [light, medium, heavy].
        assert!(Arc::ptr_eq(&ready.submitted[0], &heavy));
        assert!(Arc::ptr_eq(&ready.submitted[1], &medium));
        assert!(Arc::ptr_eq(&ready.submitted[2], &light));
        assert!(Arc::ptr_eq(&out[0], &light));
        assert!(Arc::ptr_eq(&out[2], &heavy));

        // Among two final-chunk blocking targets, `select_steal_target` picks the heavier one first.
        light.has_close.store(true, Release);
        light.pending_chunks.store(1, Release);
        heavy.has_close.store(true, Release);
        heavy.pending_chunks.store(1, Release);
        let stolen = select_steal_target(&mut ready, &[light.clone(), heavy.clone()])
            .expect("should steal heavier final-chunk target first");
        assert!(Arc::ptr_eq(&stolen, &heavy));
        let stolen2 = select_steal_target(&mut ready, &[light.clone(), heavy])
            .expect("should steal remaining final-chunk target");
        assert!(Arc::ptr_eq(&stolen2, &light));
    }

    #[test]
    fn submitted_lpt_snapshots_pending_words_safely_under_concurrent_mutation() {
        // Exercises `n = 48` (>= 21, hitting driftsort/ipnsort) while a worker
        // thread concurrently mutates `pending_words` so a non-snapshotted
        // comparator would panic with a non-total-order violation.
        let recs: Vec<Arc<Recording>> = (0..48)
            .map(|i| {
                let r = Arc::new(Recording::new(0));
                r.pending_words.store((i % 7) * 256, Release);
                r
            })
            .collect();
        let stop = Arc::new(AtomicBool::new(false));
        let mut_recs = recs.clone();
        let mut_stop = stop.clone();
        let handle = std::thread::spawn(move || {
            let mut tick = 1usize;
            while !mut_stop.load(Relaxed) {
                for (idx, r) in mut_recs.iter().enumerate() {
                    r.pending_words.store(((idx + tick) % 13) * 128, Release);
                }
                tick = tick.wrapping_add(1);
            }
        });
        let newly = vec![true; recs.len()];
        for _ in 0..200 {
            let mut ready = ReadyQueue::new();
            let added = enqueue_submitted_lpt(&mut ready, &recs, &newly);
            assert_eq!(added, recs.len());
            assert_eq!(ready.submitted.len(), recs.len());
        }
        stop.store(true, Relaxed);
        handle.join().expect("mutator thread joined");
    }

    #[test]
    fn rtas_thin_opcodes_encode_decode_roundtrip() {
        use crate::rtas::{EncodedRtasBuildHeader, RawGeometryDesc, dxgi_fmt};

        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));

        // 1. BUILD_RTAS (BLAS with 2 custom Rockstar geometries).
        let g0 = RawGeometryDesc::triangles(
            1,
            0x10_0000_0040,
            dxgi_fmt::R16_TYPELESS_MESHLET,
            dxgi_fmt::R32G32_FLOAT_ROCKSTAR_QUANTIZED,
            30,
            12,
            0x10_1000_0000,
            0x10_2000_0020,
            0x8000 | 8,
        );
        let g1 = RawGeometryDesc::aabbs(2, 4, 0x10_3000_0000, 24);
        let blas_hdr = EncodedRtasBuildHeader {
            dest_va: 0x10_4000_0000,
            src_va: 0,
            scratch_va: 0x10_5000_0000,
            instance_descs_va: 0,
            kind: 1,
            flags: 0x05,
            num_descs: 2,
            geom_count: 2,
        };
        f.put_rtas_build(BUILD_RTAS, &blas_hdr, &[g0, g1]);

        // 2. REHYDRATE_RTAS (BLAS with 1 geometry).
        let rehyd_hdr = EncodedRtasBuildHeader {
            dest_va: 0x10_6000_0000,
            src_va: 0x10_6000_0000,
            scratch_va: 0x10_7000_0000,
            instance_descs_va: 0,
            kind: 1,
            flags: 0x04,
            num_descs: 1,
            geom_count: 1,
        };
        f.put_rtas_build(REHYDRATE_RTAS, &rehyd_hdr, &[g0]);

        // 3. BUILD_RTAS (TLAS with 128 instances, 0 geometries).
        let tlas_hdr = EncodedRtasBuildHeader {
            dest_va: 0x20_8000_0000,
            src_va: 0,
            scratch_va: 0x20_9000_0000,
            instance_descs_va: 0x20_A000_0000,
            kind: 0,
            flags: 0x08,
            num_descs: 128,
            geom_count: 0,
        };
        f.put_rtas_build(BUILD_RTAS, &tlas_hdr, &[]);

        // 4. COPY_RTAS (COMPACT mode == 1).
        f.put_rtas_copy(0x10_B000_0000, 0x10_4000_0000, 1);

        let stream = std::mem::take(&mut f.words);
        let mut i = 0usize;

        // Decode op 1: BUILD_RTAS (BLAS).
        let (op1, len1) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        assert_eq!(op1, BUILD_RTAS);
        let (dec_hdr1, dec_geoms1) =
            decode_rtas_build(&stream[i + 1..i + 1 + len1]).expect("decode BUILD_RTAS BLAS");
        assert_eq!(dec_hdr1, blas_hdr);
        assert_eq!(dec_geoms1, &[g0, g1]);
        i += 1 + len1;

        // Decode op 2: REHYDRATE_RTAS.
        let (op2, len2) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        assert_eq!(op2, REHYDRATE_RTAS);
        let (dec_hdr2, dec_geoms2) =
            decode_rtas_build(&stream[i + 1..i + 1 + len2]).expect("decode REHYDRATE_RTAS");
        assert_eq!(dec_hdr2, rehyd_hdr);
        assert_eq!(dec_geoms2, &[g0]);
        i += 1 + len2;

        // Decode op 3: BUILD_RTAS (TLAS).
        let (op3, len3) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        assert_eq!(op3, BUILD_RTAS);
        let (dec_hdr3, dec_geoms3) =
            decode_rtas_build(&stream[i + 1..i + 1 + len3]).expect("decode BUILD_RTAS TLAS");
        assert_eq!(dec_hdr3, tlas_hdr);
        assert!(dec_geoms3.is_empty());
        i += 1 + len3;

        // Decode op 4: COPY_RTAS.
        let (op4, len4) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        assert_eq!(op4, COPY_RTAS);
        assert_eq!(len4, 3);
        let w4 = &stream[i + 1..i + 1 + len4];
        assert_eq!((w4[0], w4[1], w4[2]), (0x10_B000_0000, 0x10_4000_0000, 1));
        i += 1 + len4;

        assert_eq!(i, stream.len());
    }

    #[test]
    fn six_worker_wake_plan_and_words_batching_scale_without_lost_wakeups() {
        // 1. Verify exact waiter-tracked wakeup sizing (no wake storms when workers are busy
        //    or when fewer items than sleeping workers are enqueued).
        let mut rq = ReadyQueue::new();
        assert_eq!(rq.wake_plan(1), (0, 0), "0 sleeping workers -> 0 wakeups");
        assert_eq!(rq.wake_plan(6), (0, 0), "0 sleeping workers -> 0 wakeups even for batch");
        rq.waiters = 6;
        assert_eq!(rq.wake_plan(0), (0, 6));
        assert_eq!(rq.wake_plan(1), (1, 6), "1 item wakes 1 of 6 sleeping workers");
        assert_eq!(rq.wake_plan(2), (2, 6), "2 items wake 2 of 6 sleeping workers, not all 6");
        assert_eq!(rq.wake_plan(6), (6, 6), "6 items wake all 6 sleeping workers");
        assert_eq!(rq.wake_plan(12), (6, 6), "capped at current waiters");

        // 2. Verify cache-line isolation of hot global atomics.
        assert_eq!(std::mem::align_of::<CachePadded<AtomicU64>>(), 64);
        assert_eq!(std::mem::align_of::<CachePadded<[AtomicU64; 4]>>(), 64);

        // 3. Multi-thread 6-worker + 4-producer stress test exercising:
        //    - waiter-tracked ReadyQueue + unlock-before-notify (zero lost wakeups)
        //    - batched worker `give_back_chunks` -> global `WORDS` -> producer bulk `take_words`
        //    - `Recording::wait()` gated `moved.notify_all()` across 6 concurrent consumers.
        const WORKERS: usize = 6;
        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 120;
        const TOTAL: usize = PRODUCERS * ITEMS_PER_PRODUCER;

        let local_ready = Arc::new((Mutex::new(ReadyQueue::new()), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let done_count = Arc::new(AtomicUsize::new(0));

        // Seed global WORDS cleanly so producers & workers recycle real Vec<u64> chunks.
        trim_words(0);
        let mut workers = Vec::with_capacity(WORKERS);
        for _ in 0..WORKERS {
            let rq = local_ready.clone();
            let stop = stop.clone();
            let done_count = done_count.clone();
            workers.push(std::thread::spawn(move || {
                let _translating = TranslatingGuard::enter();
                loop {
                    let rec = {
                        let mut guard = held(&rq.0);
                        loop {
                            if let Some(r) = guard.pop_next() {
                                break Some(r);
                            }
                            if stop.load(Acquire) {
                                break None;
                            }
                            if has_pending_worker_flush() {
                                drop(guard);
                                flush_worker_words();
                                guard = held(&rq.0);
                                if let Some(r) = guard.pop_next() {
                                    break Some(r);
                                }
                                if stop.load(Acquire) {
                                    break None;
                                }
                            }
                            guard.waiters += 1;
                            guard = rq.1.wait(guard).unwrap_or_else(|e| e.into_inner());
                            guard.waiters -= 1;
                        }
                    };
                    let Some(rec) = rec else {
                        flush_worker_words();
                        break;
                    };
                    let (chunk, wake) = {
                        let mut inner = held(&rec.inner);
                        let c = inner.chunks.pop_front().expect("queued chunk");
                        rec.pending_chunks.store(0, Release);
                        rec.pending_words.store(0, Release);
                        inner.closed = true;
                        rec.done.store(true, Release);
                        let w = inner.waiters > 0 || inner.waiting_for_back;
                        (c, w)
                    };
                    if wake {
                        rec.moved.notify_all();
                    }
                    give_back_chunks(chunk, None, Vec::new());
                    done_count.fetch_add(1, Release);
                }
            }));
        }

        let mut producers = Vec::with_capacity(PRODUCERS);
        for p in 0..PRODUCERS {
            let rq = local_ready.clone();
            producers.push(std::thread::spawn(move || {
                let mut recs = Vec::with_capacity(ITEMS_PER_PRODUCER);
                for k in 0..ITEMS_PER_PRODUCER {
                    let rec = Arc::new(Recording::new(0));
                    let mut buf = take_words();
                    buf.push((p as u64) << 32 | k as u64);
                    {
                        let mut inner = held(&rec.inner);
                        inner.chunks.push_back(buf);
                        inner.scheduled = true;
                        rec.pending_chunks.store(1, Release);
                        rec.pending_words.store(1, Release);
                    }
                    rec.priority.store(k % 2 == 0, Release);
                    let (to_wake, waiters) = {
                        let mut guard = held(&rq.0);
                        if rec.priority.load(Acquire) {
                            guard.push_submitted_back(rec.clone());
                        } else {
                            guard.speculative.push_back(rec.clone());
                        }
                        guard.wake_plan(1)
                    };
                    if to_wake > 0 {
                        if to_wake >= waiters && to_wake > 1 {
                            rq.1.notify_all();
                        } else {
                            for _ in 0..to_wake {
                                rq.1.notify_one();
                            }
                        }
                    }
                    recs.push(rec);
                }
                for rec in recs {
                    rec.wait();
                    assert!(rec.done());
                }
                TLS_WORDS.with(|c| c.borrow_mut().clear());
            }));
        }

        for h in producers {
            h.join().expect("producer joined");
        }
        assert_eq!(done_count.load(Acquire), TOTAL);
        stop.store(true, Release);
        {
            let _g = held(&local_ready.0);
        }
        local_ready.1.notify_all();
        for h in workers {
            h.join().expect("worker joined");
        }
        assert!(held(&WORDS).len() <= WORDS_POOL_CAP);
        trim_words(0);
    }

    #[test]
    fn pool2_acquire_barrier_preservation_filtering_roundtrip_and_rx6800_invariants() {
        use crate::object::slot;
        use windows::Win32::Graphics::Direct3D12::*;

        let pool2_rt = crate::resource::test_pool2_texture(true, 1); // ALLOW_RENDER_TARGET
        let pool2_uav = crate::resource::test_pool2_texture(true, 4); // ALLOW_UNORDERED_ACCESS
        let pool2_ds = crate::resource::test_pool2_texture(true, 2); // ALLOW_DEPTH_STENCIL
        let normal_rt = crate::resource::test_pool2_texture(false, 1);
        let buf = crate::resource::test_buffer(4096);

        // Verify O(1) Pool-2 aliasing flag helper respects `VICTORY_POOL2_ALIAS` gating.
        assert!(!crate::resource::is_pool2_aliased_for(pool2_rt, false));
        assert!(crate::resource::is_pool2_aliased_for(pool2_rt, true));
        assert!(crate::resource::is_pool2_aliased_for(pool2_uav, true));
        assert!(crate::resource::is_pool2_aliased_for(pool2_ds, true));
        assert!(!crate::resource::is_pool2_aliased_for(normal_rt, true));
        assert!(!crate::resource::is_pool2_aliased_for(buf, true));
        assert!(!crate::resource::is_pool2_aliased_for(std::ptr::null(), true));

        #[repr(C)]
        struct RawGroup {
            ty: u32,
            num: u32,
            ptr: *const u8,
        }

        let make_raw_tex = |res: This,
                            sb: u32,
                            sa: u32,
                            ab: u32,
                            aa: u32,
                            lb: u32,
                            la: u32,
                            flags: u32| {
            let mut b = [0u8; size_of::<D3D12_TEXTURE_BARRIER>()];
            // SAFETY: offsets asserted by `classify_barrier_groups_full`.
            unsafe {
                (b.as_mut_ptr() as *mut u32).write_unaligned(sb);
                (b.as_mut_ptr().add(4) as *mut u32).write_unaligned(sa);
                (b.as_mut_ptr().add(8) as *mut u32).write_unaligned(ab);
                (b.as_mut_ptr().add(12) as *mut u32).write_unaligned(aa);
                (b.as_mut_ptr().add(16) as *mut u32).write_unaligned(lb);
                (b.as_mut_ptr().add(20) as *mut u32).write_unaligned(la);
                (b.as_mut_ptr().add(24) as *mut This).write_unaligned(res);
                (b.as_mut_ptr().add(56) as *mut u32).write_unaligned(flags);
            }
            b
        };
        let make_raw_buf = |res: This, sb: u32, sa: u32, ab: u32, aa: u32| {
            let mut b = [0u8; size_of::<D3D12_BUFFER_BARRIER>()];
            // SAFETY: offsets asserted by `classify_barrier_groups_full`.
            unsafe {
                (b.as_mut_ptr() as *mut u32).write_unaligned(sb);
                (b.as_mut_ptr().add(4) as *mut u32).write_unaligned(sa);
                (b.as_mut_ptr().add(8) as *mut u32).write_unaligned(ab);
                (b.as_mut_ptr().add(12) as *mut u32).write_unaligned(aa);
                (b.as_mut_ptr().add(16) as *mut This).write_unaligned(res);
                (b.as_mut_ptr().add(24) as *mut u64).write_unaligned(0);
                (b.as_mut_ptr().add(32) as *mut u64).write_unaligned(u64::MAX);
            }
            b
        };

        let no_acc = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
        let undef = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
        let discard = D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32;

        let raw_texs = [
            // 0: Pool-2 RT init (`sb == 0 && ab == NO_ACCESS`, `UNDEFINED -> RENDER_TARGET`).
            make_raw_tex(
                pool2_rt,
                0,
                D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32,
                no_acc,
                D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32,
                undef,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32,
                discard,
            ),
            // 1: Pool-2 UAV init (`sb == 0 && ab == NO_ACCESS`, `UNDEFINED -> UAV`).
            make_raw_tex(
                pool2_uav,
                0,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
                no_acc,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                undef,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32,
                discard,
            ),
            // 2: Pool-2 DS init (`sb == 0 && ab == NO_ACCESS`, `UNDEFINED -> DEPTH_STENCIL_WRITE`).
            make_raw_tex(
                pool2_ds,
                0,
                D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32,
                no_acc,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32,
                undef,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32,
                discard,
            ),
            // 3: Pool-2 RT with `SyncBefore = ALL` + `LayoutBefore = UNDEFINED -> COPY_DEST`.
            make_raw_tex(
                pool2_rt,
                D3D12_BARRIER_SYNC_ALL.0 as u32,
                D3D12_BARRIER_SYNC_COPY.0 as u32,
                no_acc,
                D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
                undef,
                D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32,
                discard,
            ),
            // 4: Non-Pool-2 RT init (`sb == 0 && ab == NO_ACCESS`): MUST STAY FILTERED OUT!
            make_raw_tex(
                normal_rt,
                0,
                D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32,
                no_acc,
                D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32,
                undef,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32,
                discard,
            ),
        ];
        let raw_bufs = [
            // Non-Pool-2 buffer init (`sb == 0 && ab == NO_ACCESS`): MUST STAY FILTERED OUT!
            make_raw_buf(
                buf,
                0,
                D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
                no_acc,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            ),
        ];
        let groups = [
            RawGroup {
                ty: 1,
                num: raw_texs.len() as u32,
                ptr: raw_texs.as_ptr().cast(),
            },
            RawGroup {
                ty: 2,
                num: raw_bufs.len() as u32,
                ptr: raw_bufs.as_ptr().cast(),
            },
        ];

        // Case 1: `VICTORY_POOL2_ALIAS=0` (`pool2_alias = false`) preserves 100% existing filtering!
        let (preserved_before, _) = crate::resource::pool2_discard_barrier_counts();
        let off_sum = classify_barrier_groups_full(2, groups.as_ptr().cast(), true, false);
        assert_eq!(off_sum.pool2_len, 0);
        assert_eq!(off_sum.flags & BG_HAS_POOL2_ACQUIRE, 0);
        assert_eq!(off_sum.flags & BG_NEED_GLOBAL_UAV, 0);
        assert_eq!(off_sum.bucket_mask(), 0);
        let (preserved_after_off, _) = crate::resource::pool2_discard_barrier_counts();
        assert_eq!(
            preserved_after_off, preserved_before,
            "VICTORY_POOL2_ALIAS=0 must not touch Pool-2 preserved counters"
        );
        let mut off_words = [0u64; MAX_BG_WORDS];
        let off_n = encode_barrier_groups(2, &off_sum, &mut off_words);
        assert_eq!(off_n, 1, "VICTORY_POOL2_ALIAS=0 encodes unchanged 1-word header");
        let (dec_cnt_off, dec_off) = decode_barrier_groups(&off_words[..off_n]);
        assert_eq!(dec_cnt_off, 2);
        assert_eq!(dec_off.pool2_len, 0);

        // Case 2: `VICTORY_POOL2_ALIAS=1` (`pool2_alias = true`) preserves ONLY Pool-2 textures
        // while still filtering non-Pool-2 RT and buffer redundant init barriers!
        let on_sum = classify_barrier_groups_full(2, groups.as_ptr().cast(), true, true);
        assert_ne!(on_sum.flags & BG_HAS_POOL2_ACQUIRE, 0);
        assert_eq!(
            on_sum.flags & BG_NEED_GLOBAL_UAV,
            0,
            "Pool-2 acquire barriers must not spuriously trigger global UAV barriers"
        );
        assert_ne!(
            on_sum.flags & BG_NEED_SYNCED,
            0,
            "Pool-2 UAV acquire should still mark state synced"
        );
        assert_eq!(
            on_sum.pool2_slice(),
            &[
                Pool2AcquireEntry {
                    resource: pool2_rt as usize,
                    after_state: 0x4, // RENDER_TARGET
                },
                Pool2AcquireEntry {
                    resource: pool2_uav as usize,
                    after_state: 0x8, // UNORDERED_ACCESS
                },
                Pool2AcquireEntry {
                    resource: pool2_ds as usize,
                    after_state: 0x10, // DEPTH_WRITE
                },
                Pool2AcquireEntry {
                    resource: pool2_rt as usize,
                    after_state: 0x400, // COPY_DEST
                },
            ]
        );
        let (preserved_after_on, _) = crate::resource::pool2_discard_barrier_counts();
        assert!(
            preserved_after_on >= preserved_after_off + 4,
            "expected >=4 preserved Pool-2 acquire barriers, delta={}",
            preserved_after_on - preserved_after_off
        );

        // Case 3: Thin stream `BARRIER_GROUPS` encode/decode round-trip preserves all Pool-2 acquires.
        let mut on_words = [0u64; MAX_BG_WORDS];
        let on_n = encode_barrier_groups(2, &on_sum, &mut on_words);
        assert_eq!(on_n, 1 + 1 + 4 * 2);
        let (dec_cnt, dec_sum) = decode_barrier_groups(&on_words[..on_n]);
        assert_eq!(dec_cnt, 2);
        assert_ne!(dec_sum.flags & BG_HAS_POOL2_ACQUIRE, 0);
        assert_eq!(dec_sum.pool2_slice(), on_sum.pool2_slice());

        // Case 4: Every preserved Pool-2 `after_state` maps to a strictly RX 6800-legal
        // Enhanced `DISCARD` barrier passing all 4 invariants.
        for acq in dec_sum.pool2_slice() {
            let (sync_after, access_after, layout_after) =
                crate::host::rec::legacy_state_to_enhanced(acq.after_state);
            let tb = D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: sync_after,
                AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
                AccessAfter: access_after,
                LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
                LayoutAfter: layout_after,
                pResource: std::mem::ManuallyDrop::new(None),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    NumMipLevels: 0,
                    FirstArraySlice: 0,
                    NumArraySlices: 0,
                    FirstPlane: 0,
                    NumPlanes: 0,
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            };
            assert_eq!(
                crate::host::rec::validate_rx6800_enhanced_texture_barrier(&tb),
                Ok(()),
                "preserved Pool-2 acquire after_state={:#x} failed RX 6800 check",
                acq.after_state
            );
        }

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(pool2_rt), 0);
        assert_eq!(release(pool2_uav), 0);
        assert_eq!(release(pool2_ds), 0);
        assert_eq!(release(normal_rt), 0);
        assert_eq!(release(buf), 0);
    }
}
