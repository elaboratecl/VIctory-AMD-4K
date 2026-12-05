//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    /// Target handle collected from incomplete queue heads for work-stealing.
    type StealTarget;
    /// Reusable per-lane scratch for [`Work::take_along`].
    type JoinScratch: Default;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Lock-free readiness check safe to run under `Lane`'s mutex.
    /// `None` defers to `ask()` + `met()` outside the lock.
    fn met_fast(&self) -> Option<bool> {
        None
    }
    /// Collects incomplete translation targets from a blocking queue-head item
    /// while `Lane`'s mutex is held.
    fn collect_steal_targets(&self, _out: &mut Vec<Self::StealTarget>) {}
    /// Steals one unit of background work while `Lane::serve` is waiting on
    /// incomplete items, prioritizing `targets`.
    fn steal_work(_targets: &[Self::StealTarget]) -> bool {
        false
    }
    /// Resets per-batch join scratch before attempting to join behind a new head.
    fn reset_join_scratch(_scratch: &mut Self::JoinScratch) {}
    /// Whether `take_along` can currently accept another item.
    fn can_take_along(&self) -> bool {
        true
    }
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Number of contiguous leading sub-items ready to be peeled from a
    /// partially complete folded entry (`0` if none or if all are ready).
    fn ready_prefix_len(&self) -> usize {
        0
    }
    /// Whether prefix peeling of partially complete folded entries should run
    /// when no queue head is completely ready (e.g. GPU idle or low in-flight).
    fn allow_prefix_peel() -> bool {
        false
    }
    /// Peels the first `count` ready sub-items out of a folded entry, returning
    /// the ready prefix items followed by the remaining folded suffix.
    fn peel_prefix(self, _count: usize) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self, _scratch: &mut Self::JoinScratch) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// Renderer port #7 (`crate::port_journal`, from renderer patch #4): a mark taken when an entry is
    /// put in the line (by the thread that puts it, before the line's lock):
    /// the round of the heaps' records begun after that. 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queues whose entries are being done now (they are no longer in `items`;
    /// what any of those queues is given stays behind it all the same).
    running: Vec<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
    /// Threads currently waiting on `moved`.
    waiters: usize,
}

impl<W> State<W> {
    fn is_running(&self, queue: usize) -> bool {
        self.running.contains(&queue)
    }

    fn has_running(&self) -> bool {
        !self.running.is_empty()
    }

    fn add_running(&mut self, queue: usize) {
        if !self.running.contains(&queue) {
            self.running.push(queue);
        }
    }

    fn remove_running(&mut self, queue: usize) {
        if let Some(pos) = self.running.iter().position(|&q| q == queue) {
            self.running.swap_remove(pos);
        }
    }

    fn clear_running(&mut self) {
        self.running.clear();
    }

    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
    dirty: AtomicBool,
    sleeping: AtomicBool,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: Vec::new(),
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
                waiters: 0,
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
            dirty: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds a single item to the end of the line without heap collection.
    pub(super) fn push_one(&self, queue: usize, what: W) {
        let mark = if what.runs() { W::mark_now() } else { 0 };
        let mut state = self.lock();
        Self::put(&mut state, queue, what, mark);
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.is_running(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        self.dirty.store(true, std::sync::atomic::Ordering::SeqCst);
        if self.sleeping.load(std::sync::atomic::Ordering::SeqCst) {
            let mut state = self.lock();
            if state.items.is_empty() {
                return;
            }
            state.asked += 1;
            drop(state);
            self.work.notify_one();
        }
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && !state.has_running() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        state.waiters += 1;
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        if state.presents <= most {
            return;
        }
        state.waiters += 1;
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        if !(state.runs > most && state.served < state.asked) {
            return;
        }
        state.waiters += 1;
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        let mut heads = Vec::new();
        let mut steal_targets = Vec::new();
        let mut steal_queues = Vec::new();
        let mut join_scratch = W::JoinScratch::default();
        let mut stole_tls_warm = false;
        let mut seen_tls_epoch = crate::list::thin::tls_flush_epoch();
        let maybe_flush_steal_tls = |warm: &mut bool, seen_epoch: &mut u64| {
            if !*warm {
                return;
            }
            let cur = crate::list::thin::tls_flush_epoch();
            if cur != *seen_epoch
                || crate::host::emergency_pressure()
                || crate::host::recording_concurrency_cap() != usize::MAX
            {
                *seen_epoch = cur;
                crate::list::thin::flush_steal_tls();
                *warm = false;
            }
        };
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if self.dirty.swap(false, std::sync::atomic::Ordering::SeqCst) {
                        break;
                    }
                    self.sleeping.store(true, std::sync::atomic::Ordering::SeqCst);
                    if self.dirty.swap(false, std::sync::atomic::Ordering::SeqCst) {
                        self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                        break;
                    }
                    if state.items.is_empty() {
                        if stole_tls_warm {
                            let cur = crate::list::thin::tls_flush_epoch();
                            if cur != seen_tls_epoch
                                || crate::host::emergency_pressure()
                                || crate::host::recording_concurrency_cap() != usize::MAX
                            {
                                self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                                drop(state);
                                seen_tls_epoch = cur;
                                crate::list::thin::flush_steal_tls();
                                stole_tls_warm = false;
                                state = self.lock();
                                continue;
                            }
                            let waited = Instant::now();
                            let (back, out) = self
                                .work
                                .wait_timeout(state, Duration::from_secs(2))
                                .unwrap_or_else(|e| e.into_inner());
                            STATS[WAIT_EMPTY].fetch_add(waited.elapsed().as_micros() as u64, Relaxed);
                            state = back;
                            self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                            if out.timed_out() && state.items.is_empty() {
                                drop(state);
                                seen_tls_epoch = crate::list::thin::tls_flush_epoch();
                                crate::list::thin::flush_steal_tls();
                                stole_tls_warm = false;
                                state = self.lock();
                            }
                            continue;
                        }
                        let waited = Instant::now();
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                        STATS[WAIT_EMPTY].fetch_add(waited.elapsed().as_micros() as u64, Relaxed);
                        self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                    } else {
                        // Collect incomplete recordings ONLY from blocking queue-head
                        // `Job::Lists` entries before dropping `state` so stealing
                        // directly unblocks the head's final chunk and never stalls
                        // `victory-submit` on unrelated `ready.submitted` work.
                        Self::collect_head_steal_targets(
                            &state.items,
                            &mut steal_queues,
                            &mut steal_targets,
                        );
                        let has_targets = !steal_targets.is_empty();
                        drop(state);
                        self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                        let waited = Instant::now();
                        let stole = if has_targets {
                            W::steal_work(&steal_targets)
                        } else {
                            false
                        };
                        steal_targets.clear();
                        if stole {
                            stole_tls_warm = true;
                            STATS[WAIT_LISTS].fetch_add(waited.elapsed().as_micros() as u64, Relaxed);
                            maybe_flush_steal_tls(&mut stole_tls_warm, &mut seen_tls_epoch);
                            state = self.lock();
                            break;
                        }
                        maybe_flush_steal_tls(&mut stole_tls_warm, &mut seen_tls_epoch);
                        state = self.lock();
                        if state.asked != state.served
                            || self.dirty.swap(false, std::sync::atomic::Ordering::SeqCst)
                        {
                            break;
                        }
                        self.sleeping.store(true, std::sync::atomic::Ordering::SeqCst);
                        if self.dirty.swap(false, std::sync::atomic::Ordering::SeqCst) {
                            self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                            break;
                        }
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        STATS[WAIT_LISTS].fetch_add(waited.elapsed().as_micros() as u64, Relaxed);
                        state = back;
                        self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next)
            };
            while self.step(limit, &mut heads, &mut join_scratch) {}
            maybe_flush_steal_tls(&mut stole_tls_warm, &mut seen_tls_epoch);
            let notify = {
                let mut state = self.lock();
                state.served = state.served.max(asked);
                state.waiters > 0
            };
            if notify {
                self.moved.notify_all();
            }
        }
    }

    /// Collects steal targets ONLY from the first (head) queued entry of each
    /// queue in FIFO order, never from non-head items behind them.
    fn collect_head_steal_targets(
        items: &VecDeque<Entry<W>>,
        steal_queues: &mut Vec<usize>,
        steal_targets: &mut Vec<W::StealTarget>,
    ) {
        steal_targets.clear();
        steal_queues.clear();
        for e in items.iter() {
            if !steal_queues.contains(&e.queue) {
                steal_queues.push(e.queue);
                e.what.collect_steal_targets(steal_targets);
            }
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn look(&self, limit: u64) {
        self.look_with(limit, false);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn look_with(&self, limit: u64, allow_cross_queue: bool) {
        let mut heads = Vec::new();
        let mut join_scratch = W::JoinScratch::default();
        while self.step_inner(limit, &mut heads, &mut join_scratch, allow_cross_queue, W::allow_prefix_peel()) {}
    }

    #[cfg(test)]
    fn look_with_peel(&self, limit: u64, allow_cross_queue: bool, allow_prefix_peel: bool) {
        let mut heads = Vec::new();
        let mut join_scratch = W::JoinScratch::default();
        while self.step_inner(limit, &mut heads, &mut join_scratch, allow_cross_queue, allow_prefix_peel) {}
    }

    fn insert_parts(
        items: &mut VecDeque<Entry<W>>,
        at: usize,
        number: u64,
        queue: usize,
        mark: u64,
        parts: Vec<W>,
    ) {
        if at == 0 {
            for what in parts.into_iter().rev() {
                items.push_front(Entry { number, queue, what, mark });
            }
        } else if at >= items.len() {
            items.extend(parts.into_iter().map(|what| Entry { number, queue, what, mark }));
        } else {
            let mut tail = items.split_off(at);
            items.extend(parts.into_iter().map(|what| Entry { number, queue, what, mark }));
            items.append(&mut tail);
        }
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(
        &self,
        limit: u64,
        heads: &mut Vec<(u64, usize, Option<W::Ask>, bool, Option<bool>)>,
        join_scratch: &mut W::JoinScratch,
    ) -> bool {
        self.step_inner(limit, heads, join_scratch, cross_queue_join(), W::allow_prefix_peel())
    }

    fn step_inner(
        &self,
        limit: u64,
        heads: &mut Vec<(u64, usize, Option<W::Ask>, bool, Option<bool>)>,
        join_scratch: &mut W::JoinScratch,
        allow_cross_queue: bool,
        allow_prefix_peel: bool,
    ) -> bool {
        heads.clear();
        let mut folded = false;
        let mut has_present = false;
        let mut fast_pick: Option<(Entry<W>, u64)> = None;
        let forces = super::forces();
        {
            let mut state = self.lock();
            let mut first_number = None;
            let mut fast_idx = None;
            for (idx, e) in state.items.iter().enumerate() {
                if e.number >= limit {
                    break;
                }
                has_present |= e.what.shows();
                if !heads.iter().any(|h| h.1 == e.queue) {
                    let first = *first_number.get_or_insert(e.number);
                    let shows = e.what.shows();
                    let mf = e.what.met_fast();
                    let ready_now = match mf {
                        Some(true) => !shows || e.number == first || !forces,
                        Some(false) => false,
                        None => false,
                    };
                    if ready_now && heads.iter().all(|h| h.4 == Some(false)) && fast_idx.is_none() {
                        fast_idx = Some(idx);
                        break;
                    }
                    let ask = if mf.is_none() { e.what.ask() } else { None };
                    heads.push((e.number, e.queue, ask, shows, mf));
                    folded |= e.what.folded();
                }
            }
            if let Some(idx) = fast_idx
                && let Some(entry) = state.items.remove(idx)
            {
                state.add_running(entry.queue);
                let floor = state.floor(entry.queue);
                fast_pick = Some((entry, floor));
            }
        }
        let (mut entry, forced, mut floor) = if let Some((entry, floor)) = fast_pick {
            (entry, false, floor)
        } else {
            let Some(&(first, ..)) = heads.first() else {
                return false;
            };
            let ready = heads.iter().find(|(number, _, ask, shows, mf)| match mf {
                Some(true) => !shows || *number == first || !forces,
                Some(false) => false,
                None => match ask {
                    Some(ask) => W::met(ask),
                    None => !shows || *number == first || !forces,
                },
            });
            let (number, forced) = match ready {
                Some(head) => (head.0, false),
                None => {
                    // Prefix streaming: when no queue head is completely ready and the GPU
                    // is idle/low-in-flight (`allow_prefix_peel`), peel contiguous ready
                    // leading lists from the oldest partially-translated folded head so
                    // GPU execution overlaps with remaining thin-worker translation.
                    if folded && allow_prefix_peel {
                        let peeled = {
                            let mut state = self.lock();
                            let mut found = None;
                            for &(head_num, ..) in heads.iter() {
                                if let Some(at) = state.items.iter().position(|e| e.number == head_num) {
                                    let count = if state.items[at].what.folded() {
                                        state.items[at].what.ready_prefix_len()
                                    } else {
                                        0
                                    };
                                    if count > 0 {
                                        if let Some(entry) = state.items.remove(at) {
                                            state.add_running(entry.queue);
                                            found = Some((entry, count));
                                        }
                                        break;
                                    }
                                }
                            }
                            found
                        };
                        if let Some((entry, count)) = peeled {
                            let (number, queue, old_runs, mark) =
                                (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
                            let parts = entry.what.peel_prefix(count);
                            let new_runs = parts.iter().filter(|p| p.runs()).count();
                            let notify = {
                                let mut state = self.lock();
                                state.clear_running();
                                state.runs = state.runs - old_runs + new_runs;
                                let at = state.items.iter().position(|e| e.number > number).unwrap_or(state.items.len());
                                Self::insert_parts(&mut state.items, at, number, queue, mark, parts);
                                state.waiters > 0
                            };
                            if notify {
                                self.moved.notify_all();
                            }
                            return true;
                        }
                    }
                    if folded || !forces || !has_present {
                        return false;
                    }
                    (first, true)
                }
            };
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.add_running(entry.queue);
            let floor = state.floor(entry.queue);
            (entry, forced, floor)
        };
        if entry.what.folded() {
            let (number, queue, old_runs, mark) =
                (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
            let mut parts = entry.what.unfold();
            let new_runs = parts.iter().filter(|p| p.runs()).count();
            if parts.len() == 1 && !parts[0].folded() && parts[0].ask().is_none() {
                let what = parts.pop().unwrap();
                if new_runs != old_runs {
                    let mut state = self.lock();
                    state.runs = state.runs - old_runs + new_runs;
                }
                entry = Entry { number, queue, what, mark };
            } else {
                let notify = {
                    let mut state = self.lock();
                    state.clear_running();
                    state.runs = state.runs - old_runs + new_runs;
                    let at = state.items.iter().position(|e| e.number > number).unwrap_or(state.items.len());
                    Self::insert_parts(&mut state.items, at, number, queue, mark, parts);
                    state.waiters > 0
                };
                if notify {
                    self.moved.notify_all();
                }
                return true;
            }
        }
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        let mut mark = entry.mark;
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            let later = W::mark_later();
            if later != 0 {
                self.lock().raise(entry.queue, later);
                floor = floor.max(later);
            }
        }
        if runs > 0 && !forced && entry.what.can_take_along() {
            W::reset_join_scratch(join_scratch);
        }
        let mut rejected_queues: Vec<usize> = Vec::new();
        while runs > 0 && !forced && entry.what.can_take_along() {
            let next = {
                let mut state = self.lock();
                let same_at = if !rejected_queues.contains(&entry.queue) {
                    state.items.iter().position(|e| e.queue == entry.queue && e.number < limit)
                } else {
                    None
                };
                let picked_idx = match same_at {
                    // Presents can never be taken along with a submission: avoid
                    // removing and re-inserting them in the deque.
                    Some(at) if state.items[at].what.shows() => {
                        if allow_cross_queue {
                            rejected_queues.push(entry.queue);
                        }
                        None
                    }
                    Some(at) => Some(at),
                    None => None,
                };
                let picked_idx = picked_idx.or_else(|| {
                    if !allow_cross_queue {
                        return None;
                    }
                    // Cross-queue join (`VICTORY_CROSS_QUEUE_JOIN=1`, default OFF):
                    // strictly head-only for every other queue (invariant b).
                    let mut seen_other: Vec<usize> = Vec::new();
                    for (idx, e) in state.items.iter().enumerate() {
                        if e.number >= limit || e.what.shows() {
                            break;
                        }
                        if e.queue == entry.queue || seen_other.contains(&e.queue) {
                            continue;
                        }
                        seen_other.push(e.queue);
                        if rejected_queues.contains(&e.queue) {
                            continue;
                        }
                        return Some(idx);
                    }
                    None
                });
                picked_idx.and_then(|at| {
                    let other_q = state.items[at].queue;
                    let was_running = state.is_running(other_q);
                    // Mark `other_q` running BEFORE dropping the lock so concurrent
                    // `push_behind(other_q, false, ...)` never bypasses this batch
                    // (invariant a).
                    state.add_running(other_q);
                    let q_floor = state.floor(other_q);
                    state.items.remove(at).map(|e| (at, e, q_floor, !was_running))
                })
            };
            let Some((at, next, q_floor, added_running)) = next else {
                break;
            };
            if next.what.folded() {
                let free = match next.what.met_fast() {
                    Some(v) => v,
                    None => next.what.ask().is_none_or(|ask| W::met(&ask)),
                };
                if free {
                    let (number, queue, old_runs, nmark) =
                        (next.number, next.queue, usize::from(next.what.runs()), next.mark);
                    let parts = next.what.unfold();
                    let new_runs = parts.iter().filter(|p| p.runs()).count();
                    let mut parts_iter = parts.into_iter();
                    let mut raised_later = 0u64;
                    let mut accepted_any = false;
                    let mut rejected = None;
                    while let Some(part) = parts_iter.next() {
                        if !entry.what.can_take_along() || part.shows() || part.folded() {
                            rejected = Some(part);
                            break;
                        }
                        let waits = part.ask().is_some() && part.raises();
                        match entry.what.take_along(part, join_scratch) {
                            Ok(run) => {
                                accepted_any = true;
                                runs += usize::from(run);
                                mark = mark.max(nmark);
                                floor = floor.max(q_floor);
                                if waits {
                                    let later = W::mark_later();
                                    if later != 0 {
                                        raised_later = raised_later.max(later);
                                        floor = floor.max(later);
                                    }
                                }
                            }
                            Err(part) => {
                                rejected = Some(part);
                                break;
                            }
                        }
                    }
                    if new_runs != old_runs
                        || raised_later != 0
                        || rejected.is_some()
                        || (added_running && !accepted_any)
                    {
                        let mut state = self.lock();
                        state.runs = state.runs - old_runs + new_runs;
                        if raised_later != 0 {
                            state.raise(queue, raised_later);
                        }
                        if added_running && !accepted_any {
                            state.remove_running(queue);
                        }
                        if let Some(first) = rejected {
                            if parts_iter.len() == 0 {
                                state.items.insert(at, Entry { number, queue, what: first, mark: nmark });
                            } else {
                                let mut rest = Vec::with_capacity(1 + parts_iter.len());
                                rest.push(first);
                                rest.extend(parts_iter);
                                Self::insert_parts(&mut state.items, at, number, queue, nmark, rest);
                            }
                            if allow_cross_queue {
                                rejected_queues.push(queue);
                                continue;
                            }
                            break;
                        }
                    }
                    continue;
                }
                let rejected_q = next.queue;
                {
                    let mut state = self.lock();
                    state.items.insert(at, next);
                    if added_running {
                        state.remove_running(rejected_q);
                    }
                }
                if allow_cross_queue {
                    rejected_queues.push(rejected_q);
                    continue;
                }
                break;
            }
            let Entry { number, queue, what, mark: theirs } = next;
            let waits = what.ask().is_some() && what.raises();
            match entry.what.take_along(what, join_scratch) {
                Ok(run) => {
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    floor = floor.max(q_floor);
                    if waits {
                        let later = W::mark_later();
                        if later != 0 {
                            self.lock().raise(queue, later);
                            floor = floor.max(later);
                        }
                    }
                }
                Err(what) => {
                    {
                        let mut state = self.lock();
                        state.items.insert(at, Entry { number, queue, what, mark: theirs });
                        if added_running {
                            state.remove_running(queue);
                        }
                    }
                    if allow_cross_queue {
                        rejected_queues.push(queue);
                        continue;
                    }
                    break;
                }
            }
        }
        if runs > 0 {
            entry.what.marked(mark.max(floor));
        }
        entry.what.go(forced);
        let notify = {
            let mut state = self.lock();
            state.clear_running();
            state.presents -= usize::from(shows);
            state.runs -= runs;
            state.waiters > 0
        };
        if notify {
            self.moved.notify_all();
        }
        true
    }
}

/// Whether idle-card early-flush is enabled (`VICTORY_IDLE_FLUSH`, default ON
/// unless `"0"`): when the GPU has zero flights in the air (`started <= finished`),
/// caps join batch size so the first ready submission kicks GPU execution
/// immediately instead of leaving the card idle behind mega-batch preparation.
fn idle_flush_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_IDLE_FLUSH").is_none_or(|v| v != "0"))
}

/// Join caps used only while the GPU has zero flights in flight:
/// `(VICTORY_IDLE_FLUSH_PARTS, VICTORY_IDLE_FLUSH_LISTS)`, defaulting to `(2, 8)`.
fn idle_flush_caps() -> (usize, usize) {
    static CAPS: OnceLock<(usize, usize)> = OnceLock::new();
    *CAPS.get_or_init(|| {
        let parts = number("VICTORY_IDLE_FLUSH_PARTS").unwrap_or(2).max(1);
        let lists = number("VICTORY_IDLE_FLUSH_LISTS").unwrap_or(8).max(1);
        (parts, lists)
    })
}

/// Pure join cap selector: tightens `(most, most_lists)` when the GPU is idle
/// (`in_flight == 0`) and `idle_flush` is enabled, otherwise returns full caps.
#[inline]
fn effective_join_caps(
    most: usize,
    most_lists: usize,
    in_flight: u64,
    idle_flush: bool,
    idle_parts: usize,
    idle_lists: usize,
) -> (usize, usize) {
    if most < 2 || !idle_flush || in_flight > 0 {
        (most, most_lists)
    } else {
        (most.min(idle_parts.max(1)), most_lists.min(idle_lists.max(1)))
    }
}

/// Current join limits for [`Job::can_take_along`] / [`Job::take_along`].
#[inline]
fn job_join_caps() -> (usize, usize) {
    let (most, most_lists) = crate::host::joins();
    if most < 2 || !idle_flush_on() {
        return (most, most_lists);
    }
    let (started, finished) = crate::host::submissions();
    let in_flight = started.saturating_sub(finished);
    let (idle_parts, idle_lists) = idle_flush_caps();
    effective_join_caps(most, most_lists, in_flight, true, idle_parts, idle_lists)
}

/// Whether prefix streaming of partially-translated `Job::Lists` batches is
/// enabled (`VICTORY_PREFIX_STREAM`, default ON unless `"0"`): when no queue
/// head is completely ready and the GPU has `<= 1` flight in the air, peels
/// contiguous already-translated leading lists and dispatches them immediately
/// instead of letting the card sit idle behind remaining thin-worker lists.
fn prefix_stream_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PREFIX_STREAM").is_none_or(|v| v != "0"))
}

/// Pure prefix-streaming policy: peels only when enabled, the GPU is idle or
/// low-in-flight (`in_flight <= 1`), and strictly a non-empty proper prefix of
/// the batch (`0 < ready_prefix < total`) has finished translating.
#[inline]
fn prefix_stream_should_peel(ready_prefix: usize, total: usize, in_flight: u64, enabled: bool) -> bool {
    enabled && in_flight <= 1 && ready_prefix > 0 && ready_prefix < total
}

/// Whether cross-queue `take_along` joining is enabled (`VICTORY_CROSS_QUEUE_JOIN=1`,
/// default OFF; also disabled when `VICTORY_MEGA_FLIGHT=0`).
fn cross_queue_join() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::host::mega_flight()
        && *ON.get_or_init(|| std::env::var_os("VICTORY_CROSS_QUEUE_JOIN").is_some_and(|v| v == "1"))
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the remaining suffix starts at `offset` (`0` initially; advanced in
    /// place without reallocating when prefix streaming peels ready heads).
    Lists(usize, Recordings, usize),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(usize, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(usize, u64)>),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings, usize),
}

impl Work for Job {
    type Ask = Ask;
    type StealTarget = std::sync::Arc<crate::list::thin::Recording>;
    type JoinScratch = crate::host::JoinScratch;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists, offset) => Some(Ask::Lists(lists.clone(), *offset)),
            _ => None,
        }
    }

    fn collect_steal_targets(&self, out: &mut Vec<std::sync::Arc<crate::list::thin::Recording>>) {
        if let Job::Lists(_, recordings, offset) = self {
            for r in &recordings[*offset..] {
                if !r.done() {
                    out.push(r.clone());
                }
            }
        }
    }

    fn steal_work(targets: &[std::sync::Arc<crate::list::thin::Recording>]) -> bool {
        crate::list::thin::steal_blocking(targets)
    }

    fn reset_join_scratch(scratch: &mut crate::host::JoinScratch) {
        scratch.reset();
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings, offset) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings[offset..].iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue as This, &lists);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings, offset) = ask {
            recordings[*offset..].iter().for_each(|r| r.wait());
        }
    }

    fn ready_prefix_len(&self) -> usize {
        let Job::Lists(_, recordings, offset) = self else {
            return 0;
        };
        let rem = &recordings[*offset..];
        let ready = rem.iter().take_while(|r| r.done()).count();
        if ready > 0 && ready < rem.len() { ready } else { 0 }
    }

    fn allow_prefix_peel() -> bool {
        if !prefix_stream_on() {
            return false;
        }
        let (started, finished) = crate::host::submissions();
        let in_flight = started.saturating_sub(finished);
        prefix_stream_should_peel(1, 2, in_flight, true)
    }

    fn peel_prefix(self, count: usize) -> Vec<Self> {
        let Job::Lists(queue, recordings, offset) = self else {
            return vec![self];
        };
        let rem = &recordings[offset..];
        let n = count.min(rem.len());
        if n == 0 {
            return vec![Job::Lists(queue, recordings, offset)];
        }
        if n >= rem.len() {
            return Job::Lists(queue, recordings, offset).unfold();
        }
        let lists: Vec<This> = rem[..n].iter().map(|r| r.back()).collect();
        let mut jobs = jobs_of(queue as This, &lists);
        let prefix_runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        // Remaining `Job::Lists` keeps the original `1` in `QUEUED`.
        QUEUED.fetch_add(prefix_runs, Relaxed);
        STATS[RUNS].fetch_add(prefix_runs, Relaxed);
        STATS[PREFIX_PEEL].fetch_add(1, Relaxed);
        jobs.push(Job::Lists(queue, recordings, offset + n));
        jobs
    }

    fn mark_now() -> u64 {
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the lane does what is before
        // the part behind the wait.)
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::port_journal::on() {
            return true;
        }
        match self {
            Job::Value(wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::port_journal::set_mark(mark);
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings, offset) => recordings[*offset..].iter().all(|r| r.done()),
        }
    }

    fn met_fast(&self) -> Option<bool> {
        match self {
            &Job::Wait(fence, value) => Some(crate::fence::completed(fence as This) >= value),
            Job::Lists(_, recordings, offset) => Some(recordings[*offset..].iter().all(|r| r.done())),
            Job::Value(wait) => wait.met().then_some(true),
            _ => Some(true),
        }
    }

    fn can_take_along(&self) -> bool {
        let (most, most_lists) = job_join_caps();
        most >= 2
            && match self {
                Job::Run(_, _, order) => order.is_empty() || order.len() < most_lists,
                Job::Joined(_, _, order, parts, _) => {
                    order.is_empty() || (1 + parts.len() < most && order.len() < most_lists)
                }
                _ => false,
            }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn take_along(&mut self, next: Job, scratch: &mut crate::host::JoinScratch) -> Result<bool, Job> {
        let (most, most_lists) = job_join_caps();
        if most < 2 {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (count, lists, signals) = match self {
            Job::Run(_, lists, order) => (1, (&*lists, &*order), &[][..]),
            Job::Joined(_, lists, order, parts, signals) => (1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let met = wait.met()
                    || hosts().any(|list| crate::host::will_meet(list, wait))
                    || crate::host::late_met_known(wait) == Some(true);
                if !met {
                    return Err(next);
                }
            }
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value && !signals.iter().any(|&(f, v)| f == fence && v >= value) {
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                if !lists.1.is_empty() && (count >= most || lists.1.len() + order.len() > most_lists) {
                    return Err(next);
                }
                let ok = if order.is_empty() {
                    true
                } else if order.len() <= 32 {
                    let mut stack = [more[order[0]].host(); 32];
                    for (dst, &i) in stack.iter_mut().zip(order.iter()) {
                        *dst = more[i].host();
                    }
                    scratch.try_join(hosts(), &stack[..order.len()])
                } else {
                    let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                    scratch.try_join(hosts(), &runs)
                };
                if !ok {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) | Job::Lists(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => (queue, lists, order, parts, signals),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        let is_present = matches!(self, Job::Present(..));
        let is_run = matches!(self, Job::Run(..) | Job::Joined(..));
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, lists, order) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                }
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(texture, overlay, shown) => {
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (&ov.texture, st)
                    });
                    super::show_planes(&texture.texture, state, over, shown);
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        // (The mark was this submission's alone.)
        crate::port_journal::set_mark(0);
        crate::phase2_prof::flush_tls();
        let us = began.elapsed().as_micros() as u64;
        STATS[BUSY].fetch_add(us, Relaxed);
        if is_run {
            STATS[BUSY_RUN].fetch_add(us, Relaxed);
            crate::port_cbv::TRACE_US[2].fetch_add(us, Relaxed);
        } else if is_present {
            STATS[BUSY_PRESENT].fetch_add(us, Relaxed);
            crate::port_cbv::TRACE_US[3].fetch_add(us, Relaxed);
            trace_present();
        }
    }
}

static LANE: Lane<Job> = Lane::new();

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present.
static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
const BUSY_RUN: usize = 11;
const BUSY_PRESENT: usize = 12;
const WAIT_LISTS: usize = 13;
const WAIT_EMPTY: usize = 14;
const PREFIX_PEEL: usize = 15;

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// Submits already-closed Direct-to-COM `Detached` host lists directly into
/// the async submission `LANE` in exact FIFO order alongside `thin` `Job::Lists`,
/// `Signal`, `Wait`, and `Present`, with zero `Recording::wait()` and zero `thin`
/// worker synchronization.
pub(super) fn submit_direct(
    this: This,
    taken: Vec<crate::list::Detached>,
    order: Vec<usize>,
) {
    if order.is_empty() {
        return;
    }
    let queue = this as usize;
    let before = QUEUED.fetch_add(1, Relaxed);
    STATS[RUNS].fetch_add(1, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + 1, Relaxed);
    LANE.push_one(queue, Job::Run(queue, taken, order));
    room(before + 1);
}

/// Submits a slice of Direct-to-COM command lists to queue `this` in exact FIFO
/// order through `LANE`:
/// - Uncut lists take the zero-`Vec<Job>` fast path (`detach_direct` -> [`submit_direct`]).
/// - Lists cut at memory waits (`cut_list`) are split into `(Job::Value*, Job::Run)`
///   parts and pushed atomically via `LANE.push` so memory waits preserve strict FIFO order.
pub(super) fn submit_direct_lists(this: This, lists: &[This]) {
    if lists.is_empty() {
        return;
    }
    let queue = this as usize;
    let first = lists
        .iter()
        .position(|&l| crate::list::cut_list(l))
        .unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT DIRECT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    if first == lists.len() {
        let (taken, order) = crate::list::detach_direct(lists);
        submit_direct(this, taken, order);
        return;
    }
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach_direct(&lists[..first]);
        if !order.is_empty() {
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
        jobs.extend(waits.into_iter().map(Job::Value));
        if !order.is_empty() {
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    if jobs.is_empty() {
        return;
    }
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    room(before + runs);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push_one(queue, Job::Lists(queue, recordings, 0));
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(Job::Value));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let fence = fence as usize;
    LANE.push_behind(this as usize, false, Job::Signal(fence, value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(fence as usize, value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push_one(this as usize, Job::Present(texture, overlay, shown));
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// Optional diagnostic telemetry emitted every 5 s from `Job::Present`
/// (`VICTORY_SUBMIT_TRACE=1`, default off). Works even when the display is
/// asleep/occluded (`DXGI_STATUS_OCCLUDED`) without altering `Meter` counters.
fn trace_present() {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_TRACE").is_some_and(|v| v == "1")) {
        return;
    }
    struct Prev {
        at: Instant,
        frames: u32,
        busy: u64,
        runs: u64,
        joined: u64,
        drawn: u64,
        prep: [u64; 4],
        card: [u64; 4],
        upq: [u64; 4],
        cbv: [u64; 7],
        us: [u64; 4],
        heap_us: u64,
    }
    static STATE: Mutex<Option<Prev>> = Mutex::new(None);
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    static PRESENTED_TOTAL: AtomicU64 = AtomicU64::new(0);
    let total_presented = PRESENTED_TOTAL.fetch_add(1, Relaxed) + 1;
    let now = Instant::now();
    let cur_prep = || std::array::from_fn(|i| crate::host::PREPARING[i].load(Relaxed));
    let cur_card = || std::array::from_fn(|i| crate::port_cbv::TRACE_CARD_STEPS[i].load(Relaxed));
    let cur_upq = || std::array::from_fn(|i| crate::port_cbv::TRACE_UPQ[i].load(Relaxed));
    let cur_us = || std::array::from_fn(|i| crate::port_cbv::TRACE_US[i].load(Relaxed));
    let prev = guard.get_or_insert_with(|| Prev {
        at: now,
        frames: 0,
        busy: STATS[BUSY].load(Relaxed),
        runs: STATS[RUNS].load(Relaxed),
        joined: STATS[JOINED].load(Relaxed),
        drawn: crate::draw::drawn(),
        prep: cur_prep(),
        card: cur_card(),
        upq: cur_upq(),
        cbv: crate::port_cbv::trace_snapshot(),
        us: cur_us(),
        heap_us: crate::draw::HEAP_BUFFER_MICROS.load(Relaxed),
    });
    prev.frames += 1;
    let elapsed = now.duration_since(prev.at);
    if elapsed < Duration::from_secs(5) {
        return;
    }
    let f = f64::from(prev.frames).max(1.0);
    let secs = elapsed.as_secs_f64();
    let fps = f / secs;
    let ms = secs * 1000.0 / f;
    let busy = STATS[BUSY].load(Relaxed);
    let runs = STATS[RUNS].load(Relaxed);
    let joined = STATS[JOINED].load(Relaxed);
    let drawn = crate::draw::drawn();
    let prep = cur_prep();
    let card = cur_card();
    let upq = cur_upq();
    let cbv = crate::port_cbv::trace_snapshot();
    let us = cur_us();
    let heap_us = crate::draw::HEAP_BUFFER_MICROS.load(Relaxed);
    let d_busy = busy.saturating_sub(prev.busy) as f64 / 1000.0 / f;
    let d_runs = runs.saturating_sub(prev.runs) as f64 / f;
    let d_joined = joined.saturating_sub(prev.joined) as f64 / f;
    let d_drawn = drawn.saturating_sub(prev.drawn) as f64 / f;
    let copy_ms = prep[0].saturating_sub(prev.prep[0]) as f64 / 1000.0 / f;
    let copy_mb = prep[1].saturating_sub(prev.prep[1]) as f64 / 1e6 / f;
    let tex_ms = prep[2].saturating_sub(prev.prep[2]) as f64 / 1000.0 / f;
    let tex_mb = prep[3].saturating_sub(prev.prep[3]) as f64 / 1e6 / f;
    let card_fills = card[0].saturating_sub(prev.card[0]) as f64 / f;
    let card_copies = card[1].saturating_sub(prev.card[1]) as f64 / f;
    let card_kb = card[2].saturating_sub(prev.card[2]) as f64 / 1024.0 / f;
    let card_ref = card[3].saturating_sub(prev.card[3]) as f64 / f;
    let upq_subs = upq[0].saturating_sub(prev.upq[0]) as f64 / f;
    let upq_mb = upq[1].saturating_sub(prev.upq[1]) as f64 / 1_048_576.0 / f;
    let cbv_place = cbv[0].saturating_sub(prev.cbv[0]) as f64 / f;
    let cbv_shadow = cbv[5].saturating_sub(prev.cbv[5]) as f64 / f;
    let cbv_shadow_kb = cbv[6].saturating_sub(prev.cbv[6]) as f64 / 1024.0 / f;
    let cbv_copy = cbv[2].saturating_sub(prev.cbv[2]) as f64 / f;
    let cbv_align = cbv[3].saturating_sub(prev.cbv[3]) as f64 / f;
    let card_ms = us[0].saturating_sub(prev.us[0]) as f64 / 1000.0 / f;
    let upq_ms = us[1].saturating_sub(prev.us[1]) as f64 / 1000.0 / f;
    let run_ms = us[2].saturating_sub(prev.us[2]) as f64 / 1000.0 / f;
    let pres_ms = us[3].saturating_sub(prev.us[3]) as f64 / 1000.0 / f;
    let d_heap_ms = heap_us.saturating_sub(prev.heap_us) as f64 / 1000.0 / f;
    tracing::info!(
        "SUBMIT_TRACE: {fps:.2} fps ({ms:.1} ms/f) | busy={d_busy:.1}ms(run={run_ms:.1} pres={pres_ms:.1} card={card_ms:.1} upq={upq_ms:.1}) \
         runs={d_runs:.1} joined={d_joined:.1} draws={d_drawn:.0} | \
         copies={copy_ms:.1}ms/{copy_mb:.1}MB tex={tex_ms:.1}ms/{tex_mb:.1}MB heap_buf={d_heap_ms:.1}ms | \
         card_steps={card_fills:.0}f/{card_copies:.1}c/{card_kb:.0}KB/ref={card_ref:.2} | upq={upq_subs:.1}s/{upq_mb:.1}MB | \
         port_cbv=place:{cbv_place:.0} shadow:{cbv_shadow:.0}({cbv_shadow_kb:.0}KB) copy:{cbv_copy:.0} unalign:{cbv_align:.0}"
    );
    crate::phase2_prof::emit_breakdown(total_presented);
    *prev = Prev { at: now, frames: 0, busy, runs, joined, drawn, prep, card, upq, cbv, us, heap_us };
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms; threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS); work split: run {:.1} ms, present {:.1} ms; lane waited: lists {:.1} ms, title_empty {:.1} ms; prefix_peels {:.1}",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames,
        ms(BUSY_RUN),
        ms(BUSY_PRESENT),
        ms(WAIT_LISTS),
        ms(WAIT_EMPTY),
        s[PREFIX_PEEL] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        type StealTarget = ();
        type JoinScratch = ();
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..))
        }
        fn take_along(&mut self, next: T, _: &mut ()) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Renderer port #7: a submission is done with the mark taken when it
    /// was put in the line, or, behind a wait of its queue, at least the one
    /// taken when that wait went (what is behind a wait may be written only
    /// before it is met); one taken along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while !lane.lock().has_running() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }

    #[test]
    fn head_only_steal_collects_only_blocking_queue_heads() {
        enum StealJob {
            Head(&'static str),
            Wait,
        }
        impl Work for StealJob {
            type Ask = ();
            type StealTarget = &'static str;
            type JoinScratch = ();
            fn ask(&self) -> Option<()> { Some(()) }
            fn met(_: &()) -> bool { false }
            fn collect_steal_targets(&self, out: &mut Vec<&'static str>) {
                if let StealJob::Head(name) = self {
                    out.push(name);
                }
            }
            fn shows(&self) -> bool { false }
            fn runs(&self) -> bool { matches!(self, StealJob::Head(..)) }
            fn go(self, _: bool) {}
        }

        let lane: Lane<StealJob> = Lane::new();
        lane.push(1, [StealJob::Head("q1-head"), StealJob::Head("q1-second")]);
        lane.push(2, [StealJob::Wait, StealJob::Head("q2-behind-wait")]);
        lane.push(3, [StealJob::Head("q3-head")]);

        let state = lane.lock();
        let mut queues = Vec::new();
        let mut targets = Vec::new();
        Lane::collect_head_steal_targets(&state.items, &mut queues, &mut targets);
        assert_eq!(
            targets,
            ["q1-head", "q3-head"],
            "must only collect blocking queue heads, never non-head queued entries"
        );
    }

    #[test]
    fn cross_queue_join_keeps_joined_queues_running_and_propagates_floor() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());

        // Raise queue 2's floor to 42 via a met wait on queue 2.
        NOW.set(10);
        LATER.set(42);
        crate::fence::set(f as This, 1);
        lane.push(2, [T::Wait(f, 1)]);
        look(&lane);
        MARKS.take();

        // Queue 1 has "a" (mark 11), Queue 2 has "b" (mark 12) + blocked wait + "behind",
        // Queue 3 has "c" (mark 13). With cross-queue join enabled, "a" joins "b" and "c"
        // (head-only: "behind" stays behind queue 2's unmet wait), and the joined mark
        // must be raised by queue 2's floor (42).
        NOW.set(11);
        lane.push(1, [part("a")]);
        NOW.set(12);
        lane.push(2, [part("b"), T::Wait(f, 99), part("behind")]);
        NOW.set(13);
        lane.push(3, [part("c")]);
        let limit = lane.lock().next;
        lane.look_with(limit, true);
        assert_eq!(*log.lock().unwrap(), ["a+b+c"]);
        assert_eq!(MARKS.take(), [("a+b+c".to_string(), 42)]);

        // Multi-queue `state.running` protects `push_behind(other_q, false, ...)`:
        // while queue 2 is marked running (joined into an in-flight batch), a signal
        // on queue 2 must be enqueued rather than executing `now()` out of order.
        {
            let mut state = lane.lock();
            state.items.clear();
            state.runs = 0;
            state.add_running(1);
            state.add_running(2);
        }
        let mut ran_now = false;
        lane.push_behind(2, false, T::Signal(f, 5, log.clone()), || ran_now = true);
        assert!(!ran_now, "push_behind must queue behind an in-flight cross-queue joined queue");
        assert_eq!(lane.lock().items.len(), 1);
        lane.lock().clear_running();
    }

    #[test]
    fn idle_flush_tightens_join_caps_only_when_gpu_idle() {
        // GPU idle (0 in flight) with idle_flush enabled: tightens to (2, 8).
        assert_eq!(effective_join_caps(8, 96, 0, true, 2, 8), (2, 8));
        // GPU busy (>=1 in flight): preserves full mega-flight caps.
        assert_eq!(effective_join_caps(8, 96, 1, true, 2, 8), (8, 96));
        assert_eq!(effective_join_caps(8, 96, 4, true, 2, 8), (8, 96));
        // Feature disabled (`VICTORY_IDLE_FLUSH=0`): preserves full caps even when idle.
        assert_eq!(effective_join_caps(8, 96, 0, false, 2, 8), (8, 96));
        // Joining disabled (`VICTORY_JOIN_PARTS=1`): stays disabled.
        assert_eq!(effective_join_caps(1, 96, 0, true, 2, 8), (1, 96));
        // Never raises caps above user-configured `most` / `most_lists`.
        assert_eq!(effective_join_caps(2, 4, 0, true, 4, 8), (2, 4));
    }

    #[test]
    fn single_part_folded_unfold_preserves_runs_and_queue_floor() {
        enum FoldJob {
            Folded(&'static str, Log),
            Run(&'static str, Log),
            Wait(usize, u64),
        }
        impl Work for FoldJob {
            type Ask = (usize, u64);
            type StealTarget = ();
            type JoinScratch = ();
            fn ask(&self) -> Option<(usize, u64)> {
                match self {
                    &FoldJob::Wait(f, v) => Some((f, v)),
                    _ => None,
                }
            }
            fn met(ask: &(usize, u64)) -> bool {
                crate::fence::completed(ask.0 as This) >= ask.1
            }
            fn met_fast(&self) -> Option<bool> {
                match self {
                    &FoldJob::Wait(f, v) => Some(crate::fence::completed(f as This) >= v),
                    _ => Some(true),
                }
            }
            fn shows(&self) -> bool { false }
            fn runs(&self) -> bool { matches!(self, FoldJob::Folded(..) | FoldJob::Run(..)) }
            fn folded(&self) -> bool { matches!(self, FoldJob::Folded(..)) }
            fn unfold(self) -> Vec<Self> {
                match self {
                    FoldJob::Folded(name, log) => vec![FoldJob::Run(name, log)],
                    other => vec![other],
                }
            }
            fn go(self, _: bool) {
                if let FoldJob::Run(name, log) = self {
                    log.lock().unwrap().push(name.into());
                }
            }
            fn mark_now() -> u64 { NOW.get() }
            fn mark_later() -> u64 { LATER.get() }
            fn marked(&mut self, mark: u64) {
                if let FoldJob::Run(name, _) = self {
                    MARKS.with(|m| m.borrow_mut().push(((*name).into(), mark)));
                }
            }
        }

        let lane: Lane<FoldJob> = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        crate::fence::set(f as This, 1);
        LATER.set(77);
        NOW.set(10);
        MARKS.take();
        lane.push(1, [FoldJob::Wait(f, 1), FoldJob::Folded("folded-one", log.clone())]);
        let limit = lane.lock().next;
        lane.look(limit);
        assert_eq!(*log.lock().unwrap(), ["folded-one"]);
        assert_eq!(MARKS.take(), [("folded-one".to_string(), 77)]);
        let st = lane.lock();
        assert_eq!((st.runs, st.items.len()), (0, 0));
    }

    #[test]
    fn prefix_stream_policy_gates_on_in_flight_and_proper_prefix() {
        assert!(prefix_stream_should_peel(1, 4, 0, true));
        assert!(prefix_stream_should_peel(3, 4, 1, true));
        assert!(!prefix_stream_should_peel(1, 4, 2, true));
        assert!(!prefix_stream_should_peel(1, 4, 5, true));
        assert!(!prefix_stream_should_peel(0, 4, 0, true));
        assert!(!prefix_stream_should_peel(4, 4, 0, true));
        assert!(!prefix_stream_should_peel(1, 4, 0, false));
    }

    #[test]
    fn prefix_stream_peels_ready_prefix_preserving_fifo_and_marks() {
        use std::sync::atomic::AtomicBool;

        struct Part(&'static str, Arc<AtomicBool>);
        enum StreamJob {
            Folded(Arc<Vec<Part>>, usize, Log),
            Run(&'static str, Log),
            Wait(usize, u64),
        }
        impl Work for StreamJob {
            type Ask = (usize, u64);
            type StealTarget = ();
            type JoinScratch = ();
            fn ask(&self) -> Option<(usize, u64)> {
                match self {
                    &StreamJob::Wait(f, v) => Some((f, v)),
                    _ => None,
                }
            }
            fn met(ask: &(usize, u64)) -> bool {
                crate::fence::completed(ask.0 as This) >= ask.1
            }
            fn met_fast(&self) -> Option<bool> {
                match self {
                    &StreamJob::Wait(f, v) => Some(crate::fence::completed(f as This) >= v),
                    StreamJob::Folded(parts, off, _) => {
                        Some(parts[*off..].iter().all(|p| p.1.load(Relaxed)))
                    }
                    StreamJob::Run(..) => Some(true),
                }
            }
            fn shows(&self) -> bool { false }
            fn runs(&self) -> bool { matches!(self, StreamJob::Folded(..) | StreamJob::Run(..)) }
            fn folded(&self) -> bool { matches!(self, StreamJob::Folded(..)) }
            fn unfold(self) -> Vec<Self> {
                match self {
                    StreamJob::Folded(parts, off, log) => parts[off..]
                        .iter()
                        .map(|p| StreamJob::Run(p.0, log.clone()))
                        .collect(),
                    other => vec![other],
                }
            }
            fn ready_prefix_len(&self) -> usize {
                let StreamJob::Folded(parts, off, _) = self else {
                    return 0;
                };
                let rem = &parts[*off..];
                let n = rem.iter().take_while(|p| p.1.load(Relaxed)).count();
                if n > 0 && n < rem.len() { n } else { 0 }
            }
            fn peel_prefix(self, count: usize) -> Vec<Self> {
                let StreamJob::Folded(parts, off, log) = self else {
                    return vec![self];
                };
                let rem = &parts[off..];
                let n = count.min(rem.len());
                let mut out: Vec<Self> = rem[..n]
                    .iter()
                    .map(|p| StreamJob::Run(p.0, log.clone()))
                    .collect();
                if off + n < parts.len() {
                    out.push(StreamJob::Folded(parts, off + n, log));
                }
                out
            }
            fn go(self, _: bool) {
                if let StreamJob::Run(name, log) = self {
                    log.lock().unwrap().push(name.into());
                }
            }
            fn mark_now() -> u64 { NOW.get() }
            fn mark_later() -> u64 { LATER.get() }
            fn marked(&mut self, mark: u64) {
                if let StreamJob::Run(name, _) = self {
                    MARKS.with(|m| m.borrow_mut().push(((*name).into(), mark)));
                }
            }
        }

        let lane: Lane<StreamJob> = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        crate::fence::set(f as This, 1);

        let d0 = Arc::new(AtomicBool::new(true));
        let d1 = Arc::new(AtomicBool::new(true));
        let d2 = Arc::new(AtomicBool::new(false));
        let d3 = Arc::new(AtomicBool::new(true));
        let batch = Arc::new(vec![
            Part("L0", d0.clone()),
            Part("L1", d1.clone()),
            Part("L2", d2.clone()),
            Part("L3", d3.clone()),
        ]);

        LATER.set(55);
        NOW.set(10);
        MARKS.take();
        // Queue 1 has a met wait (raising floor to 55), a partially ready folded batch,
        // and a trailing run "tail" that must never jump ahead of L2/L3.
        lane.push(
            1,
            [
                StreamJob::Wait(f, 1),
                StreamJob::Folded(batch.clone(), 0, log.clone()),
                StreamJob::Run("tail", log.clone()),
            ],
        );

        let limit = lane.lock().next;
        // With prefix peel disabled: Wait goes, Folded stays blocked.
        lane.look_with_peel(limit, false, false);
        assert!(log.lock().unwrap().is_empty());

        // With prefix peel enabled: L0 and L1 peel and run immediately, L2..L3 and tail remain queued.
        lane.look_with_peel(limit, false, true);
        assert_eq!(*log.lock().unwrap(), ["L0", "L1"]);
        assert_eq!(MARKS.take(), [("L0".to_string(), 55), ("L1".to_string(), 55)]);
        {
            let st = lane.lock();
            // Remaining items: Folded(offset=2) + Run("tail") -> 2 runs.
            assert_eq!((st.runs, st.items.len()), (2, 2));
        }

        // Complete L2 -> now L2, L3, and tail run in exact FIFO order and accounting hits 0.
        d2.store(true, Relaxed);
        lane.look_with_peel(limit, false, true);
        assert_eq!(*log.lock().unwrap(), ["L0", "L1", "L2", "L3", "tail"]);
        assert_eq!(
            MARKS.take(),
            [
                ("L2".to_string(), 55),
                ("L3".to_string(), 55),
                ("tail".to_string(), 55),
            ]
        );
        let st = lane.lock();
        assert_eq!((st.runs, st.items.len()), (0, 0));
    }

    /// Verifies strict FIFO ordering between interleaved `thin` (`Folded`, delayed
    /// translation) and `Direct-to-COM` (`DirectRun`, already closed and ready
    /// immediately) submissions:
    /// 1. On the same queue, an already-ready `DirectRun` NEVER overtakes an
    ///    earlier incomplete `Folded` submission.
    /// 2. Across queues (HWRT scenario), a `DirectRun` (`Q2` RayQuery) behind a
    ///    fence `Wait` NEVER overtakes `Q0`'s incomplete `Folded` TLAS build +
    ///    `Signal`, and executes strictly after `Q0` completes and signals.
    /// 3. A `Present` behind a `DirectRun` never overtakes it, and a `Signal`
    ///    behind a `DirectRun` never fires ahead of it.
    #[test]
    fn interleaved_submit_and_submit_direct_preserve_strict_fifo_order() {
        use std::sync::atomic::AtomicBool;

        enum MixedJob {
            /// Simulates `Job::Lists` (thin list still translating on `victory-list-*`).
            ThinFolded(&'static str, Arc<AtomicBool>, Log),
            /// Simulates `Job::Run` pushed by `behind::submit_direct` (already closed,
            /// zero `Recording::wait()`, immediately ready).
            DirectRun(&'static str, Log),
            Wait(usize, u64),
            Signal(usize, u64, Log),
            Present(&'static str, Log),
        }

        impl Work for MixedJob {
            type Ask = (usize, u64);
            type StealTarget = ();
            type JoinScratch = ();

            fn ask(&self) -> Option<(usize, u64)> {
                match self {
                    &MixedJob::Wait(f, v) => Some((f, v)),
                    _ => None,
                }
            }
            fn met(ask: &(usize, u64)) -> bool {
                crate::fence::completed(ask.0 as This) >= ask.1
            }
            fn met_fast(&self) -> Option<bool> {
                match self {
                    MixedJob::ThinFolded(_, ready, _) => Some(ready.load(Relaxed)),
                    &MixedJob::Wait(f, v) => Some(crate::fence::completed(f as This) >= v),
                    _ => Some(true),
                }
            }
            fn shows(&self) -> bool {
                matches!(self, MixedJob::Present(..))
            }
            fn runs(&self) -> bool {
                matches!(self, MixedJob::ThinFolded(..) | MixedJob::DirectRun(..))
            }
            fn folded(&self) -> bool {
                matches!(self, MixedJob::ThinFolded(..))
            }
            fn unfold(self) -> Vec<Self> {
                match self {
                    MixedJob::ThinFolded(name, _, log) => vec![MixedJob::DirectRun(name, log)],
                    other => vec![other],
                }
            }
            fn go(self, _: bool) {
                match self {
                    MixedJob::DirectRun(name, log) | MixedJob::Present(name, log) => {
                        log.lock().unwrap().push(name.into());
                    }
                    MixedJob::Signal(f, v, log) => {
                        log.lock().unwrap().push(format!("signal {v}"));
                        crate::fence::set(f as This, v);
                    }
                    MixedJob::Wait(..) | MixedJob::ThinFolded(..) => {}
                }
            }
        }

        let lane: Lane<MixedJob> = Lane::new();
        let log: Log = Default::default();
        let f_tlas = fence();
        let f_ray = fence();

        // 1) Same-queue interleaving: Q0 gets thin0 (NOT ready) -> direct1 (READY) -> thin2 (READY).
        let thin0_ready = Arc::new(AtomicBool::new(false));
        let thin2_ready = Arc::new(AtomicBool::new(true));
        lane.push_one(1, MixedJob::ThinFolded("q0-thin-0", thin0_ready.clone(), log.clone()));
        lane.push_one(1, MixedJob::DirectRun("q0-direct-1", log.clone()));
        lane.push_one(1, MixedJob::ThinFolded("q0-thin-2", thin2_ready, log.clone()));
        lane.push_behind(1, false, MixedJob::Signal(f_tlas, 1, log.clone()), || {
            panic!("Q0 has pending work; Signal must enqueue behind it");
        });

        // 2) Cross-queue HWRT: Q2 (Compute Direct-to-COM) waits for f_tlas == 1, then runs
        //    RayQuery DirectRun and signals f_ray = 1; Q0 waits for f_ray == 1, then presents.
        lane.push_behind(2, true, MixedJob::Wait(f_tlas, 1), || {});
        lane.push_one(2, MixedJob::DirectRun("q2-direct-rayquery", log.clone()));
        lane.push_behind(2, false, MixedJob::Signal(f_ray, 1, log.clone()), || {
            panic!("Q2 has pending work; Signal must enqueue behind it");
        });
        lane.push_behind(1, true, MixedJob::Wait(f_ray, 1), || {});
        lane.push_one(1, MixedJob::DirectRun("q0-direct-post", log.clone()));
        lane.push_one(1, MixedJob::Present("present", log.clone()));

        // While q0-thin-0 is still translating, NOTHING may execute (neither q0-direct-1
        // nor q2-direct-rayquery may jump ahead of q0-thin-0!).
        let limit = lane.lock().next;
        lane.look(limit);
        assert!(
            log.lock().unwrap().is_empty(),
            "ready DirectRun must NEVER overtake an earlier incomplete thin submission: {:?}",
            *log.lock().unwrap()
        );
        assert_eq!(value(f_tlas), 0);
        assert_eq!(value(f_ray), 0);

        // Once q0-thin-0 finishes translating, EVERY item drains in exact FIFO order.
        thin0_ready.store(true, Relaxed);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            [
                "q0-thin-0",
                "q0-direct-1",
                "q0-thin-2",
                "signal 1",
                "q2-direct-rayquery",
                "signal 1",
                "q0-direct-post",
                "present",
            ]
        );
        assert_eq!(value(f_tlas), 1);
        assert_eq!(value(f_ray), 1);
        let st = lane.lock();
        assert_eq!((st.presents, st.runs, st.items.len()), (0, 0, 0));
    }
}
