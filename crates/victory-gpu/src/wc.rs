//! Diagnostics (`VICTORY_WC_STATS=1`): how much of what is copied up to the
//! card and back into title memory lies in memory the title asked for as
//! write-combined or uncached, which the console's CPU writes but does not
//! read back (as PC titles keep their per-frame rings in memory they only
//! write). XMem reports every protection the title asks for
//! ([`title_memory_protection`]); copies are counted by the title address
//! they start at, against the newest protection asked for there.
//!
//! Off, every call returns at once. On, a copy costs a read lock and a
//! map lookup.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// Kinds of title memory, by what the title asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Kind {
    /// No protection was ever noted there (host memory, or memory the
    /// runtime gave the title another way).
    Unknown = 0,
    /// Cached for the CPU (no write-combining or uncached bit).
    Cached = 1,
    /// The console's write-combined bit (0x400).
    WriteCombined = 2,
    /// The console's uncached bit (0x200).
    Uncached = 3,
}

const KINDS: usize = 4;
const NAMES: [&str; KINDS] = ["unknown", "cached", "write-combined", "uncached"];

/// The console's protection bits for how the CPU reaches memory.
const UNCACHED: u32 = 0x200;
const WRITE_COMBINED: u32 = 0x400;

/// Whether title memory is sorted by kind: for the stats, or for
/// [`no_back`], which needs to know it.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_STATS").is_some_and(|v| v == "1") || no_back())
}

/// `VICTORY_WC_NO_BACK=1` (off by default): what shaders write into title
/// memory the title asked for as write-combined is not copied back into it.
/// The card's side keeps it, as a PC title keeps what its GPU writes: the
/// console's CPU does not read such memory back (belorx_8: all 46 MB a frame
/// of the copy-back went there). Such a range is not declared as written at
/// all (no snapshot, no compare, no copy back); it is noted as the card's
/// ([`crate::shadow::Shadow::card_owns`]) so that a refresh of a copy whose
/// writes are not watched does not put the title's old bytes over it.
/// Where the copy is watched, pages the CPU writes are still sent up: its
/// newer bytes win, as they do today.
///
/// Ranges under `VICTORY_WC_NO_BACK_MIN_KB` (64 by default) are copied back
/// as before: the few results the title's CPU does read (the walls'
/// culling, small read-outs) are small.
pub(crate) fn no_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

fn no_back_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64) << 10
    })
}

/// Whether write-combined sub-ranges inside mixed copies (such as the 47 MiB
/// `0x2404` part of the 32-bit graphics heap inside a 147 MiB GPU read-write
/// copy) are left on the card when [`no_back`] is on
/// (`VICTORY_WC_SUBRANGE_NO_BACK`, on unless `0`).
pub(crate) fn subrange_no_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_SUBRANGE_NO_BACK").is_none_or(|v| v != "0"))
}

/// Declared writes left to the card ([`skip_back`]) and small ones kept,
/// in declared bytes (not bytes shaders changed); then refreshes that left
/// such ranges out because the memory is not watched (what the CPU wrote
/// there does not go up: [`unwatched`]), and their bytes; and bytes left to
/// a copy that is not in the card's memory ([`uncarded`]). Taken by
/// [`take`].
/// Then bytes kept as before because the copy is not known to be
/// write-watched, or is not in the card's memory ([`skip_back`]).
static SKIPPED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Whether copies the card keeps ranges of send up only the dwords the
/// title changed (`VICTORY_WC_KEEP_STORES=1`; off: the parts written
/// since, whole, as for any copy). Whole, a part the CPU wrote in part goes
/// up with title memory's older bytes beside the CPU's, over what shaders
/// wrote there; dword by dword, a value the title writes over the same
/// value is not seen (a counter the CPU sets back to what title memory
/// still holds stays as the shaders left it).
pub(crate) fn keep_stores() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_KEEP_STORES").is_some_and(|v| v == "1"))
}

/// A refresh left out `bytes` the card keeps, the memory not being watched.
pub(crate) fn unwatched(bytes: u64) {
    SKIPPED[4].fetch_add(1, Ordering::Relaxed);
    SKIPPED[5].fetch_add(bytes, Ordering::Relaxed);
}

/// `bytes` were left to a copy in host memory, where a refresh of a part
/// the CPU wrote goes over what shaders wrote beside it.
pub(crate) fn uncarded(bytes: u64) {
    SKIPPED[6].fetch_add(bytes, Ordering::Relaxed);
}

/// Splits a shader-write declaration `[address, address + len)` into
/// write-combined parts that stay on the card (`on_wc`) and the remaining
/// parts that still need copy-back (`on_back`).
///
/// Whole-range write-combined declarations leave the whole range on the card;
/// when [`subrange_no_back`] is on, mixed copies (e.g. a 147 MiB copy spanning
/// a 47 MiB `0x2404` WC region and a 100 MiB `0x2004` cached region) leave the
/// qualifying WC sub-ranges (`>= no_back_min()`) on the card and emit only the
/// non-WC gaps to `on_back`, without hot-path heap allocations.
pub(crate) fn split_for_back(
    address: usize,
    len: usize,
    carded: bool,
    watched: bool,
    on_wc: impl FnMut(usize, usize),
    on_back: impl FnMut(usize, usize),
) {
    split_for_back_inner(
        address,
        len,
        carded,
        watched,
        no_back(),
        subrange_no_back(),
        no_back_min(),
        on_wc,
        on_back,
    );
}

#[allow(clippy::too_many_arguments)]
fn split_for_back_inner(
    address: usize,
    len: usize,
    carded: bool,
    watched: bool,
    enabled: bool,
    subrange: bool,
    min_bytes: usize,
    mut on_wc: impl FnMut(usize, usize),
    mut on_back: impl FnMut(usize, usize),
) {
    if !enabled || len == 0 || !ANY_WC.load(Ordering::Relaxed) {
        if len != 0 {
            on_back(address, len);
        }
        return;
    }
    let end = address.saturating_add(len);
    if address >= end {
        return;
    }
    // Collect qualifying WC intervals clipped to `[address, end)` in one read
    // lock, merging adjacent WC intervals so split placeholders join cleanly.
    let mut inline = [(0usize, 0usize); 8];
    let mut inline_len = 0usize;
    let mut overflow: Vec<(usize, usize)> = Vec::new();
    let whole_wc_any_size = {
        let map = ranges().read().unwrap_or_else(|e| e.into_inner());
        let first = map
            .range(..address)
            .next_back()
            .filter(|(_, (e, _))| *e > address);
        let mut covered_to = address;
        for (&s, &(e, k)) in first.into_iter().chain(map.range(address..end)) {
            if k != Kind::WriteCombined {
                continue;
            }
            let cs = s.max(address);
            let ce = e.min(end);
            if cs >= ce {
                continue;
            }
            if cs <= covered_to {
                covered_to = covered_to.max(ce);
            }
            // In sub-range mode require the registered WC region to be at least
            // `min_bytes` so tiny WC allocations are never skipped.
            if e - s < min_bytes && (cs > address || ce < end) {
                continue;
            }
            let last_mut = if !overflow.is_empty() {
                overflow.last_mut()
            } else if inline_len > 0 {
                Some(&mut inline[inline_len - 1])
            } else {
                None
            };
            if let Some(prev) = last_mut
                && cs <= prev.1
            {
                prev.1 = prev.1.max(ce);
            } else if overflow.is_empty() && inline_len < inline.len() {
                inline[inline_len] = (cs, ce);
                inline_len += 1;
            } else {
                if overflow.is_empty() {
                    overflow.extend_from_slice(&inline[..inline_len]);
                }
                overflow.push((cs, ce));
            }
        }
        covered_to >= end
    };

    if len < min_bytes {
        if whole_wc_any_size {
            SKIPPED[2].fetch_add(1, Ordering::Relaxed);
            SKIPPED[3].fetch_add(len as u64, Ordering::Relaxed);
        }
        on_back(address, len);
        return;
    }

    let wc_slice: &[(usize, usize)] = if !overflow.is_empty() {
        &overflow
    } else {
        &inline[..inline_len]
    };

    if !carded || !watched {
        if whole_wc_any_size {
            SKIPPED[if carded { 7 } else { 8 }].fetch_add(len as u64, Ordering::Relaxed);
        }
        on_back(address, len);
        return;
    }

    if wc_slice.is_empty() {
        on_back(address, len);
        return;
    }

    if !subrange {
        if whole_wc_any_size {
            SKIPPED[0].fetch_add(1, Ordering::Relaxed);
            SKIPPED[1].fetch_add(len as u64, Ordering::Relaxed);
            on_wc(address, len);
        } else {
            on_back(address, len);
        }
        return;
    }

    let mut cursor = address;
    for &(wf, wt) in wc_slice {
        // Keep sub-range clips below `min_bytes` unless the whole declaration is WC.
        if !whole_wc_any_size && wt - wf < min_bytes {
            continue;
        }
        if wf > cursor {
            on_back(cursor, wf - cursor);
        }
        SKIPPED[0].fetch_add(1, Ordering::Relaxed);
        SKIPPED[1].fetch_add((wt - wf) as u64, Ordering::Relaxed);
        on_wc(wf, wt - wf);
        cursor = cursor.max(wt);
    }
    if cursor < end {
        on_back(cursor, end - cursor);
    }
}

/// A set of disjoint `[start, end)` ranges, joined where they touch.
#[derive(Default)]
pub(crate) struct Ranges(BTreeMap<usize, usize>);

impl Ranges {
    pub(crate) fn add(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let (mut from, mut to) = (from, to);
        // One that starts before and reaches `from` is joined.
        if let Some((&s, &e)) = self.0.range(..=from).next_back()
            && e >= from
        {
            if e >= to {
                return;
            }
            from = s;
        }
        let inside: Vec<usize> = self.0.range(from..=to).map(|(&s, _)| s).collect();
        for s in inside {
            if let Some(e) = self.0.remove(&s) {
                to = to.max(e);
            }
        }
        self.0.insert(from, to);
    }

    /// The ranges that overlap `[from, to)`.
    pub(crate) fn overlapping(&self, from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let first = self.0.range(..from).next_back().filter(|(_, e)| **e > from).map(|(&s, &e)| (s, e));
        first.into_iter().chain(self.0.range(from..to).map(|(&s, &e)| (s, e)))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Takes `[from, to)` out, cutting the ranges it overlaps.
    pub(crate) fn remove(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let cut: Vec<(usize, usize)> = self.overlapping(from, to).collect();
        for (s, e) in cut {
            self.0.remove(&s);
            if s < from {
                self.0.insert(s, from);
            }
            if e > to {
                self.0.insert(to, e);
            }
        }
    }

    /// Whether all of `[from, to)` is in the set.
    pub(crate) fn covers(&self, from: usize, to: usize) -> bool {
        from >= to || self.0.range(..=from).next_back().is_some_and(|(_, &e)| e >= to)
    }

    pub(crate) fn contains(&self, at: usize) -> bool {
        self.0.range(..=at).next_back().is_some_and(|(_, &e)| e > at)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.0.iter().map(|(&s, &e)| (s, e))
    }
}

/// Start of a range -> (end, kind); ranges never overlap.
fn ranges() -> &'static RwLock<BTreeMap<usize, (usize, Kind)>> {
    static RANGES: OnceLock<RwLock<BTreeMap<usize, (usize, Kind)>>> = OnceLock::new();
    RANGES.get_or_init(|| RwLock::new(BTreeMap::new()))
}

fn kind_of_protection(protect: u32) -> Kind {
    if protect & WRITE_COMBINED != 0 {
        Kind::WriteCombined
    } else if protect & UNCACHED != 0 {
        Kind::Uncached
    } else {
        Kind::Cached
    }
}

/// Whether any `Kind::WriteCombined` entry has been recorded in [`ranges`].
static ANY_WC: AtomicBool = AtomicBool::new(false);

/// The title asked for `[at, at + len)` with the console's `protect`
/// (reserved, committed or allocated): the newest word on that range.
pub fn title_memory_protection(at: usize, len: usize, protect: u32) {
    if !on() || at == 0 || len == 0 {
        return;
    }
    let kind = kind_of_protection(protect);
    insert(&mut ranges().write().unwrap_or_else(|e| e.into_inner()), at, at.saturating_add(len), kind);
    if kind == Kind::WriteCombined {
        ANY_WC.store(true, Ordering::Relaxed);
    }
}

/// Forgets any recorded memory protection overlapping `[at, at + len)` when
/// title virtual memory is freed or decommitted so stale write-combined marks
/// never outlive their allocation.
pub(crate) fn forget(at: usize, len: usize) {
    if !on() || at == 0 || len == 0 {
        return;
    }
    remove(&mut ranges().write().unwrap_or_else(|e| e.into_inner()), at, at.saturating_add(len));
}

/// Removes `[from, to)` from `map`, trimming overlapping ranges.
fn remove(map: &mut BTreeMap<usize, (usize, Kind)>, from: usize, to: usize) {
    if from >= to {
        return;
    }
    if let Some((&start, &(end, k))) = map.range(..from).next_back()
        && end > from
    {
        map.insert(start, (from, k));
        if end > to {
            map.insert(to, (end, k));
        }
    }
    let inside: Vec<usize> = map.range(from..to).map(|(&s, _)| s).collect();
    for start in inside {
        if let Some((end, k)) = map.remove(&start)
            && end > to
        {
            map.insert(to, (end, k));
        }
    }
}

/// Puts `[from, to)` as `kind`, cutting what it overlaps.
fn insert(map: &mut BTreeMap<usize, (usize, Kind)>, from: usize, to: usize, kind: Kind) {
    remove(map, from, to);
    map.insert(from, (to, kind));
}

pub(crate) fn kind(address: usize) -> Kind {
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    match map.range(..=address).next_back() {
        Some((_, &(end, k))) if address < end => k,
        _ => Kind::Unknown,
    }
}

/// Bytes copied up to the card (refreshes, copies, fills), by kind, and
/// what of them were counted.
static UP: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Bytes put back into title memory from what shaders wrote, by kind.
static BACK: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// `bytes` of title memory at `address` were copied up.
pub(crate) fn up(address: usize, bytes: u64) {
    if on() && bytes != 0 {
        UP[kind(address) as usize].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// `bytes` were put back into title memory at `address`.
pub(crate) fn back(address: usize, bytes: u64) {
    if on() && bytes != 0 {
        BACK[kind(address) as usize].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// MB per frame, by kind, copied up and copied back.
pub(crate) type Sample = Option<([f64; KINDS], [f64; KINDS], [f64; 9])>;

/// Takes the counters as the frame-rate line takes its own (every second,
/// over the same frames), so that the line printed beside it matches it.
pub(crate) fn take(frames: f64) -> Sample {
    if !on() {
        return None;
    }
    let take = |a: &[AtomicU64; KINDS]| -> [f64; KINDS] {
        std::array::from_fn(|i| a[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames.max(1.0))
    };
    let per_frame = |v: u64| v as f64 / frames.max(1.0);
    let skipped = std::array::from_fn(|i| per_frame(SKIPPED[i].swap(0, Ordering::Relaxed)));
    Some((take(&UP), take(&BACK), skipped))
}

/// With the frame-rate line: what [`take`] took, and the title memory
/// noted of each kind.
pub(crate) fn log(sample: Sample) {
    let Some((up, back, skipped)) = sample else {
        return;
    };
    let mut noted = [0u64; KINDS];
    for (start, (end, k)) in ranges().read().unwrap_or_else(|e| e.into_inner()).iter() {
        noted[*k as usize] += (end - start) as u64;
    }
    let part = |v: &[f64; KINDS]| {
        (0..KINDS).map(|i| format!("{} {:.1}", NAMES[i], v[i])).collect::<Vec<_>>().join(", ")
    };
    tracing::info!(
        "title memory by what the title asked for (VICTORY_WC_STATS), MB per frame: copied up {}; copied back {}; \
         noted so far: {}",
        part(&up),
        part(&back),
        (0..KINDS).skip(1).map(|i| format!("{} {} MB", NAMES[i], noted[i] >> 20)).collect::<Vec<_>>().join(", ")
    );
    if no_back() {
        let [n, bytes, small, small_bytes, unwatched, unwatched_bytes, uncarded, kept_unwatched, kept_uncarded] = skipped;
        tracing::info!(
            "shaders' writes into write-combined title memory left on the card (VICTORY_WC_NO_BACK, under {} KiB kept), \
             per frame: {n:.0} declarations, {:.0} MB declared (a range counted each time it is declared); \
             small ones kept and copied back as before: {small:.0}, {:.1} MB declared; \
             refreshes that left them out, the memory not watched: {unwatched:.1}, {:.2} MB; \
             left to copies not in the card's memory: {:.2} MB; \
             kept as before, the copy not known to be watched: {:.1} MB, not in the card's memory: {:.1} MB declared",
            no_back_min() >> 10,
            bytes / 1e6,
            small_bytes / 1e6,
            unwatched_bytes / 1e6,
            uncarded / 1e6,
            kept_unwatched / 1e6,
            kept_uncarded / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newest_protection_wins_and_cuts_older_ranges() {
        let mut map = BTreeMap::new();
        insert(&mut map, 0x1000, 0x9000, Kind::Cached);
        insert(&mut map, 0x3000, 0x5000, Kind::WriteCombined);
        let got: Vec<_> = map.iter().map(|(&s, &(e, k))| (s, e, k)).collect();
        assert_eq!(
            got,
            [(0x1000, 0x3000, Kind::Cached), (0x3000, 0x5000, Kind::WriteCombined), (0x5000, 0x9000, Kind::Cached)]
        );
        insert(&mut map, 0x2000, 0x6000, Kind::Uncached);
        let got: Vec<_> = map.iter().map(|(&s, &(e, k))| (s, e, k)).collect();
        assert_eq!(got, [(0x1000, 0x2000, Kind::Cached), (0x2000, 0x6000, Kind::Uncached), (0x6000, 0x9000, Kind::Cached)]);
    }

    #[test]
    fn ranges_remove_cuts_and_cover() {
        let mut r = Ranges::default();
        r.add(0, 100);
        r.add(200, 300);
        r.remove(50, 250);
        assert_eq!(r.iter().collect::<Vec<_>>(), vec![(0, 50), (250, 300)]);
        assert!(r.covers(10, 50) && !r.covers(10, 51) && r.covers(260, 300));
        assert!(r.contains(0) && !r.contains(50) && r.contains(299) && !r.contains(300));
        r.remove(0, 1000);
        assert!(r.is_empty());
    }

    #[test]
    fn ranges_join_and_answer_overlaps() {
        let mut r = Ranges::default();
        r.add(10, 20);
        r.add(30, 40);
        r.add(20, 25);
        r.add(12, 15);
        assert_eq!(r.0.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), [(10, 25), (30, 40)]);
        assert_eq!(r.overlapping(0, 11).collect::<Vec<_>>(), [(10, 25)]);
        assert_eq!(r.overlapping(25, 30).collect::<Vec<_>>(), Vec::<(usize, usize)>::new());
        assert_eq!(r.overlapping(24, 31).collect::<Vec<_>>(), [(10, 25), (30, 40)]);
        r.add(5, 50);
        assert_eq!(r.0.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), [(5, 50)]);
    }

    #[test]
    fn protection_bits_pick_the_kind() {
        assert_eq!(kind_of_protection(0x2404), Kind::WriteCombined);
        assert_eq!(kind_of_protection(0x2204), Kind::Uncached);
        assert_eq!(kind_of_protection(0x22004), Kind::Cached);
    }

    #[test]
    fn split_for_back_excludes_wc_subranges_inside_mixed_copy_and_forgets_on_free() {
        let base = 0x7c00_0000_0000usize;
        let mib = 1024 * 1024;
        // Model the 5-part 185 MiB 32-bit graphics heap:
        // [0..10M)   0x1004 Cached
        // [10..11M)  0x1404 WC
        // [11..38M)  0x8404 WC
        // [38..85M)  0x2404 WC
        // [85..185M) 0x2004 Cached
        {
            let mut map = ranges().write().unwrap_or_else(|e| e.into_inner());
            insert(&mut map, base, base + 10 * mib, Kind::Cached);
            insert(&mut map, base + 10 * mib, base + 11 * mib, Kind::WriteCombined);
            insert(&mut map, base + 11 * mib, base + 38 * mib, Kind::WriteCombined);
            insert(&mut map, base + 38 * mib, base + 85 * mib, Kind::WriteCombined);
            insert(&mut map, base + 85 * mib, base + 185 * mib, Kind::Cached);
        }
        ANY_WC.store(true, Ordering::Relaxed);

        let mut wc_parts = Vec::new();
        let mut back_parts = Vec::new();
        // 147 MiB mixed GPU-RW copy spanning 47 MiB 0x2404 WC + 100 MiB 0x2004 Cached.
        split_for_back_inner(
            base + 38 * mib,
            147 * mib,
            true,
            true,
            true,
            true,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert_eq!(wc_parts, vec![(base + 38 * mib, 47 * mib)]);
        assert_eq!(back_parts, vec![(base + 85 * mib, 100 * mib)]);

        // With sub-range mode disabled, the mixed copy falls back whole.
        wc_parts.clear();
        back_parts.clear();
        split_for_back_inner(
            base + 38 * mib,
            147 * mib,
            true,
            true,
            true,
            false,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert!(wc_parts.is_empty());
        assert_eq!(back_parts, vec![(base + 38 * mib, 147 * mib)]);

        // Small (< 64 KiB) targeted write inside the 47 MiB WC part is still copied back.
        wc_parts.clear();
        back_parts.clear();
        split_for_back_inner(
            base + 40 * mib,
            4096,
            true,
            true,
            true,
            true,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert!(wc_parts.is_empty());
        assert_eq!(back_parts, vec![(base + 40 * mib, 4096)]);

        // Forgetting the allocation clears the stale WC entries.
        remove(&mut ranges().write().unwrap_or_else(|e| e.into_inner()), base, base + 185 * mib);
        wc_parts.clear();
        back_parts.clear();
        split_for_back_inner(
            base + 38 * mib,
            147 * mib,
            true,
            true,
            true,
            true,
            64 << 10,
            |a, l| wc_parts.push((a, l)),
            |a, l| back_parts.push((a, l)),
        );
        assert!(wc_parts.is_empty());
        assert_eq!(back_parts, vec![(base + 38 * mib, 147 * mib)]);
    }
}
