//! Steps of a submission that read title memory flights in the air may
//! still write, done on the card in the flights' order instead of on the
//! CPU after a wait for them (`VICTORY_CARD_STEPS`, see [`stage`]).

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use super::*;
use crate::shadow::Shadow;

/// The stage (`VICTORY_CARD_STEPS`; off by default): `1` constant buffers
/// of descriptor tables (`Step::Fill` with a slot of its own), `2` the
/// title's buffer copies (`Step::Copy`) too, with the steps of the same
/// submission that depend on them. Only with the relay's second stage
/// (`relay_exact`).
///
/// Why: eleven dispatches a frame (the skinning passes, in two early
/// submissions) write through a view of the title's whole 174 MB heap, at
/// places they read out of job records in buffers: no bound of what they
/// write is known before they ran (frame capture replay2: 17af15c4015cb4b6,
/// 55679a0547649d0b, 89d08e561897d4e5, fdd56d97a806bcca and three more,
/// all through one view at offset 5920 of the title's bindless table). The
/// title's ring of constants lies in the same heap. One constant buffer of
/// 480 bytes and one copy of 20 KiB a frame, at a new place of the ring
/// each time, waited for these passes to land: 25-30 ms of a 105 ms frame,
/// the submitting thread standing (run record-1; with `VICTORY_FILL_TITLE=1`
/// in run relaycopy-1 the copy alone took over the wait).
///
/// What is done: a list of ours goes to the card in front of the
/// submission's lists, in the same call. It copies the bytes read from the
/// host copy that the flights write into a buffer of ours, and from there
/// to the destination's host copy (a copy), or the fill's descriptor slot
/// is pointed at that buffer (a fill; the slot is the fill's alone, the
/// root signatures say such descriptors are volatile, and the list that
/// names it has not gone to the card).
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait title memory holds, for every byte read, what the title wrote, or
/// what the last of the flights that wrote it wrote (the landings put it
/// there, in order). The host copy on the card holds the same when our list
/// runs: every flight that may write one of these bytes writes this same
/// host copy ([`holder`]: a write through another host copy, a read-back
/// or a value written behind a flight there, and the old wait is taken),
/// they are all ahead of our list on the queue, and the title's own bytes
/// are brought up to date by a refresh step of our list, which is prepared
/// like any other list's (also under flights' declared writes:
/// `stale_under_flights`, which settles if it cannot). Nothing of this
/// submission writes these bytes earlier than our list: the steps are done
/// in front of all its lists in either case, and among themselves in the
/// order they stand in wherever one depends on another: [`plan`] takes
/// every copy and fill of the submission that writes what a taken one
/// reads or writes, or reads what a taken one writes. Every draw that
/// reads a buffer view of the heap relies on the same refresh and the same
/// order; what is new is only that a constant buffer and a copy do too.
/// Where a page is not mapped the host copy may hold other bytes than the
/// CPU's copy would have left: refused.
///
/// For a copy's destination our list declares a shader write, exactly the
/// bytes copied, after a refresh of them: from there on it is what any
/// shader's write is. The relay compares, and puts what changed into title
/// memory before the title is told anything of this flight (its
/// bottom-of-pipe writes and fences come after, in order); CPU steps of
/// later submissions that read it find it declared and wait, or are done
/// here. Refused: a step of the submission that cannot be taken (a texture,
/// vertices expanded, a fill of memory of another kind) reads the
/// destination behind the copy, or a refresh brings another host copy of it
/// up to date ([`plan`], [`elsewhere`]). While such a copy is in the air a
/// submission that refreshes another host copy of its destination, or
/// reads it in a step that is not checked otherwise, waits for it
/// ([`copied_read`]); with the copy done on the CPU it was there at once.
///
/// What stage 2 does not see: code of ours that reads title memory away
/// from a submission's steps (the pass over textures picked by index, while
/// a list is recorded). With the CPU's copy such a read of the destination
/// found the bytes at once; now it finds them when the flight has landed.
/// The landing tells the guards (`crate::watch::landing`), so a texture
/// made from older bytes is made again. This is why stage 2 is its own.
pub(super) fn stage() -> u32 {
    static STAGE: OnceLock<u32> = OnceLock::new();
    *STAGE.get_or_init(|| match std::env::var("VICTORY_CARD_STEPS").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Whether a copy at its place in a list ([`place`]) is only in the way of
/// what is done on the card in front of the lists if that stands behind it in
/// them (`VICTORY_PLACED_ORDER=1`; off: wherever it stands), and a
/// submission where it does is cut behind the copy's list ([`cut_for`]). Off:
/// the case did not come up once in runs submit-1 to submit-3, so it has only
/// its tests behind it.
///
/// The fills of constant buffers read the title's ring (7,500 a frame in the
/// opening), and one copy of a few hundred bytes a frame writes into it at its
/// place in a list. The whole submission was refused for it, and stood 40 to
/// 60 ms until the flights had landed (run n19).
fn placed_order() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PLACED_ORDER") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLACED_ORDER"))
}

/// Why [`plan`] refuses for [`place`].
const BEHIND_PLACED: &str = "a copy at its place in a list writes what it reads, or reads or writes what it writes";

/// The bytes of our buffer between reading and writing: what one submission
/// may do this way (each place read once, however many fills take it).
const BETWEEN: u64 = 4 << 20;

/// The most steps of a submission done this way.
const MOST: usize = 12288;

/// How a fill's bytes get where its list reads them, if the card brings
/// them.
#[derive(Clone)]
pub(super) enum FillTo {
    /// A descriptor slot that shows the fill's memory, and nothing else does
    /// (title heap, slot): it is made to show our buffer instead.
    Slot(usize, u32),
    /// A buffer the card can write, filled at the given byte offset.
    Buffer(ID3D12Resource, u64),
}

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, and whether it is the destination of a copy done here.
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

/// What `items` of the line write.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                    }));
                }
                for &i in &flight.order {
                    for &(_, at, [row, rows, pitch]) in &flight.lists[i].host().deferred().backs {
                        out.push(Writer {
                            shadow: None,
                            from: at,
                            to: at + rows.saturating_sub(1) * pitch + row,
                            copy: false,
                        });
                    }
                }
                out.extend(flight.own.iter().flat_map(Taken::copied));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
            }),
            Late::Signal(..) => {}
        }
    }
    out
}

/// The destinations of copies done here that have not landed.
pub(super) fn copies(line: &Line) -> Vec<Writer> {
    if stage() < 2 {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref(),
        _ => None,
    });
    let landing = line.landing.iter().filter(|w| w.copy).map(|w| Writer {
        shadow: w.shadow.clone(),
        ..*w
    });
    flying.flat_map(Taken::copied).chain(landing).collect()
}

/// Whether `runs` refresh another host copy of a destination in `copies`,
/// or read it in a step that flights are not waited for otherwise
/// (`Step::Host`): that reads title memory, where the copy is not yet.
pub(super) fn copied_read(copies: &[Writer], runs: &[&HostList]) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => copies
                .iter()
                .any(|w| w.from < *at + *len && *at < w.to && w.shadow.as_ref().is_none_or(|s| !Arc::ptr_eq(s, shadow))),
            Step::Host(_, (from, to)) => copies.iter().any(|w| w.from < *to && *from < w.to),
            _ => false,
        })
    })
}

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    Copy { dst: usize, src: usize, len: usize, asked: bool },
    /// `to`: its memory can be given the bytes on the card.
    Fill { src: usize, len: usize, asked: bool, to: bool },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    Refresh { shadow: usize, from: usize, to: usize },
    /// A copy that its list does on the card ([`place`]).
    Placed { dst: usize, src: usize, len: usize },
    /// Anything, anywhere.
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The bytes `d` reads and writes as a copy or a fill (empty ranges for
/// what it does not).
fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        Does::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    touches(ranges, r.0, r.1)
}

/// The steps of `does` (by place) to be done on the card, in order, each
/// with its level; or why not. All that are asked for, and every copy and
/// fill that is in the way of one that is done there: it writes what that
/// one reads or writes, or reads what it writes, whichever comes first. So
/// what is left on the CPU writes none of their bytes, and reads of them
/// only what a taken copy has not been told to write yet: bytes a step
/// ahead of it reads, in title memory as it is.
///
/// `behind`: for [`BEHIND_PLACED`], the copy at its place and the first step
/// behind it that is in its way.
///
/// Steps of a level are done together, every read before every write; a
/// step that writes what an earlier one reads or writes, or reads what it
/// writes, is of a higher level. Our list does them level by level.
fn plan(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
        Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
        _ => Ok(()),
    };
    let mut taken = vec![false; does.len()];
    let (mut read, mut written) = (Vec::new(), Vec::new());
    let mut more = Vec::new();
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads it"),
            Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
    }
    while !more.is_empty() {
        // (Joined once for the round: one by one the 2,800 fills of a frame
        // sorted the ranges each time, 16 ms of the submitting thread.)
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for i in std::mem::take(&mut more) {
            takes(&does[i])?;
            taken[i] = true;
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a copy onto itself");
                }
                reads.push(r);
                writes.push(w);
            }
        }
        join_ranges(&mut read, reads);
        if writes.iter().any(|w| w.0 < w.1) {
            join_ranges(&mut written, writes);
        }
        if taken.iter().filter(|t| **t).count() > MOST {
            return Err("too many steps depend on it");
        }
        for (i, d) in does.iter().enumerate() {
            // A fill that cannot be taken is looked at below.
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    // A copy at its place in a list comes after what is done in front of all
    // of them: as it should after the steps ahead of it, but not after those
    // behind it that read or write its bytes.
    for (p, d) in does.iter().enumerate() {
        if let Does::Placed { dst, src, len } = *d
            && (touched(&read, (dst, dst + len)) || touched(&written, (dst, dst + len)) || touched(&written, (src, src + len)))
        {
            let (to, from) = ((dst, dst + len), (src, src + len));
            let in_the_way = |i: usize| {
                reads_writes(&does[i]).is_some_and(|(r, w)| meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from)))
            };
            let found = (p + 1..does.len()).find(|&i| taken[i] && in_the_way(i));
            *behind = found.map(|i| (p, i));
            if !by_order || found.is_some() {
                return Err(BEHIND_PLACED);
            }
        }
    }
    let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
    // What stays on the CPU and reads what an earlier taken copy writes
    // would read it too early.
    let mut behind: Vec<(usize, usize)> = Vec::new();
    for (i, d) in does.iter().enumerate() {
        if taken[i] {
            if let Some((_, w)) = reads_writes(d)
                && w.0 < w.1
            {
                join_ranges(&mut behind, [w]);
            }
            continue;
        }
        match *d {
            Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                return Err("a texture or expanded vertices read what it writes");
            }
            Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
            }
            _ => {}
        }
    }
    Ok(dependency_levels(does, &order))
}

/// The original pairwise planner, also used for small or degenerate inputs.
fn pairwise_levels(does: &[Does], order: &[usize]) -> Vec<(usize, u32)> {
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
    // The copies among them, which alone put others behind them or have to
    // stand behind others.
    let mut copies: Vec<usize> = Vec::new();
    for &i in order {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        // Behind what writes what this reads or writes, and, if this
        // writes, behind what reads it.
        if writes {
            for &(j, at) in &out {
                if at >= level
                    && let Some((jr, jw)) = reads_writes(&does[j])
                    && (meet(jw, r) || meet(jw, w) || meet(jr, w))
                {
                    level = at + 1;
                }
            }
            copies.push(out.len());
        } else if !copies.is_empty() {
            for &k in &copies {
                let (j, at) = out[k];
                if at >= level
                    && let Some((_, jw)) = reads_writes(&does[j])
                    && meet(jw, r)
                {
                    level = at + 1;
                }
            }
        }
        out.push((i, level));
    }
    out
}

/// A range maximum index. Each cell represents a nonempty elementary
/// address interval. A prior step records its level plus one, so zero
/// means no dependency. Lazy tags retain updates covering whole nodes.
struct LevelIndex {
    size: usize,
    max: Vec<u32>,
    tag: Vec<u32>,
}

impl LevelIndex {
    fn new(cells: usize) -> Self {
        let size = cells.max(1).next_power_of_two();
        Self { size, max: vec![0; 2 * size], tag: vec![0; 2 * size] }
    }

    fn raise(&mut self, from: usize, to: usize, value: u32) {
        self.raise_at(1, 0, self.size, from, to, value);
    }

    fn raise_at(&mut self, node: usize, lo: usize, hi: usize, from: usize, to: usize, value: u32) {
        if to <= lo || hi <= from {
            return;
        }
        self.max[node] = self.max[node].max(value);
        if from <= lo && hi <= to {
            self.tag[node] = self.tag[node].max(value);
            return;
        }
        let mid = (lo + hi) / 2;
        self.raise_at(node * 2, lo, mid, from, to, value);
        self.raise_at(node * 2 + 1, mid, hi, from, to, value);
    }

    fn query(&self, from: usize, to: usize) -> u32 {
        self.query_at(1, 0, self.size, from, to)
    }

    fn query_at(&self, node: usize, lo: usize, hi: usize, from: usize, to: usize) -> u32 {
        if to <= lo || hi <= from {
            return 0;
        }
        if from <= lo && hi <= to {
            return self.max[node];
        }
        let mid = (lo + hi) / 2;
        self.tag[node].max(self.query_at(node * 2, lo, mid, from, to))
            .max(self.query_at(node * 2 + 1, mid, hi, from, to))
    }
}

/// Index earlier reads and writes separately. A fill waits for overlapping
/// writes; a copy also waits for earlier reads of its destination. Query
/// before inserting the current step, exactly as in the pairwise planner.
fn indexed_levels(does: &[Does], order: &[usize]) -> Option<Vec<(usize, u32)>> {
    let mut ends = Vec::with_capacity(order.len() * 4);
    for &i in order {
        let (r, w) = reads_writes(&does[i])?;
        // The old overlap predicate has special behavior for empty ranges.
        // Keep it unchanged rather than treating a point as an interval.
        if r.0 >= r.1 || (w != (0, 0) && w.0 >= w.1) {
            return None;
        }
        ends.extend([r.0, r.1]);
        if w.0 < w.1 {
            ends.extend([w.0, w.1]);
        }
    }
    ends.sort_unstable();
    ends.dedup();
    let index = |a: usize| ends.binary_search(&a).expect("collected endpoint");
    let mut reads = LevelIndex::new(ends.len().saturating_sub(1));
    let mut writes = LevelIndex::new(ends.len().saturating_sub(1));
    let mut out = Vec::with_capacity(order.len());
    for &i in order {
        let (r, w) = reads_writes(&does[i])?;
        let (a, b) = (index(r.0), index(r.1));
        let mut level = writes.query(a, b);
        if w.0 < w.1 {
            let (c, d) = (index(w.0), index(w.1));
            level = level.max(writes.query(c, d)).max(reads.query(c, d));
            writes.raise(c, d, level + 1);
        }
        reads.raise(a, b, level + 1);
        out.push((i, level));
    }
    Some(out)
}

fn dependency_levels(does: &[Does], order: &[usize]) -> Vec<(usize, u32)> {
    // The pairwise path is cheap for fill-only or small batches. Do not
    // allocate two interval indexes unless there are many potential pairs.
    let copies = order.iter().filter(|&&i| matches!(does[i], Does::Copy { len, .. } if len > 0)).count();
    if order.len().saturating_mul(copies) >= 262_144
        && let Some(levels) = indexed_levels(does, order)
    {
        return levels;
    }
    pairwise_levels(does, order)
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh { shadow: s, from: a, to: b } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// The host copy that holds `[from, to)` on the card once what `writers`
/// write is there: the one they all write it through, or without any the
/// one shaders would be given.
fn holder(writers: &[Writer], from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    let mut found: Option<&Arc<Shadow>> = None;
    for w in writers.iter().filter(|w| meet((w.from, w.to), (from, to))) {
        match (&w.shadow, found) {
            (None, _) => return Err("a read-back or a value behind a flight is written there"),
            (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => return Err("flights write it through two host copies"),
            (Some(s), _) => found = Some(s),
        }
    }
    let shadow = match found {
        Some(s) => s.clone(),
        None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
    };
    let (start, len) = shadow.span();
    if shadow.in_place() || (from as u64) < start || to as u64 > start + len {
        return Err("no host copy holds all of it");
    }
    Ok(shadow)
}

/// What the steps of `runs` do, which step each is (its list by address, its
/// place in it), and any `FillTo` captured while the list lock is already held
/// (avoiding thousands of redundant mutex locks and linear searches in `take_steps`).
fn does_of(
    written: &[(usize, usize)],
    runs: &[&HostList],
) -> (Vec<Does>, Vec<(usize, usize)>, Vec<Option<FillTo>>) {
    let mut does = Vec::new();
    let mut steps = Vec::new();
    let mut targets = Vec::new();
    for list in runs {
        let list_addr = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().copies.iter().enumerate() {
            let mut fill_target = None;
            does.push(match step {
                &Step::Copy(dst, src, len) => Does::Copy {
                    dst,
                    src,
                    len,
                    asked: copy_blocked(written, dst, src, len).is_some(),
                },
                Step::Fill(_, src, len, to) => {
                    fill_target = to.clone();
                    Does::Fill {
                        src: *src,
                        len: *len,
                        asked: read_blocked(written, *src, *len),
                        to: to.is_some(),
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    Does::Read {
                        from: at,
                        to: at + len,
                        asked: touches(written, at, at + len),
                    }
                }
                &Step::Host(_, (from, to)) if from < to => Does::Read { from, to, asked: false },
                Step::Refresh(shadow, at, len) => Does::Refresh {
                    shadow: Arc::as_ptr(shadow) as usize,
                    from: *at,
                    to: *at + *len,
                },
                Step::Run(_) => Does::Run,
                Step::Placed(p) => Does::Placed { dst: p.dst, src: p.src, len: p.len },
                Step::GpuWrite(..) | Step::Host(..) => continue,
            });
            steps.push((list_addr, i));
            targets.push(fill_target);
        }
    }
    (does, steps, targets)
}

/// With flights in the air: before which of `runs` the submission is cut so
/// that what reads or writes the bytes of a copy at its place in an earlier
/// list ([`BEHIND_PLACED`]) is done on the card in front of a submission of
/// its own, behind that copy.
pub(super) fn cut_for(runs: &[&HostList]) -> Option<usize> {
    if stage() == 0 || !relay_exact() || !placed_order() || runs.len() < 2 {
        return None;
    }
    // (Most submissions have none.)
    let first = runs.iter().position(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Placed(_))))?;
    if first + 1 == runs.len() {
        return None;
    }
    let written = line().written.clone();
    blocked_by(&written, runs, false)?;
    let (does, steps, _) = does_of(&written, runs);
    let mut behind = None;
    if plan(&does, stage(), true, &mut behind) != Err(BEHIND_PLACED) {
        return None;
    }
    let (placed, reader) = behind?;
    let place = |i: usize| runs.iter().position(|l| std::ptr::from_ref::<HostList>(l) as usize == steps[i].0);
    let cut = place(placed)? + 1;
    (place(reader)? >= cut).then_some(cut)
}

/// Cross-submission cache of verified readable memory regions and pages, using
/// a single `VirtualQuery` to verify whole committed spans (e.g. the 174 MB
/// heap) instead of repeating kernel `VirtualQuery` walks every submission.
/// Range-granularly invalidated by [`invalidate_mapped_range`] whenever title
/// memory is unmapped, freed, or remapped — so unrelated texture streaming
/// remaps never evict the static buffer heap spans.
#[derive(Default)]
struct MappedCache {
    /// Sorted, non-overlapping verified committed readable regions `(start, end)`.
    regions: Vec<(usize, usize)>,
    /// Verified individual pages (fallback when a region is guarded or mixed).
    pages: HashMap<usize, ()>,
}

impl MappedCache {
    /// Returns the end of the cached region covering `addr`, if any.
    #[inline]
    fn find_end(&self, addr: usize) -> Option<usize> {
        let idx = self.regions.partition_point(|&(lo, _)| lo <= addr);
        if idx == 0 {
            return None;
        }
        let (_, hi) = self.regions[idx - 1];
        (addr < hi).then_some(hi)
    }

    #[inline]
    fn covers(&self, from: usize, to: usize) -> bool {
        self.find_end(from).is_some_and(|hi| to <= hi)
    }

    fn insert_region(&mut self, lo: usize, hi: usize) {
        if lo >= hi {
            return;
        }
        const MAX_REGIONS: usize = 2048;
        if self.regions.len() >= MAX_REGIONS {
            self.regions.clear();
        }
        let mut idx = self.regions.partition_point(|&(r_lo, _)| r_lo < lo);
        let mut new_lo = lo;
        let mut new_hi = hi;
        if idx > 0 && self.regions[idx - 1].1 >= new_lo {
            idx -= 1;
            new_lo = new_lo.min(self.regions[idx].0);
            new_hi = new_hi.max(self.regions[idx].1);
        }
        let mut end = idx;
        while end < self.regions.len() && self.regions[end].0 <= new_hi {
            new_hi = new_hi.max(self.regions[end].1);
            end += 1;
        }
        self.regions.splice(idx..end, std::iter::once((new_lo, new_hi)));
    }

    /// Removes only `[at, at + len)` from cached readable regions and pages.
    /// When `len == 0` (whole-allocation free), removes any region containing `at`
    /// and clears fallback pages.
    fn invalidate_range(&mut self, at: usize, len: usize) {
        if len == 0 {
            if at == 0 {
                self.regions.clear();
                self.pages.clear();
                return;
            }
            let idx = self.regions.partition_point(|&(lo, _)| lo <= at);
            if idx > 0 && self.regions[idx - 1].1 > at {
                self.regions.remove(idx - 1);
            }
            self.pages.clear();
            return;
        }
        let u_lo = at;
        let u_hi = at.saturating_add(len);
        if !self.regions.is_empty() {
            let mut idx = self.regions.partition_point(|&(lo, _)| lo < u_lo);
            if idx > 0 && self.regions[idx - 1].1 > u_lo {
                idx -= 1;
            }
            let mut end = idx;
            while end < self.regions.len() && self.regions[end].0 < u_hi {
                end += 1;
            }
            if idx < end {
                let first_lo = self.regions[idx].0;
                let last_hi = self.regions[end - 1].1;
                let mut replacement = [None, None];
                let mut n = 0;
                if first_lo < u_lo {
                    replacement[n] = Some((first_lo, u_lo));
                    n += 1;
                }
                if last_hi > u_hi {
                    replacement[n] = Some((u_hi, last_hi));
                    n += 1;
                }
                self.regions.splice(idx..end, replacement[..n].iter().flatten().copied());
            }
        }
        if !self.pages.is_empty() {
            let first_p = u_lo / 4096;
            let last_p = u_hi.div_ceil(4096);
            self.pages.retain(|&p, _| p < first_p || p >= last_p);
        }
    }
}

/// Fast atomic flag so `invalidate_mapped_range` skips locking before first use.
static MAPPED_HAS_DATA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Persistent readable-span cache shared across submissions (locked once per
/// `take_steps` call under the submission lock).
static PERSISTENT_MAPPED: Mutex<MappedCache> = Mutex::new(MappedCache {
    regions: Vec::new(),
    pages: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
});

/// Evicts `[at, at + len)` (or the allocation containing `at` when `len == 0`)
/// from the cross-submission `VirtualQuery` readable-span cache.
pub(crate) fn invalidate_mapped_range(at: usize, len: usize) {
    if !MAPPED_HAS_DATA.load(Ordering::Acquire) {
        return;
    }
    let mut cache = PERSISTENT_MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    cache.invalidate_range(at, len);
    if cache.regions.is_empty() && cache.pages.is_empty() {
        MAPPED_HAS_DATA.store(false, Ordering::Release);
    }
}

/// Whether every page of `[from, to)` can be read.
fn mapped(from: usize, to: usize, cache: &mut MappedCache) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
        VirtualQuery,
    };
    const PAGE: usize = 4096;
    const READABLE: u32 = PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY;
    if cache.covers(from, to) {
        crate::phase2_prof::inc(crate::phase2_prof::c::CS_MAPPED_HITS);
        return true;
    }
    let mut cur = from;
    while cur < to {
        if let Some(hi) = cache.find_end(cur) {
            crate::phase2_prof::inc(crate::phase2_prof::c::CS_MAPPED_HITS);
            cur = hi;
            continue;
        }
        crate::phase2_prof::inc(crate::phase2_prof::c::CS_MAPPED_MISSES);
        crate::phase2_prof::inc(crate::phase2_prof::c::CS_VQ_CALLS);
        crate::phase2_prof::inc(crate::phase2_prof::c::OS_VIRTUAL_QUERY);
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            VirtualQuery(
                cur as *const core::ffi::c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        } != 0;
        if ok && mbi.State == MEM_COMMIT && (mbi.Protect & PAGE_GUARD) == 0 && (mbi.Protect & READABLE) != 0 {
            let r_lo = mbi.BaseAddress as usize;
            let r_hi = r_lo.saturating_add(mbi.RegionSize);
            if r_hi > cur {
                cache.insert_region(r_lo, r_hi);
                MAPPED_HAS_DATA.store(true, Ordering::Release);
                cur = r_hi;
                continue;
            }
        }
        // Fallback: probe page-by-page via `read_into` (handles guarded pages).
        let page = cur / PAGE;
        if !cache.pages.contains_key(&page) {
            if !read_into(cur as *const u8, &mut [0]) {
                return false;
            }
            if cache.pages.len() >= 4096 {
                cache.pages.clear();
            }
            cache.pages.insert(page, ());
            MAPPED_HAS_DATA.store(true, Ordering::Release);
        }
        cur = (page + 1) * PAGE;
    }
    true
}

/// A table by addresses and numbers of ours.
type HashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<AddressHash>>;

/// A step done on the card.
struct Op {
    from: (Arc<Shadow>, usize),
    len: usize,
    /// Its place in the buffer between.
    at: u64,
    level: u32,
    to: To,
}

enum To {
    /// A host copy, and the title address.
    Copy(Arc<Shadow>, usize),
    /// A descriptor slot (title heap, slot).
    Slot(usize, u32),
    /// A buffer at a byte offset.
    Buffer(ID3D12Resource, u64),
}

/// Whether `card_steps` batches `reads` into a single `cs_5_1` `GATHER_FILLS`
/// compute pass with Enhanced Barriers (`VICTORY_CARD_STEPS_GATHER`, on unless `0`).
fn gather_fills_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_STEPS_GATHER").is_none_or(|v| v != "0"))
}

/// Number of unique source buffers bound per `GATHER_FILLS` dispatch (`t0..t7`).
const GATHER_SOURCES: usize = 8;

/// Maximum bytes copied per threadgroup job in `GATHER_FILLS` so large spans
/// fan out across RX 6800 CUs while tiny fills stay 1 group each.
const GATHER_CHUNK: u64 = 16 << 10;

/// Batched byte-exact gather compute shader (`cs_5_1`) replacing 145–173 tiny
/// `CopyBufferRegion` + legacy barrier cycles in `card_steps::record`.
///
/// Zero `groupshared` LDS and zero `GroupMemoryBarrierWithGroupSync()` calls,
/// so the `len == 0` guard is 100% FXC `cs_5_1`-compliant. Aligned 4-byte
/// destination dwords use plain `Store`; only partial head/tail dwords (<4 B)
/// use commuting `InterlockedAnd` + `InterlockedOr` on disjoint byte masks so
/// arbitrary byte-unaligned `src_off`, `dst_off`, and `len` are race-free and
/// never read past the final dword of `src`.
const GATHER_FILLS_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), UAV(u0)"
cbuffer Params : register(b0) {
    uint base_job;
};
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
ByteAddressBuffer src4 : register(t4);
ByteAddressBuffer src5 : register(t5);
ByteAddressBuffer src6 : register(t6);
ByteAddressBuffer src7 : register(t7);
ByteAddressBuffer jobs : register(t8);
RWByteAddressBuffer dst : register(u0);

uint load_u32(uint src_idx, uint at) {
    if (src_idx == 0u) return src0.Load(at);
    if (src_idx == 1u) return src1.Load(at);
    if (src_idx == 2u) return src2.Load(at);
    if (src_idx == 3u) return src3.Load(at);
    if (src_idx == 4u) return src4.Load(at);
    if (src_idx == 5u) return src5.Load(at);
    if (src_idx == 6u) return src6.Load(at);
    return src7.Load(at);
}

uint read_unaligned(uint src_idx, uint src_addr, uint count) {
    uint s_align = src_addr & ~3u;
    uint s_rem = src_addr & 3u;
    uint lo = load_u32(src_idx, s_align);
    if (s_rem == 0u) return lo;
    uint s_shift = s_rem * 8u;
    uint v = lo >> s_shift;
    if (s_rem + count > 4u) {
        uint hi = load_u32(src_idx, s_align + 4u);
        v |= hi << (32u - s_shift);
    }
    return v;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint4 job = jobs.Load4((base_job + gid.x) * 16u);
    uint src_idx = job.x;
    uint src_off = job.y;
    uint dst_off = job.z;
    uint len = job.w;
    if (len == 0u) return;

    uint first_dw = dst_off & ~3u;
    uint last_dw = (dst_off + len - 1u) & ~3u;
    uint num_dwords = ((last_dw - first_dw) >> 2u) + 1u;

    [loop]
    for (uint w = tid; w < num_dwords; w += 64u) {
        uint d_addr = first_dw + w * 4u;
        uint lo_b = max(d_addr, dst_off);
        uint hi_b = min(d_addr + 4u, dst_off + len);
        uint count = hi_b - lo_b;
        uint s_addr = src_off + (lo_b - dst_off);
        uint val = read_unaligned(src_idx, s_addr, count);
        if (count == 4u) {
            dst.Store(d_addr, val);
        } else {
            uint dst_shift = (lo_b - d_addr) * 8u;
            uint mask = ((1u << (count * 8u)) - 1u) << dst_shift;
            uint bits = (val << dst_shift) & mask;
            uint orig;
            dst.InterlockedAnd(d_addr, ~mask, orig);
            dst.InterlockedOr(d_addr, bits, orig);
        }
    }
}
"#;

struct GatherPass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn gather_pass(host: &Host) -> Option<&'static GatherPass> {
    static PASS: OnceLock<Option<GatherPass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(GATHER_FILLS_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: `code` lives through root-sig and PSO creation; the root signature is embedded in it.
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
            Some(GatherPass { root, pso })
        }
    })
    .as_ref()
}

/// Packs `(src_key, src_off, dst_off, len)` reads into batches of at most
/// `max_sources` unique sources, splitting reads larger than `chunk_bytes` on
/// 4-byte destination boundaries when possible. Returns `None` if any offset
/// plus length exceeds `u32::MAX`.
fn pack_gather_jobs(
    reads: &[(usize, u64, u64, u64)],
    max_sources: usize,
    chunk_bytes: u64,
) -> Option<Vec<(Vec<usize>, Vec<[u32; 4]>)>> {
    if max_sources == 0 || chunk_bytes == 0 {
        return None;
    }
    let mut batches: Vec<(Vec<usize>, Vec<[u32; 4]>)> = Vec::new();
    for &(src_key, src_off, dst_off, len) in reads {
        if len == 0 {
            continue;
        }
        let src_end = src_off.checked_add(len)?;
        let dst_end = dst_off.checked_add(len)?;
        if src_end > u64::from(u32::MAX) || dst_end > u64::from(u32::MAX) {
            return None;
        }
        let (batch_idx, local_idx) = if let Some((bi, li)) = batches
            .iter()
            .enumerate()
            .find_map(|(bi, (srcs, _))| srcs.iter().position(|&k| k == src_key).map(|li| (bi, li)))
        {
            (bi, li)
        } else if let Some(bi) = batches.iter().position(|(srcs, _)| srcs.len() < max_sources) {
            let li = batches[bi].0.len();
            batches[bi].0.push(src_key);
            (bi, li)
        } else {
            let bi = batches.len();
            batches.push((vec![src_key], Vec::new()));
            (bi, 0)
        };
        let jobs = &mut batches[batch_idx].1;
        let mut done = 0u64;
        while done < len {
            let rem = len - done;
            let mut take = rem.min(chunk_bytes);
            if take < rem {
                // Keep interior chunk splits on 4-byte `dst` boundaries so no
                // split point falls mid-dword.
                let rem4 = (dst_off + done + take) & 3;
                if take > rem4 {
                    take -= rem4;
                }
            }
            jobs.push([
                local_idx as u32,
                (src_off + done) as u32,
                (dst_off + done) as u32,
                take as u32,
            ]);
            done += take;
        }
    }
    Some(batches)
}

/// Constructs a layoutless `D3D12_BUFFER_BARRIER` borrowing `res`.
///
/// # Safety
/// `res` must remain alive across the subsequent `ID3D12GraphicsCommandList7::Barrier` call.
unsafe fn buf_barrier(
    res: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        // SAFETY: borrowed pointer matching `host::uav_to_compute_barriers`; never dropped.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Offset: 0,
        Size: u64::MAX,
    }
}

/// Emits a non-empty slice of `D3D12_BUFFER_BARRIER`s on `l7`.
///
/// # Safety
/// `l7` is open and every borrowed resource in `barriers` is alive.
unsafe fn emit_buf_barriers(l7: &ID3D12GraphicsCommandList7, barriers: &[D3D12_BUFFER_BARRIER]) {
    if barriers.is_empty() {
        return;
    }
    let group = [D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: barriers.as_ptr(),
        },
    }];
    // SAFETY: caller upholds open list7 and live resources.
    unsafe { l7.Barrier(&group) };
}

/// Records a level of what [`stage`] describes into `list` (open): `reads`
/// are copied into `between` (source, offset in it, offset in `between`,
/// bytes), then `writes` out of it (destination, offset in it, offset in
/// `between`, bytes). `between` is left readable as constants (and must be
/// so, unless this is the `first` level), the others in the common state,
/// as the submission's lists expect them.
fn record(
    first: bool,
    list: &HostList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let raw_list: &ID3D12GraphicsCommandList = &list.list;
    let mut sources: Vec<&ID3D12Resource> = Vec::with_capacity(reads.len().min(8));
    let mut dests: Vec<&ID3D12Resource> = Vec::with_capacity(writes.len().min(8));
    for (all, out) in [(reads, &mut sources), (writes, &mut dests)] {
        for &(buffer, ..) in all {
            if !out.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                out.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| dests.iter().any(|d| d.as_raw() == b.as_raw());

    // Enhanced Barriers + batched `GATHER_FILLS` compute pass (eliminates
    // 145–173 tiny `CopyBufferRegion` DMA BLTs and legacy full-pipe barriers).
    if enhanced_barriers()
        && gather_fills_on()
        && !reads.is_empty()
        && let Ok(l7) = raw_list.cast::<ID3D12GraphicsCommandList7>()
        && let Some(pass) = host().and_then(gather_pass)
    {
        let keyed: Vec<(usize, u64, u64, u64)> = reads
            .iter()
            .map(|&(buf, off, at, len)| (buf.as_raw() as usize, off, at, len))
            .collect();
        if let Some(batches) = pack_gather_jobs(&keyed, GATHER_SOURCES, GATHER_CHUNK) {
            let total_jobs: usize = batches.iter().map(|(_, jobs)| jobs.len()).sum();
            let scratch_bytes = (total_jobs as u64) * 16;
            if total_jobs > 0
                && let Some((jobs_gpu, jobs_ptr)) = list.scratch(scratch_bytes)
            {
                // SAFETY: `raw_list`/`l7` is open, `jobs_ptr` has `total_jobs * 16`
                // writable upload bytes kept alive until `list.reset()`, and all
                // source/dest/`between` resources remain alive through submission.
                unsafe {
                    // 1. Pre-gather RX 6800-compliant Enhanced Buffer Barriers
                    //    (never OR `S_ALL`, never `A_DSW` in `AccessBefore`).
                    let mut pre: Vec<D3D12_BUFFER_BARRIER> = Vec::with_capacity(sources.len() + dests.len() + 1);
                    if first {
                        for &s in &sources {
                            pre.push(buf_barrier(
                                s,
                                D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_ACCESS_COMMON,
                                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                            ));
                        }
                        for &d in &dests {
                            if !sources.iter().any(|s| s.as_raw() == d.as_raw()) {
                                pre.push(buf_barrier(
                                    d,
                                    D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                                    D3D12_BARRIER_SYNC_COPY,
                                    D3D12_BARRIER_ACCESS_COMMON,
                                    D3D12_BARRIER_ACCESS_COPY_DEST,
                                ));
                            }
                        }
                    } else {
                        pre.push(buf_barrier(
                            between,
                            D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_ALL_SHADING,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        ));
                    }
                    emit_buf_barriers(&l7, &pre);

                    // 2. Write job table and dispatch batched `GATHER_FILLS` CS.
                    raw_list.SetComputeRootSignature(&pass.root);
                    raw_list.SetPipelineState(&pass.pso);
                    raw_list.SetComputeRootUnorderedAccessView(10, between.GetGPUVirtualAddress());
                    let mut job_cursor = 0usize;
                    for (batch_srcs, batch_jobs) in &batches {
                        if batch_jobs.is_empty() {
                            continue;
                        }
                        let dst_words = jobs_ptr.cast::<[u32; 4]>().add(job_cursor);
                        std::ptr::copy_nonoverlapping(batch_jobs.as_ptr(), dst_words, batch_jobs.len());
                        let mut first_gpu = 0u64;
                        let mut src_gpus = [0u64; GATHER_SOURCES];
                        for (slot, &raw_key) in batch_srcs.iter().enumerate() {
                            if let Some(&res) = sources.iter().find(|s| s.as_raw() as usize == raw_key) {
                                let va = res.GetGPUVirtualAddress();
                                src_gpus[slot] = va;
                                if slot == 0 {
                                    first_gpu = va;
                                }
                            }
                        }
                        for (slot, &va) in src_gpus.iter().enumerate() {
                            raw_list.SetComputeRootShaderResourceView(
                                1 + slot as u32,
                                if slot < batch_srcs.len() { va } else { first_gpu },
                            );
                        }
                        raw_list.SetComputeRootShaderResourceView(9, jobs_gpu + (job_cursor as u64) * 16);
                        const MOST_GROUPS: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                        let count = batch_jobs.len() as u32;
                        let mut done = 0u32;
                        while done < count {
                            let n = (count - done).min(MOST_GROUPS);
                            raw_list.SetComputeRoot32BitConstants(0, 1, (&raw const done).cast(), 0);
                            raw_list.Dispatch(n, 1, 1);
                            done += n;
                        }
                        job_cursor += batch_jobs.len();
                    }

                    // 3. Post-gather Enhanced Barriers (+ optional `writes`).
                    if writes.is_empty() {
                        let mut post: Vec<D3D12_BUFFER_BARRIER> = Vec::with_capacity(1 + sources.len());
                        post.push(buf_barrier(
                            between,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            D3D12_BARRIER_ACCESS_CONSTANT_BUFFER | D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        ));
                        for &s in &sources {
                            post.push(buf_barrier(
                                s,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                D3D12_BARRIER_ACCESS_COMMON,
                            ));
                        }
                        emit_buf_barriers(&l7, &post);
                    } else {
                        let mut mid: Vec<D3D12_BUFFER_BARRIER> = Vec::with_capacity(1 + sources.len());
                        mid.push(buf_barrier(
                            between,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_ALL_SHADING,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER,
                        ));
                        for &s in &sources {
                            if both(s) {
                                mid.push(buf_barrier(
                                    s,
                                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                    D3D12_BARRIER_SYNC_COPY,
                                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                    D3D12_BARRIER_ACCESS_COPY_DEST,
                                ));
                            } else {
                                mid.push(buf_barrier(
                                    s,
                                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                    D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                    D3D12_BARRIER_ACCESS_COMMON,
                                ));
                            }
                        }
                        emit_buf_barriers(&l7, &mid);
                        for &(buffer, offset, at, len) in writes {
                            raw_list.CopyBufferRegion(buffer, offset, between, at, len);
                        }
                        let mut done: Vec<D3D12_BUFFER_BARRIER> = Vec::with_capacity(dests.len());
                        for &d in &dests {
                            done.push(buf_barrier(
                                d,
                                D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_ACCESS_COPY_DEST,
                                D3D12_BARRIER_ACCESS_COMMON,
                            ));
                        }
                        emit_buf_barriers(&l7, &done);
                    }
                }
                return;
            }
        }
    }

    // Legacy fallback (`VICTORY_ENHANCED_BARRIERS=0`, `VICTORY_CARD_STEPS_GATHER=0`,
    // empty reads, >4 GiB source offset, or scratch OOM).
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    let constants = source | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    let mut barriers = Vec::with_capacity(1 + sources.len());
    barriers.push(transition(between, dest, constants));
    barriers.extend(sources.iter().map(|b| transition(b, source, if both(b) { dest } else { common })));
    let done: Vec<D3D12_RESOURCE_BARRIER> = dests.iter().map(|b| transition(b, dest, common)).collect();
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        if first {
            // What earlier lists' shaders wrote in the buffers touched by this stage.
            let mut uav_targets: Vec<&ID3D12Resource> = Vec::with_capacity(sources.len() + dests.len());
            uav_targets.extend(sources.iter().copied());
            uav_targets.extend(dests.iter().copied());
            crate::host::uav_to_copy_barriers(raw_list, &uav_targets);
        } else {
            raw_list.ResourceBarrier(&[transition(between, constants, dest)]);
        }
        for &(buffer, offset, at, len) in reads {
            raw_list.CopyBufferRegion(between, at, buffer, offset, len);
        }
        raw_list.ResourceBarrier(&barriers);
        for &(buffer, offset, at, len) in writes {
            raw_list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        if !done.is_empty() {
            raw_list.ResourceBarrier(&done);
        }
    }
}

/// The list in front of a submission's, and its buffer ([`BETWEEN`] bytes).
struct Own {
    list: HostList,
    between: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped.
static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());
const POOL_MOST: usize = 24;

pub(super) fn trim() {
    let dropped: Vec<Own> = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let n = pool.len().saturating_sub(2);
        pool.drain(..n).collect()
    };
    for own in dropped {
        super::retire(own);
    }
}

/// Since the last frame-rate line: fills and copies done on the card, their
/// bytes, and submissions that waited instead, refused by a check.
static DONE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What [`Host::card_steps`] took off a submission: the list that does it,
/// for the submission to run first, and per-list bitmasks of taken step
/// indices (eliminates 5k+ `HashSet` inserts and 20k+ probes per frame).
pub(super) struct Taken {
    own: Own,
    steps: Vec<(usize, Vec<u64>)>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// Whether step `i` of `list` is done by this.
    #[inline]
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        let addr = std::ptr::from_ref(list) as usize;
        for (a, bits) in &self.steps {
            if *a == addr {
                return bits.get(i >> 6).is_some_and(|w| (w & (1u64 << (i & 63))) != 0);
            }
        }
        false
    }

    fn copied(&self) -> impl Iterator<Item = Writer> {
        self.copied.iter().map(|(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(super) fn landed(self) {
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        drop(std::mem::take(&mut *self.own.list.deferred()));
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < POOL_MOST {
            pool.push(self.own);
        } else {
            drop(pool);
            super::retire(self.own);
        }
    }
}

impl Host {
    /// With flights in the air: if what keeps `runs` from being prepared
    /// now is reads of title memory that can all be done on the card
    /// ([`stage`]), the list that does them. `None` if nothing is in the
    /// way or the old wait is due. Under the submission lock.
    pub(super) fn card_steps(&self, runs: &[&HostList]) -> Option<Taken> {
        if stage() == 0 || !relay_exact() {
            return None;
        }
        let _p2_cs = crate::phase2_prof::span(crate::phase2_prof::t::CS_TOTAL);
        let began = std::time::Instant::now();
        let written = {
            let _p2_ll = crate::phase2_prof::span(crate::phase2_prof::t::CS_LOCK_LINE);
            let line = line();
            if line.written.is_empty() {
                return None;
            }
            line.written.clone()
        };
        let looked = crate::timeline::span("steps on the card: whether in the way");
        {
            let _p2_bb = crate::phase2_prof::span(crate::phase2_prof::t::CS_BLOCKED_BY);
            blocked_by(&written, runs, false)?;
        }
        let (copies, read) = {
            let _p2_cp = crate::phase2_prof::span(crate::phase2_prof::t::CS_COPIES);
            let copies = {
                let line = line();
                copies(&line)
            };
            let read = copied_read(&copies, runs);
            (copies, read)
        };
        let _ = &copies;
        looked.end();
        let taken = if read {
            Err("a copy done on the card is read through another host copy")
        } else {
            self.take_steps(&written, runs)
        };
        crate::port_cbv::TRACE_US[0].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        match taken {
            Ok(taken) => taken,
            Err(why) => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                crate::port_cbv::TRACE_CARD_STEPS[3].fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                refused(why);
                let _ = why;
                None
            }
        }
    }

    fn take_steps(&self, written: &[(usize, usize)], runs: &[&HostList]) -> Result<Option<Taken>, &'static str> {
        let mut spent = crate::timeline::span("steps on the card: chosen");
        let (does, steps, mut targets) = {
            let _p2_do = crate::phase2_prof::span(crate::phase2_prof::t::CS_DOES_OF);
            does_of(written, runs)
        };
        let chosen = {
            let _p2_pl = crate::phase2_prof::span(crate::phase2_prof::t::CS_PLAN);
            plan(&does, stage(), placed_order(), &mut None)?
        };
        if chosen.is_empty() {
            return Ok(None);
        }
        spent.next("steps on the card: what holds their bytes");
        let mut writers = {
            let _p2_ll = crate::phase2_prof::span(crate::phase2_prof::t::CS_LOCK_LINE);
            let line = line();
            let mut all = writers(&line.line);
            all.extend(line.landing.iter().map(|w| Writer {
                shadow: w.shadow.clone(),
                ..*w
            }));
            all
        };
        let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
        let mut places: HashMap<(usize, usize, usize, u32), u64> = HashMap::default();
        let mut held: HashMap<(usize, usize), Arc<Shadow>> = HashMap::default();
        let mut room = PERSISTENT_MAPPED.lock().unwrap_or_else(|e| e.into_inner());
        let mut end = 0u64;
        let (mut p2_holder_us, mut p2_mapped_us, mut p2_else_us) = (0u64, 0u64, 0u64);
        let p2_on = crate::phase2_prof::on();
        for &(i, level) in &chosen {
            let Some(((src, _), (dst, _))) = reads_writes(&does[i]) else {
                continue;
            };
            let (Does::Copy { len, .. } | Does::Fill { len, .. }) = does[i] else {
                continue;
            };
            if len == 0 {
                return Err("nothing to read");
            }
            let from = match held.get(&(src, len)) {
                Some(from) => from.clone(),
                None => {
                    let t0 = p2_on.then(std::time::Instant::now);
                    let from = holder(&writers, src, src + len)?;
                    if let Some(t0) = t0 {
                        p2_holder_us += t0.elapsed().as_micros() as u64;
                    }
                    held.insert((src, len), from.clone());
                    from
                }
            };
            let place = (Arc::as_ptr(&from) as usize, src, len, level);
            let at = match places.get(&place) {
                Some(&at) => at,
                None => {
                    if end + len as u64 > BETWEEN {
                        return Err("too much at once");
                    }
                    let t0 = p2_on.then(std::time::Instant::now);
                    let ok = mapped(src, src + len, &mut room);
                    if let Some(t0) = t0 {
                        p2_mapped_us += t0.elapsed().as_micros() as u64;
                    }
                    if !ok {
                        return Err("not all of what it reads is mapped");
                    }
                    let at = end;
                    end = (end + len as u64).next_multiple_of(256);
                    places.insert(place, at);
                    at
                }
            };
            let to = match does[i] {
                Does::Copy { .. } => {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CS_COPIES);
                    let t0 = p2_on.then(std::time::Instant::now);
                    let to = holder(&writers, dst, dst + len)?;
                    if let Some(t0) = t0 {
                        p2_holder_us += t0.elapsed().as_micros() as u64;
                    }
                    let t0 = p2_on.then(std::time::Instant::now);
                    let els = elsewhere(&does, Arc::as_ptr(&to) as usize, dst, dst + len);
                    if let Some(t0) = t0 {
                        p2_else_us += t0.elapsed().as_micros() as u64;
                    }
                    if els {
                        return Err("another host copy of what it writes is read");
                    }
                    let t0 = p2_on.then(std::time::Instant::now);
                    let ok = mapped(dst, dst + len, &mut room);
                    if let Some(t0) = t0 {
                        p2_mapped_us += t0.elapsed().as_micros() as u64;
                    }
                    if !ok {
                        return Err("not all of what it writes is mapped");
                    }
                    writers.push(Writer {
                        shadow: Some(to.clone()),
                        from: dst,
                        to: dst + len,
                        copy: true,
                    });
                    held.retain(|&(s, l), _| !meet((s, s + l), (dst, dst + len)));
                    To::Copy(to, dst)
                }
                _ => {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CS_FILLS);
                    match targets[i].take() {
                        Some(FillTo::Slot(heap, index)) => To::Slot(heap, index),
                        Some(FillTo::Buffer(buffer, off)) => To::Buffer(buffer, off),
                        None => continue,
                    }
                }
            };
            ops.push(Op {
                from: (from, src),
                len,
                at,
                level,
                to,
            });
        }
        if p2_on {
            crate::phase2_prof::record_time(crate::phase2_prof::t::CS_HOLDER, p2_holder_us);
            crate::phase2_prof::record_time(crate::phase2_prof::t::CS_MAPPED_VQ, p2_mapped_us);
            crate::phase2_prof::record_time(crate::phase2_prof::t::CS_ELSEWHERE, p2_else_us);
        }
        // The staged bytes feed copies and descriptor slots. If any source or
        // destination is out of range, leave the whole plan to the normal path
        // before recording refreshes, publishing slots, or marking GPU writes.
        for op in &ops {
            let len = op.len as u64;
            let from = &op.from.0;
            let fits_width = |width: u64, offset: u64| offset.checked_add(len).is_some_and(|end| end <= width);
            let valid_destination = match &op.to {
                To::Copy(to, dst) => fits_width(to.width(), to.offset(*dst as u64)),
                To::Buffer(buffer, off) => {
                    // SAFETY: ops retains the resource throughout this check.
                    let width = unsafe { buffer.GetDesc() }.Width;
                    fits_width(width, *off)
                }
                To::Slot(..) => true,
            };
            if !valid_destination || !fits_width(from.width(), from.offset(op.from.1 as u64))
                || op.at.checked_add(len).is_none_or(|end| end > BETWEEN)
            {
                static REJECTED: AtomicU64 = AtomicU64::new(0);
                let count = REJECTED.fetch_add(1, Ordering::Relaxed) + 1;
                if count <= 16 || count.is_power_of_two() {
                    tracing::warn!(count, len, source = op.from.1, staging_offset = op.at, "card step outside its buffer; using the normal path");
                }
                return Err("card step outside its buffer");
            }
        }
        spent.next("steps on the card: the list");
        let (copies_recorded, fills_recorded) = {
            let _p2_rec = crate::phase2_prof::span(crate::phase2_prof::t::CS_RECORD);
            let Some(own) = self.own_list() else {
                return Err("no host list or buffer for it");
            };
            let mut spans: ByCopy<(Arc<Shadow>, usize, usize)> = ByCopy::default();
            for op in &ops {
                let to = match &op.to {
                    To::Copy(to, dst) => Some((to, *dst)),
                    _ => None,
                };
                for (shadow, at) in std::iter::once((&op.from.0, op.from.1)).chain(to) {
                    let span = spans.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| (shadow.clone(), at, at + op.len));
                    (span.1, span.2) = (span.1.min(at), span.2.max(at + op.len));
                }
            }
            for (shadow, from, to) in spans.into_values() {
                shadow.refresh(&own.list, from as u64, (to - from) as u64);
            }
            let mut copied = Vec::new();
            for op in &ops {
                if let To::Copy(to, dst) = &op.to {
                    to.gpu_writes(&own.list, *dst as u64, op.len as u64);
                    copied.push((to.clone(), *dst, *dst + op.len));
                }
            }
            #[cfg(feature = "diagnostics")]
            own.list.note_op(|| format!("{} copies of title memory done on the card, {end} bytes (VICTORY_CARD_STEPS)", ops.len()));
            let levels = ops.iter().map(|op| op.level).max().unwrap_or(0);
            for level in 0..=levels {
                let mut reads = Vec::new();
                let mut writes = Vec::new();
                for op in ops.iter().filter(|op| op.level == level) {
                    let len = op.len as u64;
                    let read = (&op.from.0.buffer, op.from.0.offset(op.from.1 as u64), op.at, len);
                    if places.remove(&(Arc::as_ptr(&op.from.0) as usize, op.from.1, op.len, level)).is_some() {
                        reads.push(read);
                    }
                    match &op.to {
                        To::Copy(to, dst) => writes.push((&to.buffer, to.offset(*dst as u64), op.at, len)),
                        To::Buffer(buffer, off) => writes.push((buffer, *off, op.at, len)),
                        To::Slot(..) => {}
                    }
                }
                record(level == 0, &own.list, &own.between, &reads, &writes);
            }
            own.list.close();
            (copied, own)
        };
        let (copied, own) = (copies_recorded, fills_recorded);
        // SAFETY: a live buffer.
        let gpu = unsafe { own.between.GetGPUVirtualAddress() };
        spent.next("steps on the card: the slots");
        // (11,000 slots a frame in a street, two descriptors each: on
        // several threads, a slot always on the same one, in the steps'
        // order.)
        let parts = if ops.len() < 256 { 1 } else { 4 };
        {
            let _p2_cs = crate::phase2_prof::span(crate::phase2_prof::t::CS_CONST_SLOTS);
            crate::land::each_under(parts, &|part| {
                crate::descriptor::constant_slots_batch(&own.between, gpu, |set_slot| {
                    for op in &ops {
                        if let To::Slot(heap, index) = &op.to
                            && *index as usize / 4 % parts == part
                        {
                            // (A heap that is gone: nothing can read the slot.)
                            set_slot(*heap, *index, op.at, op.len as u32);
                        }
                    }
                });
            });
        }
        let copies = ops.iter().filter(|op| matches!(op.to, To::Copy(..))).count();
        let fills = (ops.len() - copies) as u64;
        let bytes: u64 = ops.iter().map(|op| op.len as u64).sum();
        DONE[0].fetch_add(fills, Ordering::Relaxed);
        DONE[1].fetch_add(copies as u64, Ordering::Relaxed);
        DONE[2].fetch_add(bytes, Ordering::Relaxed);
        crate::port_cbv::TRACE_CARD_STEPS[0].fetch_add(fills, Ordering::Relaxed);
        crate::port_cbv::TRACE_CARD_STEPS[1].fetch_add(copies as u64, Ordering::Relaxed);
        crate::port_cbv::TRACE_CARD_STEPS[2].fetch_add(bytes, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        noted(&ops);
        spent.end();
        let mut taken_steps: Vec<(usize, Vec<u64>)> = Vec::with_capacity(runs.len().min(16));
        for &(i, _) in &chosen {
            let (addr, idx) = steps[i];
            let entry = if let Some(last) = taken_steps.last_mut().filter(|e| e.0 == addr) {
                &mut last.1
            } else if let Some(pos) = taken_steps.iter().position(|e| e.0 == addr) {
                &mut taken_steps[pos].1
            } else {
                taken_steps.push((addr, Vec::new()));
                &mut taken_steps.last_mut().unwrap().1
            };
            let w = idx >> 6;
            if entry.len() <= w {
                entry.resize(w + 1, 0);
            }
            entry[w] |= 1u64 << (idx & 63);
        }
        Ok(Some(Taken {
            own,
            steps: taken_steps,
            copied,
        }))
    }

    /// A list of ours open for recording, and its buffer.
    fn own_list(&self) -> Option<Own> {
        let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(own) = pooled {
            own.list.reset();
            return Some(own);
        }
        let between = self.uav_buffer(BETWEEN)?;
        name(&between, || "copies of title memory on the card".into());
        let list = self.new_list().ok()?;
        Some(Own { list, between })
    }
}

/// Diagnostics: the copies and fills done on the card since the last
/// frame-rate line, by bytes, host copy read and host copy written (start
/// and length; zeros for a fill): how many, and the last title addresses.
#[cfg(feature = "diagnostics")]
type Noted = std::collections::HashMap<(usize, (u64, u64), (u64, u64)), (u64, usize, usize)>;
#[cfg(feature = "diagnostics")]
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn noted(ops: &[Op]) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Default::default);
    for op in ops {
        let (to, dst) = match &op.to {
            To::Copy(to, dst) => (to.span(), *dst),
            To::Slot(..) | To::Buffer(..) => ((0, 0), 0),
        };
        let e = noted.entry((op.len, op.from.0.span(), to)).or_default();
        *e = (e.0 + 1, op.from.1, dst);
    }
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    if stage() == 0 {
        return;
    }
    let d: Vec<f64> = DONE.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "steps done on the card instead of waiting for flights, per frame (VICTORY_CARD_STEPS={}): {:.2} fills, {:.2} buffer \
         copies, {:.1} KB; {:.2} submissions refused and waited",
        stage(),
        d[0],
        d[1],
        d[2] / 1024.0,
        d[3],
    );
    #[cfg(feature = "diagnostics")]
    {
        let r: Vec<f64> = place::READERS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if r.iter().any(|&n| n > 0.0) {
            tracing::info!(
                "what a copy at its place writes, found read on the CPU behind it, per frame (looks, all threads): {:.2} by \
                 another such copy, {:.2} by a buffer copy, {:.2} by a fill, {:.2} by a texture, {:.2} by a step of ours",
                r[0],
                r[1],
                r[2],
                r[3],
                r[4]
            );
        }
        let noted = NOTED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut noted: Vec<_> = noted.into_iter().collect();
        noted.sort_unstable_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((len, from, to), (n, src, dst)) in noted.into_iter().take(5) {
            let n = n as f64 / frames;
            if to.1 == 0 {
                tracing::info!("done on the card, per frame: {n:.2} fills of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x})", from.0, from.1);
            } else {
                tracing::info!(
                    "done on the card, per frame: {n:.2} copies of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x}) \
                     to that of {:#x}+{:#x} (last {dst:#x})",
                    from.0,
                    from.1,
                    to.0,
                    to.1
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy { dst, src, len, asked }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill { src, len, asked, to: true }
    }

    fn stuck(src: usize, len: usize) -> Does {
        Does::Fill { src, len, asked: false, to: false }
    }

    /// What is done on the card, as (place, level), in stage 2.
    fn planned(does: &[Does]) -> Vec<(usize, u32)> {
        plan(does, 2, true, &mut None).unwrap()
    }

    /// Only what is asked for is taken, all of it, and a step that stands
    /// in none of their ways stays where it is.
    #[test]
    fn steps_apart_from_one_another_are_taken() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, true),
            Does::Refresh { shadow: 1, from: 0, to: 9000 },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read { from: 3100, to: 4000, asked: false },
            stuck(3100, 5),
        ];
        assert_eq!(planned(&does), [(1, 0), (3, 0)]);
        // Two fills of the same bytes.
        assert_eq!(plan(&[fill(0, 64, true), fill(32, 64, true)], 1, true, &mut None), Ok(vec![(0, 0), (1, 0)]));
        assert_eq!(plan(&[fill(0, 64, false)], 1, true, &mut None), Ok(vec![]));
        // Ends that touch are apart.
        let does = [
            copy(1000, 5000, 100, true),
            copy(900, 9000, 100, false),
            copy(1100, 9000, 5, false),
            copy(4900, 9000, 100, false),
        ];
        assert_eq!(planned(&does), [(0, 0)]);
    }

    /// What depends on a taken step, or it on it, is taken too, on the level
    /// the order of the steps asks for.
    #[test]
    fn steps_that_depend_on_one_another_are_taken_in_order() {
        let taken = copy(1000, 5000, 100, true);
        // Reads what it writes, behind and ahead of it.
        assert_eq!(planned(&[taken, fill(1099, 64, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[fill(1099, 64, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(7000, 1050, 10, false)]), [(0, 0), (1, 1)]);
        // Writes what it reads, and what it writes.
        assert_eq!(planned(&[copy(5099, 9000, 1, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(5099, 9000, 1, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(999, 9000, 2, false)]), [(0, 0), (1, 1)]);
        // The same list twice.
        assert_eq!(planned(&[taken, taken]), [(0, 0), (1, 1)]);
        // A chain, with steps apart from it in between, and two fills of one
        // copy on one level.
        let does = [
            copy(8000, 7000, 50, false),
            taken,
            copy(2000, 1010, 20, false),
            fill(90_000, 10, false),
            fill(2000, 20, false),
            fill(2010, 20, true),
            copy(1000, 2005, 5, false),
            fill(1000, 100, false),
        ];
        assert_eq!(planned(&does), [(1, 0), (2, 1), (4, 2), (5, 2), (6, 2), (7, 3)]);
        // A fill is in nobody's way.
        assert_eq!(planned(&[taken, fill(5000, 100, false)]), [(0, 0)]);
        // A copy ahead that a taken one only shares its source with.
        assert_eq!(planned(&[copy(7000, 5000, 10, false), taken]), [(1, 0)]);
    }

    /// A copy at its place in a list is in the way of what reads or writes its
    /// bytes behind it, not of what did ahead of it.
    #[test]
    fn copies_at_their_place_stand_in_the_way_of_what_is_behind_them() {
        let placed = Does::Placed { dst: 2000, src: 3000, len: 64 };
        let behind = |does: &[Does]| {
            let mut found = None;
            let refused = plan(does, 2, true, &mut found);
            assert!(refused.is_ok() || found.is_some() && refused == Err(BEHIND_PLACED));
            assert_eq!(plan(does, 2, false, &mut None).is_err(), does.len() > 1 && !matches!(does, [_, Does::Fill { src: 5000, .. }]));
            found
        };
        assert_eq!(behind(&[fill(2032, 64, true), placed]), None);
        assert_eq!(behind(&[placed, fill(2032, 64, true)]), Some((0, 1)));
        assert_eq!(behind(&[placed, fill(5000, 64, true)]), None);
        assert_eq!(behind(&[fill(2000, 8, true), placed, fill(2000, 8, true)]), Some((1, 2)));
        // One that writes what it copies from, and one that writes over it.
        assert_eq!(behind(&[copy(3000, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(3000, 5000, 8, true)]), Some((0, 1)));
        assert_eq!(behind(&[copy(2060, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(2060, 5000, 8, true)]), Some((0, 1)));
    }

    #[test]
    fn indexed_dependencies_match_pairwise() {
        let mut seed = 0x12345678u32;
        let mut random = |n: usize| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize % n
        };
        for count in [1, 2, 17, 129, 1024, 2800] {
            for _ in 0..8 {
                let does: Vec<_> = (0..count).map(|_| {
                    let src = random(8192);
                    let dst = random(8192);
                    let len = 1 + random(256);
                    if random(3) == 0 {
                        fill(src, len, true)
                    } else {
                        copy(dst, src, len, true)
                    }
                }).collect();
                let order: Vec<_> = (0..count).filter(|_| random(5) != 0).collect();
                let expected = pairwise_levels(&does, &order);
                assert_eq!(indexed_levels(&does, &order), Some(expected.clone()));
                assert_eq!(dependency_levels(&does, &order), expected);
            }
        }
        let adjacent = [copy(32, 0, 16, true), fill(48, 8, true), fill(47, 2, true)];
        assert_eq!(indexed_levels(&adjacent, &[0, 1, 2]), Some(vec![(0, 0), (1, 0), (2, 1)]));
        let empty = [copy(32, 0, 16, true), fill(33, 0, true)];
        assert!(indexed_levels(&empty, &[0, 1]).is_none());
        assert_eq!(dependency_levels(&empty, &[0, 1]), pairwise_levels(&empty, &[0, 1]));
    }

    /// Whatever the steps, done level by level (in a level every read
    /// before every write) they read and leave what they read and leave one
    /// after the other, the CPU's steps ahead of all of them.
    #[test]
    fn levels_do_what_the_order_does() {
        let mut seed = 12345u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut done, mut refused) = (0, 0);
        for _ in 0..4000 {
            let does: Vec<Does> = (0..2 + random(9))
                .map(|_| {
                    let (at, other, len) = (random(60) as usize, random(60) as usize, 1 + random(8) as usize);
                    let asked = random(4) == 0;
                    match random(8) {
                        0..4 => copy(at, other, len, asked),
                        4..6 => fill(at, len, asked),
                        6 => stuck(at, len),
                        _ => Does::Read { from: at, to: at + len, asked: false },
                    }
                })
                .collect();
            let Ok(chosen) = plan(&does, 2, true, &mut None) else {
                refused += 1;
                continue;
            };
            done += 1;
            let start: Vec<u32> = (0..80).collect();
            // One after the other: what each reads, and what is left.
            let mut memory = start.clone();
            let mut wanted = Vec::new();
            for d in &does {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                wanted.push(memory[from..to].to_vec());
                if let Does::Copy { dst, src, len, .. } = *d {
                    memory.copy_within(src..src + len, dst);
                }
            }
            // The CPU's, then the card's.
            let mut cpu = start.clone();
            let taken = |i: usize| chosen.iter().any(|c| c.0 == i);
            for (i, d) in does.iter().enumerate().filter(|&(i, _)| !taken(i)) {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                assert_eq!(cpu[from..to], wanted[i][..], "step {i} of {does:?}");
                if let Does::Copy { dst, src, len, .. } = *d {
                    cpu.copy_within(src..src + len, dst);
                }
            }
            let mut card = cpu.clone();
            for level in 0..=chosen.iter().map(|c| c.1).max().unwrap_or(0) {
                let of: Vec<usize> = chosen.iter().filter(|c| c.1 == level).map(|c| c.0).collect();
                let before = card.clone();
                for i in of {
                    let ((from, to), (dst, _)) = reads_writes(&does[i]).unwrap();
                    assert_eq!(before[from..to], wanted[i][..], "step {i} of {does:?}: {chosen:?}");
                    if matches!(does[i], Does::Copy { .. }) {
                        card[dst..dst + to - from].copy_from_slice(&before[from..to]);
                    }
                }
            }
            assert_eq!(card, memory, "{does:?}: {chosen:?}");
        }
        assert!(done > 500 && refused > 100, "{done} {refused}");
    }

    /// What cannot be done on the card refuses the lot, where it stands in
    /// the way.
    #[test]
    fn steps_in_the_way_are_refused() {
        let taken = copy(1000, 5000, 100, true);
        assert!(plan(&[taken, Does::Run], 2, true, &mut None).is_err());
        // A texture that itself waits for flights; a fill that cannot be
        // taken but waits.
        assert!(plan(&[taken, Does::Read { from: 1, to: 2, asked: true }], 2, true, &mut None).is_err());
        assert!(plan(&[Does::Fill { src: 1, len: 1, asked: true, to: false }], 2, true, &mut None).is_err());
        // Reads on the CPU of what it writes: behind it, not ahead of it.
        for read in [Does::Read { from: 900, to: 1001, asked: false }, stuck(1050, 3)] {
            assert!(plan(&[taken, read], 2, true, &mut None).is_err(), "{read:?} behind");
            assert_eq!(planned(&[read, taken]), [(1, 0)], "{read:?} ahead");
        }
        // Also of what is taken along.
        assert!(plan(&[taken, copy(3000, 1000, 10, false), stuck(3005, 1)], 2, true, &mut None).is_err());
        // Into itself, and copies without stage 2.
        assert!(plan(&[copy(1000, 1050, 100, true)], 2, true, &mut None).is_err());
        assert!(plan(&[taken], 1, true, &mut None).is_err());
        assert!(plan(&[fill(1000, 4, true), copy(1000, 5000, 100, false)], 1, true, &mut None).is_err());
    }

    #[test]
    fn a_refresh_of_another_host_copy_is_seen() {
        let does = [Does::Refresh { shadow: 7, from: 100, to: 200 }];
        assert!(!elsewhere(&does, 7, 100, 200));
        assert!(elsewhere(&does, 8, 199, 300));
        assert!(!elsewhere(&does, 8, 200, 300));
    }

    /// A value written behind a flight, or a read-back, is in no host copy
    /// before it lands.
    #[test]
    fn what_no_host_copy_holds_is_refused() {
        let writers = [Writer { shadow: None, from: 100, to: 108, copy: false }];
        assert!(holder(&writers, 104, 120).is_err());
    }

    /// Reads are all before writes, between two buffers and within one, and
    /// the buffers are usable in the lists that follow in the same call.
    #[test]
    fn the_card_copies_what_is_recorded() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
        let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: mappings of 64 KiB.
        let (a_bytes, b_bytes) =
            unsafe { (std::slice::from_raw_parts_mut(a_data, 1 << 16), std::slice::from_raw_parts_mut(b_data, 1 << 16)) };
        for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
            (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
        }
        let was = a_bytes.to_vec();
        let own = host.own_list().unwrap();
        // Within `a` (there and back), from `a` to `b`, and a read alone.
        record(
            true,
            &own.list,
            &own.between,
            &[(&a, 33, 0, 100), (&a, 2000, 256, 100), (&a, 5001, 512, 7), (&a, 9, 1024, 4)],
            &[(&a, 2000, 0, 100), (&a, 33, 256, 100), (&b, 77, 512, 7)],
        );
        // A level behind it, of what it wrote.
        record(false, &own.list, &own.between, &[(&b, 77, 2048, 7)], &[(&b, 1077, 2048, 7)]);
        own.list.close();
        // A list behind it that uses the buffers in other ways.
        let next = host.new_list().unwrap();
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: an open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&out, 0, &own.between, 1024, 4);
            next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        // With the debug layer (`VICTORY_D3D12_DEBUG=1`, diagnostics).
        assert_eq!(host.log_messages(), None);
        assert_eq!(a_bytes[2000..2100], was[33..133]);
        assert_eq!(a_bytes[33..133], was[2000..2100]);
        assert_eq!(b_bytes[77..84], was[5001..5008]);
        assert_eq!(b_bytes[1077..1084], was[5001..5008]);
        assert_eq!(b_bytes[4096..4196], was[2000..2100]);
        // SAFETY: a mapping of 64 KiB.
        assert_eq!(unsafe { std::slice::from_raw_parts(out_data, 4) }, &was[9..13]);
        assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
        a_bytes[2000..2100].copy_from_slice(&was[2000..2100]);
        a_bytes[33..133].copy_from_slice(&was[33..133]);
        assert_eq!(a_bytes, &was[..]);
        // As the landing does: its next use records anew.
        POOL.lock().unwrap().push(own);
        let own = host.own_list().unwrap();
        own.list.close();
    }

    /// The whole way, in a process of its own with the relay on:
    /// `VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 cargo test -p victory-gpu --lib
    /// card_steps -- --ignored --test-threads=1`. A flight's list writes
    /// part of what the next submission's copy reads, the title wrote the
    /// rest; the copy is done on the card behind the flight, and a second
    /// one reads what the first wrote. Title memory ends as on the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 and a process of its own"]
    fn a_copy_behind_a_flight_reads_what_the_flight_wrote() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        // Without it (`TEST_UNWATCHED=1`) the title's bytes cannot be put in
        // under a flight's writes: the flights that declared them are waited
        // for.
        let write_watch = if std::env::var_os("TEST_UNWATCHED").is_some() { 0 } else { 0x20_0000 };
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2, "set VICTORY_RELAY=2 VICTORY_CARD_STEPS=2");
        // Two title buffers: in the first a copy within it, from it into the
        // second, and back.
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | write_watch, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        const HALF: usize = LEN / 2;
        crate::shadow::register(0x1111, start as u64, HALF as u64);
        crate::shadow::register(0x2222, (start + HALF) as u64, HALF as u64);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        let before = DONE[1].load(Ordering::Relaxed);
        let mut lists = Vec::new();
        for round in 0..8usize {
            // The title writes; then a "shader" of a flight writes 300 bytes
            // of what the copy reads, behind some work.
            let seed = |i: usize| (i * 7 + round * 13 + i / 251) as u8;
            for (i, b) in title[4000..6000].iter_mut().enumerate() {
                *b = seed(i);
            }
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x80 | (round * 31 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..24 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list.CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            host.execute_own(&a);
            // With the flight in the air, beside what it writes.
            for (i, b) in title[5300..5400].iter_mut().enumerate() {
                *b = seed(1300 + i) ^ 0x5c;
            }
            // Thousands of runs of bytes of its own.
            for b in title[1_700_000..1_708_000].iter_mut().step_by(2) {
                *b = 1 + round as u8;
            }
            // Into the second buffer, and within the first.
            let b = host.new_list().unwrap();
            b.defer_copy((start + HALF + 100) as *mut u8, (start + 4001) as *const u8, 1500);
            b.defer_copy((start + 900_001) as *mut u8, (start + 4400) as *const u8, 777);
            b.defer_copy((start + HALF + 10_000) as *mut u8, (start + 1_700_000) as *const u8, 8000);
            // What depends on them: a copy of the first copy, upload memory
            // filled from that, and the first one's bytes copied over.
            b.defer_copy((start + 1_500_000) as *mut u8, (start + HALF + 600) as *const u8, 700);
            let (staging, staged) = b.upload(host, 4096).unwrap();
            b.defer_fill_buffer(&staging, staged, (start + 1_500_100) as *const u8, 500);
            b.defer_copy((start + HALF + 300) as *mut u8, (start + 8000) as *const u8, 64);
            b.close();
            host.execute_own(&b);
            // What the first wrote, read by the next submission.
            let c = host.new_list().unwrap();
            c.defer_copy((start + 1_200_000) as *mut u8, (start + HALF + 100) as *const u8, 1500);
            c.close();
            let number = host.execute_own(&c);
            settle_now(WHY_SYNC);
            assert!(FINISHED.load(Ordering::Acquire) >= number);
            let wanted: Vec<u8> = (0..2000)
                .map(|i| match i {
                    500..800 => 0x80 | (round * 31 + i - 500) as u8,
                    1300..1400 => seed(i) ^ 0x5c,
                    _ => seed(i),
                })
                .collect();
            assert!(title[4000..6000] == wanted[..], "what the flight wrote, round {round}");
            // (The copy over the first one's bytes came last.)
            let mut over = wanted[1..1501].to_vec();
            over[200..264].fill(0);
            assert!(title[HALF + 100..HALF + 1600] == over[..], "the copy to the other buffer, round {round}");
            assert!(title[1_500_000..1_500_700] == wanted[501..1201], "the copy behind a copy, round {round}");
            // SAFETY: the mapping, which the flight wrote and has landed.
            let staged = unsafe { std::slice::from_raw_parts(staged, 500) };
            assert!(staged == &wanted[601..1101], "the fill behind it, round {round}");
            assert!(title[900_001..900_778] == wanted[400..1177], "the copy within the buffer, round {round}");
            assert!(title[1_200_000..1_201_500] == over[..], "the copy of the copy, round {round}");
            assert!(title[HALF..HALF + 100].iter().all(|&x| x == 0));
            assert!(title[HALF + 1600..HALF + 10_000].iter().all(|&x| x == 0));
            assert!(title[HALF + 18_000..].iter().all(|&x| x == 0));
            let runs = &title[HALF + 10_000..HALF + 18_000];
            assert!(runs.chunks(2).all(|b| b == [1 + round as u8, 0]), "the runs, round {round}");
            a.keep(&upload);
            lists.extend([a, b, c]);
        }
        assert_eq!(host.log_messages(), None);
        let done = DONE[1].load(Ordering::Relaxed) - before;
        eprintln!("{done} of 48 copies were done on the card, {} submissions waited", DONE[3].load(Ordering::Relaxed));
        eprintln!("settles for title memory under shader writes: {}", LATE_STATS[WHY_STALE].load(Ordering::Relaxed));
        assert!(done >= 20, "only {done} copies were done on the card");
    }

    #[test]
    fn mapped_cache_merges_and_invalidates_on_epoch_change() {
        let mut cache = MappedCache::default();
        cache.insert_region(0x10000, 0x20000);
        cache.insert_region(0x30000, 0x40000);
        cache.insert_region(0x20000, 0x30000); // bridges both spans
        assert_eq!(cache.regions, vec![(0x10000, 0x40000)]);
        assert!(cache.covers(0x12000, 0x3F000));
        assert!(!cache.covers(0x0F000, 0x20000));
        assert!(!cache.covers(0x30000, 0x41000));
        assert_eq!(cache.find_end(0x15000), Some(0x40000));
        assert_eq!(cache.find_end(0x40000), None);

        // Unrelated texture remap outside cached buffer heap leaves cache intact!
        cache.invalidate_range(0x80000, 0x20000);
        assert_eq!(cache.regions, vec![(0x10000, 0x40000)]);

        // Punching a hole splits the span cleanly.
        cache.invalidate_range(0x20000, 0x10000);
        assert_eq!(cache.regions, vec![(0x10000, 0x20000), (0x30000, 0x40000)]);
        assert!(cache.covers(0x10000, 0x20000));
        assert!(!cache.covers(0x20000, 0x21000));
        assert!(cache.covers(0x30000, 0x40000));

        // Whole-allocation free (`len == 0`) drops only the containing span.
        cache.pages.insert(0x123, ());
        cache.invalidate_range(0x15000, 0);
        assert_eq!(cache.regions, vec![(0x30000, 0x40000)]);
        assert!(cache.pages.is_empty());
    }

    #[test]
    fn fill_to_buffer_at_nonzero_offset_records_and_executes() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();
        let Some((src, src_ptr)) = host.shared_buffer(4096) else {
            return;
        };
        let Some((dst, dst_ptr)) = host.shared_buffer(4096) else {
            return;
        };
        let Some(between) = host.uav_buffer(4096) else {
            return;
        };
        let list = host.new_list().expect("a list");
        // SAFETY: persistently mapped shared buffers owned by this test.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0, 4096);
            std::ptr::write_bytes(dst_ptr, 0, 4096);
            for i in 0..128u8 {
                src_ptr.add(i as usize).write_volatile(i.wrapping_mul(3).wrapping_add(1));
            }
        }
        const DST_OFF: u64 = 512;
        record(
            true,
            &list,
            &between,
            &[(&src, 0, 0, 128)],
            &[(&dst, DST_OFF, 0, 128)],
        );
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None, "debug layer must be silent for FillTo::Buffer at offset");
        // SAFETY: GPU execution finished in host.execute(); shared memory is readable.
        unsafe {
            let before = std::slice::from_raw_parts(dst_ptr, DST_OFF as usize);
            let copied = std::slice::from_raw_parts(dst_ptr.add(DST_OFF as usize), 128);
            assert!(before.iter().all(|&b| b == 0), "bytes before offset untouched");
            for (i, &b) in copied.iter().enumerate() {
                assert_eq!(b, (i as u8).wrapping_mul(3).wrapping_add(1));
            }
        }
    }

    #[test]
    fn gather_fills_job_packing_splits_and_batches_cleanly() {
        // Byte-unaligned small spans + large span split on 4-byte `dst` boundary.
        let reads = vec![
            (10usize, 1u64, 3u64, 20_000u64),
            (10, 65_535, 24_000, 1),
            (20, 33, 24_256, 7),
        ];
        let batches = pack_gather_jobs(&reads, GATHER_SOURCES, GATHER_CHUNK).unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].0, vec![10, 20]);
        let jobs = &batches[0].1;
        // 20_000 bytes at dst=3 with 16 KiB chunk: first chunk ends at (3+16384)&~3 = 16384 -> len = 16381!
        assert_eq!(jobs[0], [0, 1, 3, 16_381]);
        assert_eq!(jobs[1], [0, 16_382, 16_384, 3_619]);
        assert_eq!(jobs[2], [0, 65_535, 24_000, 1]);
        assert_eq!(jobs[3], [1, 33, 24_256, 7]);

        // More than `GATHER_SOURCES` unique sources spill cleanly into a second batch.
        let many: Vec<(usize, u64, u64, u64)> = (0..10).map(|i| (100 + i, i as u64, (i as u64) * 256, 16)).collect();
        let batches = pack_gather_jobs(&many, GATHER_SOURCES, GATHER_CHUNK).unwrap();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].0.len(), 8);
        assert_eq!(batches[1].0.len(), 2);

        // Offsets exceeding `u32::MAX` reject cleanly (triggering legacy CopyBufferRegion fallback).
        assert!(pack_gather_jobs(&[(1, u64::from(u32::MAX), 0, 4)], GATHER_SOURCES, GATHER_CHUNK).is_none());
    }

    #[test]
    fn gather_fills_gpu_handles_unaligned_small_and_edge_spans() {
        let Some(host) = crate::host::host() else {
            return;
        };
        assert!(gather_pass(host).is_some(), "GATHER_FILLS_HLSL must compile cleanly with FXC cs_5_1");
        let _ = host.log_messages();
        const SZ: u64 = 1 << 16;
        let (src_a, ptr_a) = host.shared_buffer(SZ).unwrap();
        let (src_b, ptr_b) = host.shared_buffer(SZ).unwrap();
        let (init, ptr_init) = host.shared_buffer(SZ).unwrap();
        let (out, ptr_out) = host.shared_buffer(SZ).unwrap();
        let between = host.uav_buffer(SZ).unwrap();
        let mut expected = vec![0xAAu8; SZ as usize];
        // SAFETY: persistently mapped shared buffers of `SZ` bytes.
        let (bytes_a, bytes_b) = unsafe {
            let a = std::slice::from_raw_parts_mut(ptr_a, SZ as usize);
            let b = std::slice::from_raw_parts_mut(ptr_b, SZ as usize);
            let ini = std::slice::from_raw_parts_mut(ptr_init, SZ as usize);
            for i in 0..SZ as usize {
                a[i] = ((i.wrapping_mul(37)) ^ (i >> 5) ^ 0x5A) as u8;
                b[i] = ((i.wrapping_mul(53)) ^ (i >> 7) ^ 0xC3) as u8;
                ini[i] = 0xAA;
            }
            (a.to_vec(), b.to_vec())
        };
        // Pre-fill `between` with 0xAA sentinel bytes so untouched bytes are verified.
        let prep = host.new_list().unwrap();
        // SAFETY: open list, live buffers of size SZ.
        unsafe { prep.list.CopyBufferRegion(&between, 0, &init, 0, SZ) };
        prep.close();
        host.execute(&[&prep]);

        // Mix of unaligned src/dst, 1/2/3/5/7/13-byte spans, adjacent spans sharing one
        // 4-byte dword ([1..3) and [3..6)), exact final byte of a 64 KiB buffer (65535),
        // and a >16 KiB multi-chunk span.
        let cases: &[(&ID3D12Resource, &[u8], u64, u64, u64)] = &[
            (&src_a, &bytes_a, 1, 1, 2),          // dst [1..3) — partial head dword
            (&src_b, &bytes_b, 3, 3, 3),          // dst [3..6) — shares dword 0 with previous!
            (&src_a, &bytes_a, 65_535, 17, 1),    // exact final byte of src_a (no OOB load!)
            (&src_b, &bytes_b, 65_533, 256, 3),   // exact final 3 bytes of src_b
            (&src_a, &bytes_a, 33, 512, 100),     // unaligned src, aligned dst
            (&src_b, &bytes_b, 5001, 768, 7),     // unaligned src, 7-byte tail
            (&src_a, &bytes_a, 11, 1025, 13),     // unaligned src + unaligned dst + odd len
            (&src_b, &bytes_b, 7, 2051, 20_000),  // >16 KiB multi-chunk split at unaligned dst
            (&src_a, &bytes_a, 4096, 32_768, 5),  // aligned src, 5-byte len
        ];
        let reads: Vec<(&ID3D12Resource, u64, u64, u64)> = cases
            .iter()
            .map(|&(buf, _, src_off, dst_off, len)| (buf, src_off, dst_off, len))
            .collect();
        for &(_, src_slice, src_off, dst_off, len) in cases {
            expected[dst_off as usize..(dst_off + len) as usize]
                .copy_from_slice(&src_slice[src_off as usize..(src_off + len) as usize]);
        }

        let gather_list = host.new_list().unwrap();
        record(true, &gather_list, &between, &reads, &[]);
        gather_list.close();
        let readback = host.new_list().unwrap();
        // SAFETY: open list, live buffers; `between` left in COPY_SOURCE|CBV.
        unsafe { readback.list.CopyBufferRegion(&out, 0, &between, 0, SZ) };
        readback.close();
        host.execute(&[&gather_list, &readback]);
        assert_eq!(host.log_messages(), None, "D3D12 debug layer must be silent for GATHER_FILLS");

        // SAFETY: GPU execution finished in `host.execute`.
        let got = unsafe { std::slice::from_raw_parts(ptr_out, SZ as usize) };
        assert_eq!(got, &expected[..], "GATHER_FILLS must reproduce all unaligned/small/edge spans and preserve sentinels");
    }
}
