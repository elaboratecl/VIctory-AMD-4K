//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    /// Bitmask of static descriptor slots `< 64` referenced by `by_descriptor`.
    used_mask: u64,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                used_mask: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            let desc_idx = u.table_offset_dwords / 8;
            if desc_idx < 64 {
                group.used_mask |= 1u64 << desc_idx;
            }
            group
                .by_descriptor
                .push((desc_idx, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions whose arguments or count lie in title memory
/// the card reads in place (renderer port 1, `VICTORY_PORT_CONSTANTS=1`) are
/// clamped alone right before they run (`VICTORY_PORT_CONSTANTS_ORDER`, on by
/// default; `0`: in batches/windows as before). Fixes tree/palm pop-out and
/// lamp-lit room brightness swings (avatarmanz 7ab13ed).
fn in_place_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_CONSTANTS_ORDER").is_none_or(|v| v != "0"))
}

/// With [`in_place_order`]: clamp in-place indirect executions alone (default
/// `1`; `0`: share a batch opened after the last buffer-writing shader).
fn in_place_alone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_CONSTANTS_ORDER_ALONE").is_none_or(|v| v != "0"))
}

static IN_PLACE_INDIRECT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_PLACE_RANGES: std::sync::Mutex<std::collections::BTreeMap<u64, [u64; 3]>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn in_place_indirect(arguments: u64, kind: u32) {
    IN_PLACE_INDIRECT[0].fetch_add(1, Ordering::Relaxed);
    IN_PLACE_INDIRECT[1].fetch_add(u64::from(in_place_order()), Ordering::Relaxed);
    let slot = match kind {
        2 => 1,
        10 => 2,
        _ => 0,
    };
    let mut ranges = IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    ranges.entry(arguments >> 20).or_default()[slot] += 1;
}

pub(crate) fn in_place_indirect_line(frames: f64) {
    let [all, alone] = [0, 1].map(|i| IN_PLACE_INDIRECT[i].swap(0, Ordering::Relaxed));
    if all == 0 {
        return;
    }
    let ranges = std::mem::take(&mut *IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner()));
    let mut by: Vec<(u64, [u64; 3])> = ranges.into_iter().collect();
    by.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
    let top: Vec<String> = by
        .iter()
        .take(6)
        .map(|(mb, n)| {
            format!(
                "{:#x}+1MiB: {:.0} draws {:.0} dispatches {:.0} mesh",
                mb << 20,
                n[0] as f64 / frames,
                n[1] as f64 / frames,
                n[2] as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "renderer port 1: indirect executions with arguments or count in place per frame: {:.0}, of them {:.0} clamped after every shader write before them (VICTORY_PORT_CONSTANTS_ORDER); from {} ranges of 1 MiB, the busiest: {}",
        all as f64 / frames,
        alone as f64 / frames,
        by.len(),
        top.join("; ")
    );
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The dynamic slots the list holds: title heap, host heap id, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// `list.epoch()` at which `self.targets` were all confirmed in `RENDER_TARGET`.
    targets_ready_epoch: u64,
    /// `(depth_resource, state, list.epoch())` last confirmed on `self.depth`.
    depth_ready: (usize, u32, u64),
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// True after a global `UAV_BARRIER(NULL)` with no intervening GPU work
    /// (draws, dispatches, copies, or clears) in this list; false on reset.
    uav_clean: bool,
    /// Union of `[sync_before, sync_after, access_before, access_after]` already
    /// flushed by scoped Enhanced Global Barriers since the last GPU work.
    uav_scoped: [u32; 4],
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// Per-list bump sub-allocator chunk carved from `HostHeap::dynamic` in
    /// 256-slot blocks: `(title_heap_ptr, host_id, next_slot, remaining)`.
    dyn_chunk: (usize, u64, u32, u32),
    /// Per-list 1024-entry direct-mapped cache for non-UAV `table_entry` calls:
    /// `(gen, handle, rec_key, list_epoch, tested_depth, kind, depth_hit)`.
    direct_ready: Option<Box<[(u64, u64, u64, u64, usize, u8, bool); 1024]>>,
    direct_ready_gen: u64,
    /// Per-pipeline-type cached `Set*Root32BitConstants` slots (`(param+1, dwords, values)`),
    /// cleared whenever `host_roots[c]` changes.
    host_root_ud: [[(u8, u8, [u32; 32]); 4]; 2],
    /// Per-pipeline-type cached root parameter bindings (`(kind, val)` for `param < 16`:
    /// `1=SRV, 2=CBV, 3=UAV, 4=Table`), cleared whenever `host_roots[c]` changes.
    host_root_val: [[(u8, u64); 16]; 2],
    /// Cached `heap_buffers(list)` result for `(list_ptr, title_heap_ptr) -> strides_gpu`,
    /// avoiding per-draw `list.first_use` mutex lock on `SLOT_STRIDES`.
    heap_strides_ready: (usize, usize, u64),
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, id, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
    }
}

impl State {
    /// Allocates `n` consecutive dynamic descriptor slots from this list's
    /// local 256-slot bump chunk, refilling from `HostHeap::dynamic` only once
    /// per chunk (cuts global `HostHeap::next` mutex traffic by ~96%).
    #[inline]
    fn alloc_dynamic(
        &mut self,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        n: u32,
    ) -> Option<u32> {
        let heap_ptr = std::ptr::from_ref(heap) as usize;
        let host_id = host.id();
        if self.dyn_chunk.0 == heap_ptr && self.dyn_chunk.1 == host_id && self.dyn_chunk.3 >= n {
            let first = self.dyn_chunk.2;
            self.dyn_chunk.2 += n;
            self.dyn_chunk.3 -= n;
            return Some(first);
        }
        const CHUNK: u32 = 256;
        let (first, got) = if n < CHUNK {
            match host.dynamic(CHUNK) {
                Some(f) => (f, CHUNK),
                None => (host.dynamic(n)?, n),
            }
        } else {
            (host.dynamic(n)?, n)
        };
        self.dynamic.push((heap_ptr, host_id, first, got));
        if got > n {
            self.dyn_chunk = (heap_ptr, host_id, first + n, got - n);
        }
        Some(first)
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
        self.dyn_chunk = (0, 0, 0, 0);
        self.direct_ready_gen = self.direct_ready_gen.wrapping_add(1).max(1);
        self.fresh_tables.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// 1-in-16 sampled `State::bind` sub-phase timers in nanoseconds (extrapolated x16)
/// across all recording threads: `[0: early, 1: t_check_direct, 2: t_hash_hit, 3: t_miss, 4: pso_heaps, 5: roots_ud]`.
static BIND_PHASE_NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Sub-breakdown of `miss` (`BIND_PHASE_NS[3]`, 1-in-64 sampled):
/// `[0: make_listed_step_in, 1: readable_step, 2: null_fast, 3: fallback_view]`.
static MISS_SUB_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Sub-breakdown of `chk` (`BIND_PHASE_NS[1]`, 1-in-64 sampled):
/// `[0: scan_groups, 1: direct_hits, 2: mirror_call, 3: post_mirror_rd]`.
static CHK_SUB_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Exact per-frame direct-entry counters:
/// `[0: cbv_fast_hit, 1: direct_ready_hit, 2: direct_meta_hit, 3: mirror_calls]`.
static CHK_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static MISS_NULL_SLOTS: AtomicU64 = AtomicU64::new(0);
static MISS_FALLBACK_SLOTS: AtomicU64 = AtomicU64::new(0);
static BIND_CALLS: AtomicU64 = AtomicU64::new(0);
static BIND_TABLE_HITS: AtomicU64 = AtomicU64::new(0);
static BIND_TABLE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Logs the per-frame `State::bind` CPU breakdown (summed across recording threads).
pub(crate) fn bind_phase_line(frames: f64) {
    let f = frames.max(1e-9);
    let calls = BIND_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
    let hits = BIND_TABLE_HITS.swap(0, Ordering::Relaxed) as f64 / f;
    let misses = BIND_TABLE_MISSES.swap(0, Ordering::Relaxed) as f64 / f;
    let bp: [f64; 6] = std::array::from_fn(|i| {
        BIND_PHASE_NS[i].swap(0, Ordering::Relaxed) as f64 * 16.0 / 1e6 / f
    });
    let ms: [f64; 4] = std::array::from_fn(|i| {
        MISS_SUB_NS[i].swap(0, Ordering::Relaxed) as f64 * 64.0 / 1e6 / f
    });
    let cs: [f64; 4] = std::array::from_fn(|i| {
        CHK_SUB_NS[i].swap(0, Ordering::Relaxed) as f64 * 64.0 / 1e6 / f
    });
    let cc: [f64; 4] = std::array::from_fn(|i| CHK_COUNTS[i].swap(0, Ordering::Relaxed) as f64 / f);
    let (m_ns, m_cnt) = crate::descriptor::host::take_mirror_stats();
    let m_ms: [f64; 4] = std::array::from_fn(|i| m_ns[i] as f64 * 64.0 / 1e6 / f);
    let m_c: [f64; 3] = std::array::from_fn(|i| m_cnt[i] as f64 / f);
    let lv = crate::descriptor::host::take_list_views_stats();
    let lv_f: [f64; 8] = std::array::from_fn(|i| lv[i] as f64 / f);
    let nulls = MISS_NULL_SLOTS.swap(0, Ordering::Relaxed) as f64 / f;
    let fbs = MISS_FALLBACK_SLOTS.swap(0, Ordering::Relaxed) as f64 / f;
    let sum: f64 = bp.iter().sum();
    if calls > 1.0 {
        tracing::info!(
            "bind phases per frame ({sum:.1} ms CPU-threads, {calls:.0} binds, tables hit={hits:.0} miss={misses:.0}): \
             early={:.1} chk={:.1} hit={:.1} miss={:.1}(lv={:.1} rd={:.1} null={:.1} fb={:.1}) pso={:.1} roots={:.1} | \
             lv hit={:.0} cbv={:.0} tex={:.0} buf={:.0} exact={:.0} null={:.0} fb={:.0} rst(age={:.1} full={:.1} buf={:.1})",
            bp[0], bp[1], bp[2], bp[3], ms[0], ms[1], ms[2], ms[3], bp[4], bp[5],
            lv_f[0], lv_f[1], lv_f[2], lv_f[7], lv_f[6], nulls, fbs, lv_f[3], lv_f[4], lv_f[5]
        );
        tracing::info!(
            "chk detail per frame: scan={:.1} hits={:.1} mir={:.1}(lk={:.1} note={:.1} make={:.1} copy={:.1}) rd={:.1} | \
             cnt cbv_h={:.0} dr_h={:.0} dm_h={:.0} mir={:.0} chg(cbv={:.0} buf={:.0} tex={:.0})",
            cs[0], cs[1], cs[2], m_ms[0], m_ms[1], m_ms[2], m_ms[3], cs[3],
            cc[0], cc[1], cc[2], cc[3], m_c[0], m_c[1], m_c[2]
        );
    }
}

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg(feature = "diagnostics")]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again
/// (`VICTORY_HEAP_ROUND`: 16, 32, or 64; default 16).
const HEAP_ROUND: u64 = 16;

fn heap_round() -> u64 {
    static ROUND: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ROUND.get_or_init(|| match std::env::var("VICTORY_HEAP_ROUND").ok().and_then(|v| v.parse::<u64>().ok()) {
        Some(32) => 32,
        Some(64) => 64,
        _ => HEAP_ROUND,
    })
}

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), stored as a compact sparse-set so `ranges()` and
/// `forget_part()` touch only live buffer slots instead of scanning >1M sparse
/// descriptor heap slots every frame.
struct HeapRanges<T> {
    index: Vec<u32>,
    entries: Vec<(u32, (T, u64, u64))>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self { index: Vec::new(), entries: Vec::new() }
    }
}

/// Whether the heap buffer pass runs once a frame for each view heap a list
/// binds, not once for all of them, and a list holds each heap's table of
/// strides by its own key (`VICTORY_SWEEP_PER_HEAP=1`, from codec-d/cool_fox
/// c64fc9b4; off by default).
fn sweep_per_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PER_HEAP").is_some_and(|v| v == "1"))
}

/// What the heap buffer pass keeps of a view heap, on the heap
/// ([`crate::descriptor::host::HostHeap`]), so that a heap made where one was
/// let go starts afresh (codec-d/cool_fox c64fc9b4).
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
}

/// Bindless `exact -> parent` sync tracking split out of [`BufferSweep`] so
/// recording threads on lists #2..#N never block on `victory-aside` holding
/// `buffer_sweep` for the entire `heap_buffer_pass`.
#[derive(Default)]
pub(crate) struct ExactSync {
    exact_with_parent: Vec<(std::sync::Weak<crate::shadow::Shadow>, std::sync::Weak<crate::shadow::Shadow>)>,
    exact_synced_gen: std::collections::HashMap<usize, u64>,
}

impl<T> HeapRanges<T> {
    fn clear(&mut self) {
        for &(slot, _) in &self.entries {
            if let Some(pos) = self.index.get_mut(slot as usize) {
                *pos = u32::MAX;
            }
        }
        self.entries.clear();
    }

    #[cfg(test)]
    fn get(&self, slot: u32) -> Option<&(T, u64, u64)> {
        let pos = *self.index.get(slot as usize)?;
        (pos != u32::MAX).then(|| &self.entries[pos as usize].1)
    }

    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let idx = slot as usize;
        match range {
            Some(val) => {
                if idx >= self.index.len() {
                    self.index.resize(idx + 1, u32::MAX);
                }
                let pos = self.index[idx];
                if pos != u32::MAX {
                    self.entries[pos as usize].1 = val;
                } else {
                    let new_pos = self.entries.len() as u32;
                    self.entries.push((slot, val));
                    self.index[idx] = new_pos;
                }
            }
            None => {
                if idx >= self.index.len() {
                    return;
                }
                let pos = self.index[idx];
                if pos == u32::MAX {
                    return;
                }
                self.index[idx] = u32::MAX;
                let pos = pos as usize;
                self.entries.swap_remove(pos);
                if let Some(&(moved_slot, _)) = self.entries.get(pos) {
                    self.index[moved_slot as usize] = pos as u32;
                }
            }
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        let mut i = 0;
        while i < self.entries.len() {
            let slot = self.entries[i].0;
            if slot % parts == part {
                self.index[slot as usize] = u32::MAX;
                self.entries.swap_remove(i);
                if let Some(&(moved_slot, _)) = self.entries.get(i) {
                    self.index[moved_slot as usize] = i as u32;
                }
            } else {
                i += 1;
            }
        }
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.entries.iter().map(|(_, v)| v)
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.get(slot).is_none(), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
        ranges.clear();
        assert_eq!(ranges.ranges().count(), 0);
        assert!(ranges.get(0).is_none());
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Where the pass over textures picked by index records its uploads: into
/// a list of the title's, or into lists of the thread that runs it ahead.
pub(crate) enum Into<'a> {
    List(&'a HostList),
    Ahead(&'a mut crate::heap_worker::Batch),
}
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep {
        passes,
        ranges,
        unwatched,
    } = &mut *kept;
    let changed = host.buffer_changes();
    let round = heap_round();
    let all = *passes == 0 || (*passes % round == 0 && !heap_spread());
    let slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others.
        let (part, parts) = ((*passes % round) as u32, round as u32);
        ranges.forget_part(part, parts);
        let mut slots = match parts {
            32 => host.buffer_slots_of::<32>(part),
            64 => host.buffer_slots_of::<64>(part),
            _ => host.buffer_slots_of::<16>(part),
        };
        slots.extend(changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror(index, heap.handle(index)?, true)?;
        // The copy the slot shows (`buffer_copy_quiet`), without falsely
        // bumping `Shadow::used` during background heap sweeps.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy_quiet(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        // (After each piece while the device lives: a cheap query.)
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            let last: Vec<String> = parts[n]
                .iter()
                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
            crate::host::log_removal_context();
        }
        let _ = found[n].set(looked);
    });
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover (1-entry last-copy fast cache
    // skips repeated `ByCopy` lookups across adjacent views of the same heap shadow).
    let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = Default::default();
    let mut views = 0u32;
    let mut last: Option<(usize, std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = None;
    for (shadow, from, to) in ranges.ranges() {
        views += 1;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        match &mut last {
            Some((k, _, lo, hi)) if *k == key => {
                *lo = (*lo).min(*from);
                *hi = (*hi).max(*to);
            }
            _ => {
                if let Some((old_k, old_s, old_lo, old_hi)) = last.replace((key, shadow.clone(), *from, *to)) {
                    let span = spans.entry(old_k).or_insert_with(|| (old_s, old_lo, old_hi));
                    span.1 = span.1.min(old_lo);
                    span.2 = span.2.max(old_hi);
                }
            }
        }
    }
    if let Some((old_k, old_s, old_lo, old_hi)) = last {
        let span = spans.entry(old_k).or_insert_with(|| (old_s, old_lo, old_hi));
        span.1 = span.1.min(old_lo);
        span.2 = span.2.max(old_hi);
    }
    let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(spans.len());
    let mut next_unwatched = std::collections::HashMap::new();
    let mut next_exact_parents = Vec::new();
    let mut next_synced_gen = std::collections::HashMap::new();
    for (shadow, from, to) in spans.values() {
        if !shadow.gpu_written()
            && let Some(parent) = shadow.exact_parent()
        {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            let g = parent.gpu_write_gen();
            if g > 0 {
                next_synced_gen.insert(key, g);
            }
            next_exact_parents.push((std::sync::Arc::downgrade(shadow), std::sync::Arc::downgrade(&parent)));
        }
        if every > 1 && shadow.unwatched() {
            let id = shadow.id();
            if let Some(&(last, low, high)) = unwatched.get(&id)
                && frame >= last && frame - last < every && low <= *from && *to <= high
            {
                next_unwatched.insert(id, (last, low, high));
                continue;
            }
            next_unwatched.insert(id, (frame, *from, *to));
        }
        found.push((shadow.clone(), *from, (*to).min(*from + shadow.left(*from))));
    }
    *unwatched = next_unwatched;
    drop(kept);
    {
        let has_any = !next_exact_parents.is_empty();
        let mut sync = host.exact_sync.lock().unwrap_or_else(|e| e.into_inner());
        sync.exact_with_parent = next_exact_parents;
        sync.exact_synced_gen = next_synced_gen;
        host.exact_sync_any.store(has_any, Ordering::Release);
    }
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies = spans.len(),
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        let direct_ready = self.direct_ready.take();
        let next_gen = self.direct_ready_gen.wrapping_add(1).max(1);
        *self = State::default();
        self.pipeline = pipeline as usize;
        self.direct_ready = direct_ready;
        self.direct_ready_gen = next_gen;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list; pure IA state does not require flushing held barriers.
        unsafe {
            list.list
                .raw()
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        self.heap_strides_ready = (0, 0, 0);
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets_ready_epoch = 0;
        self.depth_ready = (0, 0, 0);
        self.targets.clear();
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref() == Some(&now)
        {
            return;
        }
        self.host_targets = Some(now);
        let rtvs: Vec<_> = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.raw().OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        self.targets_ready_epoch = 0;
        self.depth_ready = (0, 0, 0);
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    /// Restores only the command-list state that a mid-list `pass_plane`
    /// (`record_plane_pass`) clobbers: descriptor heaps, root signatures,
    /// pipeline, topology, render targets, viewports and scissors.
    fn restore_after_plane_pass(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        self.targets_ready_epoch = 0;
        self.depth_ready = (0, 0, 0);
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
    }

    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if self.depth != 0 {
            // Flush any pending depth-plane twin copy before `bind` sets host
            // heaps/root/PSO so a mid-list `pass_plane` never clobbers them.
            list.twin_use(self.depth as This, false, false);
        }
        if !self.bind(list, p, false) {
            return false;
        }
        // Pure IA state (`IASetVertexBuffers`/`IASetIndexBuffer`) via `raw()`
        // keeps held barriers coalescing until the actual draw flushes them.
        let l = list.list.raw();
        // Vertex buffers the input layout reads (skipped completely for mesh
        // pipelines where `p.slots == 0` — avoids 768 B stack zero + 32 iters).
        if p.slots != 0 {
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            let mut bits = p.slots;
            while bits != 0 {
                let slot = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                count = slot + 1;
                let v = self.vertex[slot];
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                    StrideInBytes: v.stride,
                };
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0 {
                    l.IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        if !self.targets.is_empty() {
            let ep = list.epoch();
            if self.targets_ready_epoch != ep {
                for &t in &self.targets {
                    crate::list::ensure_state(list, t as This, RENDER_TARGET);
                }
                self.targets_ready_epoch = list.epoch();
            }
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            if list.take_plane_clobbered() {
                self.restore_after_plane_pass(list);
                if !self.bind(list, p, false) {
                    return false;
                }
            }
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            let ep = list.epoch();
            if self.depth_ready != (self.depth, state, ep) {
                crate::list::ensure_state(list, self.depth as This, state);
                self.depth_ready = (self.depth, state, list.epoch());
            }
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let exp_draws = crate::livecfg::get_u64(crate::livecfg::Key::ExpSkipDraws).unwrap_or(0);
        if exp_draws == 1 {
            return false;
        }
        let bind_idx = BIND_CALLS.fetch_add(1, Ordering::Relaxed);
        let sample = (bind_idx & 15) == 0;
        let sample_sub = (bind_idx & 63) == 1;
        let mut bt = sample.then(std::time::Instant::now);
        // Pure state-setting calls (`SetDescriptorHeaps`, `Set*Root*`, `SetPipelineState`)
        // do not read or write GPU memory; calling via `list.list.raw()` avoids ~48k
        // redundant `Rec::deref()` checks/frame and keeps held barriers coalescing until
        // the actual `Draw*`/`Dispatch*`/`ExecuteIndirect` flushes them.
        let l = list.list.raw();
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if let Some(t0) = bt.as_mut() {
            BIND_PHASE_NS[0].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            *t0 = std::time::Instant::now();
        }
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`). Set before `tables` so depth-read
        // transitions and mid-list `pass_plane` flushes complete BEFORE we bind
        // host descriptor heaps, root signatures, pipeline state and root args.
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        // With `VICTORY_TABLE_STAGES=1` (fxceless 5d659e0): stages of one draw
        // share fresh descriptor tables they both need instead of allocating
        // two separate dynamic ranges when their read depths differ.
        let spans: &[(u8, u32, u32)] = if table_stages() { &p.stage_spans } else { &[] };
        let mut staged: Few<(u64, u32), 8> = Few::default();
        let mut stage_tables_inline: [Option<Few<(u8, u32), 16>>; 6] = [const { None }; 6];
        let mut stage_tables_overflow: Vec<Few<(u8, u32), 16>> = Vec::new();
        let mut stage_translated: [Option<&crate::pipeline::Translated>; 6] = [None; 6];
        // Reuse this thread's persistent DescriptorCopyBatch across draws so
        // descriptor copies flush in 256-slot batches (or on `HostList::close`).
        let ok = crate::descriptor::host::with_thread_copy_batch(|copy_batch| {
            for (idx, stage) in p.stages.iter().enumerate() {
                let t = stage.translated();
                if let Some(slot) = stage_translated.get_mut(idx) {
                    *slot = Some(t);
                }
                STORES.set(t.stores);
                if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                    crate::picked::runs_in(list);
                }
                let made = self.tables(list, &t.tables, compute, spans, &mut staged, copy_batch, sample, sample_sub);
                STORES.set(true);
                if made.iter().any(|m| m.1 == u32::MAX) {
                    once!("a draw whose descriptor table found no free slots is dropped");
                    #[cfg(feature = "diagnostics")]
                    crate::pipeline::note_why(format!("no free dynamic slots for a table of {}", p.name));
                    return false;
                }
                if stage.shader.ambient.is_some() {
                    self.ambient_tables.clear();
                    self.ambient_tables.extend(made.iter().copied());
                }
                if let Some(slot) = stage_tables_inline.get_mut(idx) {
                    *slot = Some(made);
                } else {
                    stage_tables_overflow.push(made);
                }
            }
            true
        });
        if !ok {
            return false;
        }
        if list.take_plane_clobbered() {
            self.restore_after_plane_pass(list);
        }
        if let Some(t0) = bt.as_mut() {
            *t0 = std::time::Instant::now();
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // (`VICTORY_FALLBACK_HEAPS=1`, codec-d/cool_fox 641835a4: a host
        // heap of one slot for one the title did not set; else only those it
        // set, as before.)
        let fallback = crate::host::fallback_heaps();
        if (fallback && !self.host_heaps_set) || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if fallback && view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if fallback && sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut heap_n = 0usize;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[heap_n] = Some(h);
                heap_n += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[heap_n] = Some(h);
                heap_n += 1;
            }
            if heap_n > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..heap_n]) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
        }
        let root = p.root.as_raw() as usize;
        let root_c = usize::from(compute);
        if self.host_roots[root_c] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[root_c] = root;
            self.host_root_ud[root_c] = [(0, 0, [0; 32]); 4];
            self.host_root_val[root_c] = [(0, 0); 16];
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        if let Some(t0) = bt.as_mut() {
            BIND_PHASE_NS[4].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            *t0 = std::time::Instant::now();
        }
        let pipeline_quarantined = crate::pipeline::builder_quarantined(self.pipeline as This);
        let pipeline_is_builder = crate::pipeline::is_builder(self.pipeline as This);
        for (idx, stage) in p.stages.iter().enumerate() {
            let made = if idx < stage_tables_inline.len() {
                stage_tables_inline[idx].as_ref().unwrap()
            } else {
                &stage_tables_overflow[idx - stage_tables_inline.len()]
            };
            let t = stage_translated
                .get(idx)
                .and_then(|t| *t)
                .unwrap_or_else(|| stage.translated());
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip()) && !pipeline_quarantined;
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if pipeline_is_builder || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = if u.root == RootType::Table {
                        made.iter().find(|m| m.0 == u.slot)
                    } else {
                        None
                    };
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                let mut skip_ud = false;
                if param < 255 && dwords <= 32 {
                    let tag = (param + 1) as u8;
                    let len = dwords as usize;
                    let cache = &mut self.host_root_ud[root_c];
                    if let Some(entry) = cache.iter_mut().find(|e| e.0 == tag) {
                        if entry.1 as usize == len && entry.2[..len] == values[..len] {
                            skip_ud = true;
                        } else {
                            entry.1 = len as u8;
                            entry.2[..len].copy_from_slice(&values[..len]);
                        }
                    } else if let Some(entry) = cache.iter_mut().find(|e| e.0 == 0) {
                        entry.0 = tag;
                        entry.1 = len as u8;
                        entry.2[..len].copy_from_slice(&values[..len]);
                    }
                }
                if !skip_ud {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                }
            }
            let has_view_bias = !stage.root_srvs.is_empty()
                && t.host
                    .user_data
                    .iter()
                    .any(|u| u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS));
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            let hit = (param as usize) < 16
                                && self.host_root_val[root_c][param as usize] == (1, m.directory);
                            if !hit {
                                if (param as usize) < 16 {
                                    self.host_root_val[root_c][param as usize] = (1, m.directory);
                                }
                                // SAFETY: an open list; the directory lives as
                                // long as the process and the list holds it.
                                unsafe {
                                    if compute {
                                        l.SetComputeRootShaderResourceView(param, m.directory);
                                    } else {
                                        l.SetGraphicsRootShaderResourceView(param, m.directory);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            Some(gpu) => {
                                let hit = (param as usize) < 16
                                    && self.host_root_val[root_c][param as usize] == (1, gpu);
                                if !hit {
                                    if (param as usize) < 16 {
                                        self.host_root_val[root_c][param as usize] = (1, gpu);
                                    }
                                    // SAFETY: an open list; the table lives as long
                                    // as the heap the list holds.
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && has_view_bias
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    let kind = if srv { 1 } else { 2 };
                    let hit = (param as usize) < 16
                        && self.host_root_val[root_c][param as usize] == (kind, gpu);
                    if !hit {
                        if (param as usize) < 16 {
                            self.host_root_val[root_c][param as usize] = (kind, gpu);
                        }
                        // SAFETY: an open list; the address is in live memory.
                        unsafe {
                            match (compute, srv) {
                                (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                                (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                                (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                                (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                            }
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        let hit = (param as usize) < 16
                            && self.host_root_val[root_c][param as usize] == (3, m.faults);
                        if !hit {
                            if (param as usize) < 16 {
                                self.host_root_val[root_c][param as usize] = (3, m.faults);
                            }
                            // SAFETY: an open list; the buffer lives as long as
                            // the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootUnorderedAccessView(param, m.faults);
                                } else {
                                    l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                                }
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        if let Some(t0) = bt {
            BIND_PHASE_NS[5].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if exp_draws == 2 {
            return false;
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            if !s.allow_uav() {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, self.pipeline);
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let gpu = s.gpu(a) & !15;
            let root_c = usize::from(compute);
            let hit = (param as usize) < 16 && self.host_root_val[root_c][param as usize] == (3, gpu);
            if !hit {
                if (param as usize) < 16 {
                    self.host_root_val[root_c][param as usize] = (3, gpu);
                }
                // SAFETY: an open list; the address is in a live buffer.
                unsafe {
                    if compute {
                        list.list.raw().SetComputeRootUnorderedAccessView(param, gpu);
                    } else {
                        list.list.raw().SetGraphicsRootUnorderedAccessView(param, gpu);
                    }
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(heap, host, 1) else {
                    return false;
                };
                if let Some((a, s)) = &shadow {
                    let offset = s.offset(*a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        let root_c = usize::from(compute);
        let hit = (param as usize) < 16 && self.host_root_val[root_c][param as usize] == (4, handle.ptr);
        if !hit {
            if (param as usize) < 16 {
                self.host_root_val[root_c][param as usize] = (4, handle.ptr);
            }
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.raw().SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.raw().SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let index = if let Some((index, shadow)) = self.root_srv_slots.get(&key) {
            if let (Some(a), Some(s)) = (address, shadow.as_ref()) {
                s.refresh(list, a, s.left(a));
            }
            *index
        } else {
            let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
            let Some(index) = self.alloc_dynamic(heap, host, 1) else {
                return false;
            };
            self.root_srv_slots
                .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
            match &shadow {
                Some((a, s)) => {
                    let offset = s.offset(*a);
                    if biased {
                        // From the 16 bytes below; the shader adds the
                        // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                        let bias = offset & 15;
                        host.raw_at_for(list, index, &s.buffer, offset - bias, s.left(*a) + bias);
                    } else if offset.is_multiple_of(16) {
                        host.raw_at_for(list, index, &s.buffer, offset, s.left(*a));
                    } else {
                        // Raw views start on 16 bytes; one from the
                        // aligned start would shift every read.
                        once!(
                            address = format_args!("{a:#x}"),
                            "a root SRV not on 16 bytes reads zeros"
                        );
                        host.null_raw_at_for(list, index);
                    }
                    // As for root descriptors (`root_view`): all that is left of the
                    // buffer is brought up to date. The first 1 MiB only left what lay
                    // past it stale (most mesh vertex streams reach further).
                    s.refresh(list, *a, s.left(*a));
                }
                None => host.null_raw_at_for(list, index),
            }
            index
        };
        let handle = host.gpu_handle(index);
        let root_c = usize::from(compute);
        let hit = (param as usize) < 16 && self.host_root_val[root_c][param as usize] == (4, handle.ptr);
        if !hit {
            if (param as usize) < 16 {
                self.host_root_val[root_c][param as usize] = (4, handle.ptr);
            }
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.raw().SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.raw().SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let list_ptr = std::ptr::from_ref(list) as usize;
        let view_heap = self.heaps[0];
        if view_heap != 0
            && self.heap_strides_ready.0 == list_ptr
            && self.heap_strides_ready.1 == view_heap
            && self.heap_strides_ready.2 != 0
        {
            return Some(self.heap_strides_ready.2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        // (`VICTORY_SWEEP_PER_HEAP=1`, codec-d/cool_fox c64fc9b4: one per
        // heap's table of strides, whose GPU address is aligned; tagged so it
        // is not a title resource's.)
        const ONCE: usize = usize::MAX - 0x5e;
        let per_heap = sweep_per_heap();
        if !list.first_use(if per_heap { gpu as usize | 1 } else { ONCE }) {
            if view_heap != 0 {
                self.heap_strides_ready = (list_ptr, view_heap, gpu);
            }
            return Some(gpu);
        }
        if view_heap != 0 {
            self.heap_strides_ready = (list_ptr, view_heap, gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        let last = if per_heap { &host.buffer_frame } else { &FRAME };
        if last.swap(frame, Ordering::Relaxed) == frame {
            // Lists #2..#N in the same frame: if any shader wrote to a parent
            // buffer since the last sync, schedule a GPU `parent -> exact`
            // prelude copy before this list's draws read the bindless `exact` view.
            // Uses `host.exact_sync` (never `host.buffer_sweep`) so recording
            // threads never stall behind `victory-aside`'s 8–27 ms pass.
            if host.exact_sync_any.load(Ordering::Acquire) {
                let mut sync = host.exact_sync.lock().unwrap_or_else(|e| e.into_inner());
                let ExactSync {
                    exact_with_parent,
                    exact_synced_gen,
                } = &mut *sync;
                for (ew, pw) in exact_with_parent.iter() {
                    let (Some(exact), Some(parent)) = (ew.upgrade(), pw.upgrade()) else {
                        continue;
                    };
                    if exact.gpu_written() {
                        continue;
                    }
                    let g = parent.gpu_write_gen();
                    if g == 0 {
                        continue;
                    }
                    let key = std::sync::Arc::as_ptr(&exact) as usize;
                    if exact_synced_gen.get(&key) != Some(&g) && list.defer_exact_sync(&exact, &parent) {
                        exact_synced_gen.insert(key, g);
                    }
                }
            }
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host()
                        .filter(|h| !per_heap || h.strides_gpu() == Some(gpu))
                        .map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                let synced = !shadow.gpu_written()
                    && shadow.exact_parent().is_some_and(|parent| {
                        parent.gpu_written() && list.defer_exact_sync(&shadow, &parent) && {
                            parent.refresh(list, from, to - from);
                            true
                        }
                    });
                if !synced {
                    shadow.refresh(list, from, to - from);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        if !crate::heap_worker::kick(heap) {
            Self::heap_textures(Into::List(list), heap, host);
        }
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }


    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0 && p.is_bake;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        // Fast read-only path: 99.98% of draws are neither the first of the
        // frame nor a bake draw — avoid an unconditional `lock xchg` bounce
        // across all recording cores on every draw call.
        if !bake && FRAME.load(Ordering::Relaxed) == frame {
            return;
        }
        let first = FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        if bake && !first && bake_exact() {
            let (writes, noted) = host.texture_news();
            if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        // What can wait for a later list is the worker's.
        if !bake && crate::heap_worker::kick(heap) {
            return;
        }
        let _pass = crate::heap_worker::on().then(crate::heap_worker::urgent);
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some((budget.0, budget.1, bake)));
        crate::texture::BAKING.set(bake && bake_exact());
        Self::heap_textures(Into::List(list), heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    /// On a thread of its own the pass records into lists of its own, and
    /// the slots show what they upload from then on
    /// (`crate::heap_worker`).
    pub(crate) fn heap_textures(
        mut into: Into<'_>,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                // (`VICTORY_RESIDENCY=1` with 32 GiB of RAM or less: 128 MiB.)
                if crate::residency::limited_host_ram() { base.min(128 << 20) } else { base }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        host.texture_slots_short(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let baking = crate::texture::BAKING.get();
        let on_worker_pass = matches!(into, Into::Ahead(_));
        if !room {
            // Break the circular deadlock where mapped cutscene textures at the
            // head of the queue trip `refused` before older unmapped slots can
            // release `HostHeap::kept` references for `resource::let_go_idle`.
            static LAST_RECLAIM_MS: AtomicU64 = AtomicU64::new(0);
            static RECLAIMED_TOTAL: AtomicU64 = AtomicU64::new(0);
            let now_ms = crate::host::now_ms();
            let prev = LAST_RECLAIM_MS.load(Ordering::Relaxed);
            if now_ms.saturating_sub(prev) >= 200
                && LAST_RECLAIM_MS
                    .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
            {
                let freed = host.reclaim_unmapped_slots(512);
                if freed > 0 {
                    let prev_total = RECLAIMED_TOTAL.fetch_add(freed as u64, Ordering::Relaxed);
                    let total = prev_total + freed as u64;
                    if prev_total == 0 || prev_total / 500 != total / 500 {
                        tracing::info!(
                            reclaimed = freed,
                            total,
                            "unmapped bindless texture slots reclaimed while VRAM full"
                        );
                    }
                }
            }
        }
        let due_cap = if baking {
            1 << 16
        } else if on_worker_pass {
            if room { 2048 } else { 512 }
        } else {
            4096
        };
        let (mut due, census) = host.texture_slots_due_batch(frame, due_cap);
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|slot| slot.index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due_batch(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|slot| !known.contains(&slot.index)));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        // The worker may run two passes in a frame: no shorter than that.
        let took = if matches!(into, Into::Ahead(_)) { took.max(100) } else { took };
        // `VICTORY_TEXTURE_LOOK_MS` caps backoff by real frame time instead of
        // pass count (up to 256 frames = 18-32 s at 8-14 fps; avatarmanz 9386b82).
        let most = match look_ms() {
            Some(ms) => (ms / frame_ms(frame, now)).clamp(1, 256),
            None => (4000 / took).clamp(16, 256),
        };
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let default_ms = *SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        });
        let span = std::time::Duration::from_millis(
            crate::livecfg::get_u64(crate::livecfg::Key::TextureStageMs).unwrap_or(default_ms),
        );
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let default_catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let catchup = crate::livecfg::get_bool(crate::livecfg::Key::TextureCatchup).unwrap_or(default_catchup);
        let (per_frame, span) = if catchup && on_time >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox: the frame's ceiling while
        // the system is short of memory, after the catch-up and early budgets;
        // not for a bake, which samples its textures at once.)
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };
        struct QueueBatch<'a> {
            host: &'a crate::descriptor::host::HostHeap,
            ops: Vec<crate::descriptor::host::TextureOp>,
        }
        impl QueueBatch<'_> {
            fn push(&mut self, op: crate::descriptor::host::TextureOp) {
                self.ops.push(op);
                if self.ops.len() >= 64 {
                    self.flush();
                }
            }
            fn flush(&mut self) {
                if !self.ops.is_empty() {
                    self.host.texture_slots_apply(&self.ops);
                    self.ops.clear();
                }
            }
        }
        impl Drop for QueueBatch<'_> {
            fn drop(&mut self) {
                self.flush();
            }
        }
        let mut qbatch = QueueBatch { host, ops: Vec::with_capacity(64) };
        let began = std::time::Instant::now();
        BAKE_SERVED.store(0, Ordering::Relaxed);
        let mut served = true;
        let mut worker_probes = 0u32;
        let mut worker_uploaded = 0u32;
        for slot in due {
            let index = slot.index;
            let write = slot.write;
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                served = false;
                break;
            }
            let on_worker = matches!(into, Into::Ahead(_));
            if on_worker {
                if crate::heap_worker::make_way() {
                    break;
                }
                // Cap idle unmapped-slot probing on `victory-heap` so it stops
                // burning 17–20 ms/frame on dead slots when nothing is uploading,
                // while never throttling frames that actually stream textures.
                worker_probes += 1;
                if worker_uploaded == 0
                    && (worker_probes >= 1024
                        || (worker_probes >= 256 && worker_probes.is_multiple_of(64) && began.elapsed().as_millis() >= 3))
                {
                    served = false;
                    break;
                }
            }
            // The record the slot has now, and the texture it names held
            // while a thread of ours works on it. (Released meanwhile, or
            // not a texture: nothing to upload.)
            let record = heap.handle(index).and_then(crate::descriptor::view_and_key);
            let _held = match &record {
                Some((View::Shader(object, _), _)) if on_worker => {
                    let held = crate::resource::hold(*object as This);
                    if held.is_none() {
                        qbatch.push(crate::descriptor::host::TextureOp::Done { index, write, again: None });
                        continue;
                    }
                    held
                }
                _ => None,
            };
            let mut again_in = RECHECK_FRAMES[0];
            if let Some((at, len, print, looks, uploaded)) = slot.checked {
                if crate::texture::fingerprint(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => qbatch.push(crate::descriptor::host::TextureOp::Recheck {
                            index,
                            write,
                            due: frame + wait,
                            at: (at, len),
                            print,
                            looks: looks + 1,
                            uploaded,
                        }),
                        None => qbatch.push(crate::descriptor::host::TextureOp::Done { index, write, again: None }),
                    }
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            if let Some((View::Placed(false, resource, desc), _)) = &record {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    qbatch.push(crate::descriptor::host::TextureOp::Later { index, write, frame, most });
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    if mapped <= slot.mapped {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        qbatch.push(crate::descriptor::host::TextureOp::Later { index, write, frame, most });
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            if let Some((View::Shader(object, _), _)) = &record
                && crate::resource::buffer_bytes(*object as This).is_none()
                && !crate::resource::title_fills(*object as This)
            {
                qbatch.push(crate::descriptor::host::TextureOp::Done { index, write, again: None });
                continue;
            }
            if !room {
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        qbatch.push(crate::descriptor::host::TextureOp::Held { index, write, due: frame + most });
                        let max_refused = if on_worker { 256 } else { 1024 };
                        if refused > max_refused {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // (`VICTORY_RESIDENCY=1`: no new host texture or staging while
            // commit is short; after the unmapped slots above were let go.)
            if !crate::residency::admit_texture_pass(required) {
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let shows_other = !on_worker
                && !baking
                && crate::resource::held_only()
                && heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !on_worker
                && !shows_other
                && !baking
                && crate::descriptor::host::show_after()
                && heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            // On the worker the slot shows the view when the upload is in
            // the queue ([`crate::heap_worker::Batch::publish`]).
            let view = if on_worker {
                record.as_ref().map(|(view, _)| view.clone())
            } else {
                heap.handle(index).and_then(|handle| {
                    if shows_other || late { crate::descriptor::view(handle) } else { host.mirror(index, handle, true) }
                })
            };
            let at_once = || {
                if on_worker {
                    if let (Some(handle), Some((_, key))) = (heap.handle(index), &record) {
                        let _ = host.publish(index, handle, *key);
                    }
                } else if late && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    qbatch.push(crate::descriptor::host::TextureOp::Done { index, write, again: None });
                    continue;
                }
            };
            let defer_scope = !baking && (on_worker || late || shows_other);
            if defer_scope {
                crate::resource::DEFER_RESIDENT_SCOPE.set(true);
            }
            let texture = crate::resource::host_resource(resource);
            if defer_scope {
                crate::resource::DEFER_RESIDENT_SCOPE.set(false);
            }
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                qbatch.push(crate::descriptor::host::TextureOp::Done { index, write, again: None });
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && crate::texture::unchanged(resource, first);
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if shows_other && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
                // Its bytes are in, or on the way there in a list before.
                if let Into::List(list) = &into
                    && late
                    && texture.is_some_and(crate::pool::fresh)
                    && !crate::texture::ahead::there(resource)
                {
                    if let Some(handle) = heap.handle(index) {
                        host.texture_slot_show_after(list, index, handle);
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        qbatch.push(crate::descriptor::host::TextureOp::Recheck {
                            index,
                            write,
                            due: frame + again_in,
                            at: (at, len),
                            print,
                            looks: 0,
                            uploaded: frame,
                        });
                    }
                    None => qbatch.push(crate::descriptor::host::TextureOp::Done { index, write, again }),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if !on_worker && late && !tabled && texture.is_some_and(crate::pool::fresh) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let Some(handle) = heap.handle(index) {
                    host.texture_slot_show_ahead(job, index, handle);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            let late = late && ahead.is_none();
            let mut deferred_residency = false;
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                let _ = crate::residency::take_staging_deferred();
                match &mut into {
                    Into::List(list) => readable(list, sampled.kind, view),
                    Into::Ahead(batch) => {
                        let Some(list) = batch.list() else {
                            crate::texture::PICKING.set(None);
                            return;
                        };
                        readable(list, sampled.kind, view);
                        if !crate::residency::upload_refused()
                            && let (Some(handle), Some((_, key))) = (heap.handle(index), &record)
                        {
                            batch.publish(index, handle, *key);
                        }
                    }
                }
                crate::texture::PICKING.set(None);
                deferred_residency = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
            }
            // A staging buffer refused or put off (`crate::residency`) leaves
            // the slot due: marking it served would lose its only retry.
            if ahead.is_none() && deferred_residency {
                served = false;
                break;
            }
            if let Into::List(list) = &into {
                if shows_other && let Some(handle) = heap.handle(index) {
                    host.texture_slot_flip(list, index, handle);
                }
                if late && let Some(handle) = heap.handle(index) {
                    host.texture_slot_show_after(list, index, handle);
                }
                #[cfg(feature = "diagnostics")]
                if crate::book::on()
                    && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
                {
                    use windows::core::Interface;
                    let raw = texture.as_raw() as usize;
                    let asked = crate::host::submissions();
                    list.defer_host(move || {
                        let (started, finished) = crate::host::submissions();
                        crate::book::note(raw, || {
                            format!(
                                "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                                crate::host::now_ms() as f64 / 1e3
                            )
                        });
                    });
                }
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                qbatch.push(crate::descriptor::host::TextureOp::Done { index, write, again });
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            worker_uploaded += 1;
            if let Into::Ahead(batch) = &mut into {
                batch.uploaded(bytes);
            }
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    qbatch.push(crate::descriptor::host::TextureOp::Recheck {
                        index,
                        write,
                        due: frame + again_in,
                        at: (at, len),
                        print,
                        looks: 0,
                        uploaded: frame,
                    });
                }
                None => qbatch.push(crate::descriptor::host::TextureOp::Done { index, write, again }),
            }
        }
        qbatch.flush();
        if baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages and RT-only skinning run
        // only when ray tracing is enabled.
        if crate::pipeline::skips_rt_skin(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("RT-only CSComputeSkinning skipped while BVH builder is off".to_owned());
            return;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        if crate::pipeline::is_idle_without_rays(self.pipeline as This)
            || crate::pipeline::is_live_skipped(self.pipeline as This)
        {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("compute shader skipped without rays / livecfg".to_owned());
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.raw().SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        let _prof = list.prof_span(|| format!("CS:{}", p.name));
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        drop(_prof);
        self.buffers_written();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && (if role == crate::ambient::Role::ScrubHdr {
                crate::ambient::scrub_on()
            } else {
                crate::ambient::on()
            })
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, RADIANCE, REFLECTIONS, Role, ScrubKind, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        if role == Role::ScrubHdr {
            let mut scrubbed = false;
            let mut seen_entries: Vec<(u8, u32)> = Vec::new();
            for u in &t.used {
                if u.kind != ResourceType::Uav || u.root != RootType::Table {
                    continue;
                }
                let key = (u.slot, u.table_offset_dwords);
                if seen_entries.contains(&key) {
                    continue;
                }
                seen_entries.push(key);
                let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(View::Unordered(r, ..)) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                else {
                    continue;
                };
                let Some(host) = crate::resource::host_resource(r as This) else {
                    continue;
                };
                // SAFETY: a live resource.
                let desc = unsafe { host.GetDesc() };
                if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    || desc.DepthOrArraySize != 1
                    || desc.SampleDesc.Count != 1
                {
                    continue;
                }
                let kind = match desc.Format.0 {
                    26 => ScrubKind::Float3,
                    10 | 2 => ScrubKind::Float4,
                    41 | 54 => ScrubKind::Float1,
                    _ => continue,
                };
                let start = match self.ambient_tables.iter().find(|m| m.0 == u.slot) {
                    Some(m) => m.1,
                    None => self.user_value(true, u.slot, RootType::Table, 0),
                };
                let gpu = heap.gpu_handle((start + u.table_offset_dwords * 4) / 32);
                if crate::ambient::scrub_2d(list, kind, gpu, [desc.Width as u32, desc.Height]) {
                    scrubbed = true;
                    static LOGGED: std::sync::Mutex<Vec<(String, u32, u32, i32)>> = std::sync::Mutex::new(Vec::new());
                    if let Ok(mut logged) = LOGGED.lock()
                        && logged.len() < 24
                    {
                        let tag = (p.name.clone(), desc.Width as u32, desc.Height, desc.Format.0);
                        if !logged.contains(&tag) {
                            logged.push(tag);
                            tracing::info!(
                                pipeline = %p.name,
                                slot = u.slot,
                                offset = u.table_offset_dwords,
                                size = ?[desc.Width as u32, desc.Height],
                                format = desc.Format.0,
                                "HDR/TAA/Bloom UAV scrubbed (VICTORY_HDR_SCRUB)"
                            );
                        }
                    }
                }
            }
            return scrubbed;
        }
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let resource = match (kind, crate::descriptor::view(table + u64::from(offset) * 4)?) {
                (ResourceType::Srv, View::Shader(r, _))
                | (ResourceType::Uav, View::Unordered(r, ..)) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
        };
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Reflections => REFLECTIONS,
            Role::ScrubHdr => unreachable!(),
        };
        let Some((of, image)) = entry(ResourceType::Uav, at) else {
            once!(?role, "no stand-in for the indirect light: missing image UAV");
            return false;
        };
        let depth = match role {
            Role::Resolve => {
                let Some((seen, depth)) = entry(ResourceType::Srv, DEPTH) else {
                    once!(?role, "no stand-in for the indirect light: missing depth SRV");
                    return false;
                };
                if (seen.Width, seen.Height) != (of.Width, of.Height) {
                    once!(?role, "no stand-in for the indirect light: depth dimensions differ");
                    return false;
                }
                Some(depth)
            }
            Role::Radiance | Role::Air | Role::Reflections | Role::ScrubHdr => None,
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if matches!(role, Role::Resolve | Role::Reflections) { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
        })
    }

    fn prof_label(&self, tag: &str) -> String {
        match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) => format!("{tag}:{}", p.name),
            None => format!("{tag}:<unknown>"),
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        if crate::pipeline::is_live_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let launch = crate::pipeline::host_pipeline(self.pipeline as This).and_then(|p| p.launch.as_ref());
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list6.as_ref() {
                Some(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    let count = x.min(65_535);
                    let _prof = list.prof_span(|| self.prof_label("MS"));
                    match launch {
                        Some(launch) if crate::launch::now() => {
                            crate::launch::record(list, launch.roots, crate::launch::Launch::Direct(count));
                        }
                        Some(launch) => {
                            if let Some(plain) = launch.plain() {
                                // SAFETY: an open list and a live pipeline of
                                // the same root signature; everything set.
                                unsafe {
                                    list.list.raw().SetPipelineState(plain);
                                    list.list.flush_if_needed();
                                    l6.DispatchMesh(count, 1, 1);
                                }
                                self.host_pipeline = windows::core::Interface::as_raw(plain) as usize;
                                list.keep(plain);
                            }
                        }
                        // SAFETY: an open list with everything set.
                        None => {
                            list.list.flush_if_needed();
                            unsafe { l6.DispatchMesh(count, 1, 1) }
                        }
                    }
                    drop(_prof);
                    self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                None => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn table_entry_in(
        &mut self,
        list: &HostList,
        u: &UsedResource,
        table: u64,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        epoch: &mut u64,
        refresh_gen: u64,
        tested: &mut (usize, bool),
        sample_sub: bool,
        chk_ns: &mut [u64; 4],
    ) {
        let t_entry = sample_sub.then(std::time::Instant::now);
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(index) = heap.index(handle) else {
            return;
        };
        // SAFETY: `handle` lies inside a live title descriptor heap.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let rec_key = (u64::from(words[2]) << 32) | u64::from(words[1]);
        let has_tag = words[0] == crate::descriptor::VIEW_TAG;
        let quick_hit = has_tag && host.quick_matches(index, rec_key);
        // Fast path 1: already-mirrored CBVs need neither `readable` nor `list.epoch()`.
        if u.kind == ResourceType::Cbv && quick_hit {
            CHK_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            host.slot_tabled(index);
            if let Some(t0) = t_entry {
                chk_ns[1] += t0.elapsed().as_nanos() as u64;
            }
            return;
        }
        let cache_ok = has_tag && u.kind != ResourceType::Uav;
        let kind_u8 = match u.kind {
            ResourceType::Cbv => 0u8,
            ResourceType::Srv => 1,
            ResourceType::Uav => 2,
            _ => 3,
        };
        let ready_gen = self.direct_ready_gen.max(1);
        let slot_idx = (((handle >> 5) ^ rec_key.rotate_left(17)) as usize) & 1023;
        if cache_ok && quick_hit {
            if let Some(cache) = self.direct_ready.as_deref() {
                let e = cache[slot_idx];
                if e.0 == ready_gen
                    && e.1 == handle
                    && e.2 == rec_key
                    && e.5 == kind_u8
                    && ((e.4 == usize::MAX && e.3 == refresh_gen)
                        || (e.4 == tested.0 && e.3 == *epoch))
                {
                    CHK_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                    if e.6 {
                        tested.1 = true;
                        TESTED_DEPTH.set((tested.0, true));
                    }
                    if let Some(t0) = t_entry {
                        chk_ns[1] += t0.elapsed().as_nanos() as u64;
                    }
                    return;
                }
            }
            // Fast path 2: `quick` hit missed `direct_ready` (new list or epoch changed);
            // check per-thread `DIRECT_META` to avoid `view_at` + `buffer_copy_with_parent`.
            let buf_gen = crate::shadow::buffers_removed();
            let frame = crate::frame::current();
            if let Some(handled) = direct_meta_run(list, u.kind, buf_gen, frame, rec_key, *tested, host, index) {
                CHK_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                *epoch = list.epoch();
                if cache_ok {
                    let (stamp, depth_key, depth_hit) = match handled {
                        DirectHandled::BufNoParent => (refresh_gen, usize::MAX, false),
                        DirectHandled::BufRedirected => (*epoch, tested.0, false),
                        DirectHandled::Tex(dh) => {
                            if dh {
                                tested.1 = true;
                            }
                            (*epoch, tested.0, dh)
                        }
                        DirectHandled::Const => {
                            if let Some(t0) = t_entry {
                                chk_ns[1] += t0.elapsed().as_nanos() as u64;
                            }
                            return;
                        }
                    };
                    let cache = self
                        .direct_ready
                        .get_or_insert_with(|| Box::new([(0, 0, 0, 0, 0, 0, false); 1024]));
                    cache[slot_idx] = (ready_gen, handle, rec_key, stamp, depth_key, kind_u8, depth_hit);
                }
                if let Some(t0) = t_entry {
                    chk_ns[1] += t0.elapsed().as_nanos() as u64;
                }
                return;
            }
        }
        CHK_COUNTS[3].fetch_add(1, Ordering::Relaxed);
        let t_mir = sample_sub.then(std::time::Instant::now);
        let mirrored = host.mirror_for_draw(index, handle, sample_sub);
        if let Some(t0) = t_mir {
            chk_ns[2] += t0.elapsed().as_nanos() as u64;
        }
        let t_rd = sample_sub.then(std::time::Instant::now);
        if let Some((view, resolved, is_tex)) = mirrored {
            let (stamp, depth_key, depth_hit, meta) = if matches!(view, View::Constant(..)) {
                host.slot_tabled(index);
                if has_tag {
                    direct_meta_insert(crate::shadow::buffers_removed(), crate::frame::current(), rec_key, DirectMeta::Const);
                }
                if let Some(t0) = t_rd {
                    chk_ns[3] += t0.elapsed().as_nanos() as u64;
                }
                return;
            } else if !is_tex {
                let res = resolved.or_else(|| crate::descriptor::host::buffer_copy_with_parent(&view));
                if let Some(ref r) = res {
                    readable_buffer(list, u.kind, r);
                    host.slot_tabled(index);
                    let (st, dk) = if r.1.is_none() {
                        (refresh_gen, usize::MAX)
                    } else {
                        *epoch = list.epoch();
                        (*epoch, tested.0)
                    };
                    (st, dk, false, Some(DirectMeta::Buf(r.clone())))
                } else {
                    TESTED_DEPTH.set((tested.0, false));
                    readable_inner(list, u.kind, &view, false);
                    let hit = TESTED_DEPTH.get().1;
                    tested.1 |= hit;
                    TESTED_DEPTH.set(*tested);
                    *epoch = list.epoch();
                    host.slot_tabled(index);
                    (*epoch, tested.0, hit, Some(DirectMeta::Other(view)))
                }
            } else {
                TESTED_DEPTH.set((tested.0, false));
                readable_inner(list, u.kind, &view, false);
                let hit = TESTED_DEPTH.get().1;
                tested.1 |= hit;
                TESTED_DEPTH.set(*tested);
                *epoch = list.epoch();
                host.texture_slot_tabled(index, true);
                (*epoch, tested.0, hit, Some(DirectMeta::Tex(view)))
            };
            if has_tag && let Some(m) = meta {
                direct_meta_insert(crate::shadow::buffers_removed(), crate::frame::current(), rec_key, m);
            }
            if cache_ok && host.quick_matches(index, rec_key) {
                let cache = self
                    .direct_ready
                    .get_or_insert_with(|| Box::new([(0, 0, 0, 0, 0, 0, false); 1024]));
                cache[slot_idx] = (ready_gen, handle, rec_key, stamp, depth_key, kind_u8, depth_hit);
            }
        }
        if let Some(t0) = t_rd {
            chk_ns[3] += t0.elapsed().as_nanos() as u64;
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        spans: &[(u8, u32, u32)],
        staged: &mut Few<(u64, u32), 8>,
        copy_batch: &mut crate::descriptor::host::DescriptorCopyBatch,
        sample: bool,
        sample_sub: bool,
    ) -> Few<(u8, u32), 16> {
        let mut tt = sample.then(std::time::Instant::now);
        let mut chk_ns = [0u64; 4];
        let t_scan = sample_sub.then(std::time::Instant::now);
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        let direct_cbv = crate::livecfg::get_bool(crate::livecfg::Key::ExpDirectCbv).unwrap_or(false)
            && crate::port_cbv::in_place_on();
        let mut resolved_groups: [Option<(u64, &'static crate::descriptor::Heap, &'static crate::descriptor::host::HostHeap)>; 16] =
            [None; 16];
        for (gi, group) in plan.groups.iter().enumerate() {
            let slot = group.slot;
            let needs_snapshot = match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::Table(table)) => {
                    if let Some(heap) = self.heap_of(table)
                        && let Some(host) = heap.host()
                    {
                        if gi < resolved_groups.len() {
                            resolved_groups[gi] = Some((table, heap, host));
                        }
                        if group.needs_snapshot(heap, host.count(), table) {
                            true
                        } else if !group.has_cbv {
                            false
                        } else if !direct_cbv || !group.indexed.is_empty() || heap.samplers() {
                            true
                        } else {
                            // Live `exp_direct_cbv=1`: skip snapshotting into dynamic slots
                            // when every CBV entry in this table is an in-place Port-5 CBV
                            // (`shadow.in_place() && raw_ok(offset)`), routing the whole table
                            // through `plan.direct` (`HostHeap::mirror` + `quick` + `direct_ready`).
                            !all_cbvs_in_place(table, &group.entries)
                        }
                    } else {
                        group.has_cbv
                    }
                }
                _ => group.has_cbv,
            };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        if let Some(t0) = t_scan {
            chk_ns[0] += t0.elapsed().as_nanos() as u64;
        }
        let list_refresh_gen = list.refresh_gen();
        if !plan.direct.is_empty() {
            let mut cur_epoch = list.epoch();
            let mut cur_tested = TESTED_DEPTH.get();
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if !selected_slot(&fresh, group.slot) {
                    let resolved = if g < resolved_groups.len() {
                        resolved_groups[g]
                    } else if let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) {
                        self.heap_of(table).and_then(|heap| heap.host().map(|host| (table, heap, host)))
                    } else {
                        None
                    };
                    if let Some((table, heap, host)) = resolved {
                        self.table_entry_in(
                            list,
                            &group.entries[e],
                            table,
                            heap,
                            host,
                            &mut cur_epoch,
                            list_refresh_gen,
                            &mut cur_tested,
                            sample_sub,
                            &mut chk_ns,
                        );
                    }
                }
            }
        }
        if sample_sub {
            for i in 0..4 {
                if chk_ns[i] != 0 {
                    CHK_SUB_NS[i].fetch_add(chk_ns[i], Ordering::Relaxed);
                }
            }
        }
        if let Some(t0) = tt.as_mut() {
            BIND_PHASE_NS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            if let Some(t0) = tt.as_mut() {
                *t0 = std::time::Instant::now();
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Few<u32, 8> = Few::default();
            if !group.indexed.is_empty() {
                for index in &group.indexed {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    selected.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                if selected.len() > 1 {
                    selected.sort_unstable();
                }
            }
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            // With `VICTORY_TABLE_STAGES=1` (fxceless 5d659e0): ask for the max
            // depth across stages of this draw that snapshot this root table so
            // later stages hit `fresh_tables` instead of allocating a second range.
            let n = match spans.iter().find(|s| s.0 == slot) {
                Some(&(_, with_constants, all)) => {
                    let past = heap
                        .index(table)
                        .is_some_and(|at| u64::from(at) + u64::from(all) > u64::from(host.count()));
                    n.max(if past { all } else { with_constants })
                }
                None => n,
            };
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            // Capture the first 64 slot headers on the stack without zero-initializing.
            let mut cached_words: [std::mem::MaybeUninit<[u32; 3]>; 64] =
                [const { std::mem::MaybeUninit::uninit() }; 64];
            let key = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
                    if (k as usize) < cached_words.len() {
                        cached_words[k as usize].write(w);
                    }
                    h.add(w);
                }
                (table, n, h.0)
            };
            let lazy_ok = n <= 64;
            let mut need_mask = if lazy_ok { group.used_mask } else { u64::MAX };
            if lazy_ok {
                for &k in selected.iter() {
                    if k < 64 {
                        need_mask |= 1u64 << k;
                    }
                }
            }
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), TESTED_DEPTH.get().0);
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                BIND_TABLE_HITS.fetch_add(1, Ordering::Relaxed);
                let first = known.first;
                let missing = if lazy_ok { need_mask & !known.filled } else { 0 };
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if missing == 0
                    && once
                    && let Some((_, depth, buf_only)) = known.ready[..known.ready_len as usize]
                        .iter()
                        .find(|(r, _, _)| *r == reader)
                    && ((*buf_only && known.refresh_gen == list_refresh_gen)
                        || known.epoch == list.epoch())
                {
                    if *depth {
                        TESTED_DEPTH.set((reader.3, true));
                    }
                    made.push((slot, first * 32));
                    if let Some(t0) = tt {
                        BIND_PHASE_NS[2].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    continue;
                }
                if missing != 0 {
                    known.filled |= missing;
                }
                // Lazily fill any dynamic slots `< 64` that earlier draws did not use.
                let mut filled_now = 0u64;
                if missing != 0 {
                    let title_first = heap.index(table).filter(|f| f + n <= host.count());
                    let list_views = crate::descriptor::host::list_views();
                    if self.recording == 0 {
                        static NEXT: AtomicU64 = AtomicU64::new(1);
                        self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
                    }
                    let recording = self.recording;
                    let mut list_epoch = list.epoch();
                    crate::descriptor::host::with_list_views_mut(list_views, |mut views| {
                        let frame = if views.is_some() { crate::frame::current() } else { 0 };
                        if let Some(v) = views.as_deref_mut() {
                            let buffers_gen = crate::shadow::buffers_removed();
                            if v.is_stale(frame, buffers_gen) {
                                copy_batch.flush();
                                v.reset(frame, buffers_gen);
                            }
                        }
                        let mut rem = missing;
                        while rem != 0 {
                            let k = rem.trailing_zeros();
                            rem &= rem - 1;
                            let index = first + k;
                            let used = group.entry(k);
                            let is_selected = selected.contains(&k);
                            if let Some(title) = title_first {
                                host.slot_tabled(title + k);
                            }
                            // SAFETY: `k < n <= 64`, initialized in the hash loop above.
                            let words = unsafe { cached_words[k as usize].assume_init() };
                            if words[0] != crate::descriptor::VIEW_TAG {
                                MISS_NULL_SLOTS.fetch_add(1, Ordering::Relaxed);
                                host.make_null_for_batched(list, index, copy_batch);
                                if used.is_some() {
                                    once!(slot, "a table entry without a view");
                                }
                                filled_now |= 1u64 << k;
                                continue;
                            }
                            if let Some(v) = views.as_deref_mut() {
                                let tested = TESTED_DEPTH.get();
                                if let Some((step, mirror_after)) = host.make_listed_step_in(
                                    v,
                                    frame,
                                    list,
                                    copy_batch,
                                    recording,
                                    words,
                                    index,
                                    used.map(|u| u.kind),
                                    is_selected,
                                    list_epoch,
                                    list_refresh_gen,
                                    tested.0,
                                    title_first.map(|t| t + k),
                                ) {
                                    match step {
                                        crate::descriptor::host::ListedStep::Done => {}
                                        crate::descriptor::host::ListedStep::ReadyDepth => {
                                            TESTED_DEPTH.set((tested.0, true));
                                        }
                                        crate::descriptor::host::ListedStep::ReadBuffer(kind, resolved) => {
                                            readable_buffer(list, kind, resolved);
                                        }
                                        crate::descriptor::host::ListedStep::ReadView(kind, view, is_tex) => {
                                            TESTED_DEPTH.set((tested.0, false));
                                            readable_inner(list, kind, view, !is_tex);
                                            let depth = TESTED_DEPTH.get().1;
                                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                            list_epoch = list.epoch();
                                            if kind == ResourceType::Srv {
                                                v.set_ready(words, (list_epoch, tested.0, depth));
                                            }
                                        }
                                        crate::descriptor::host::ListedStep::CopyConstant(address, size, not_in_place) => {
                                            if crate::port_cbv::in_place_on() {
                                                crate::port_cbv::copied(not_in_place);
                                            }
                                            if let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) {
                                                let slot_key = (std::ptr::from_ref(heap) as usize, index);
                                                list.defer_constants(to, address as *const u8, size as usize, slot_key);
                                                host.constant_at_for(list, index, &buffer, gpu, size);
                                            } else {
                                                host.make_null_for_batched(list, index, copy_batch);
                                            }
                                        }
                                    }
                                    if mirror_after && let Some(title) = title_first {
                                        host.mirror_after(list, title + k, table + u64::from(k) * 32);
                                    }
                                    filled_now |= 1u64 << k;
                                    continue;
                                }
                            }
                            if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                                host.make_at_for(list, index, &view);
                                let kind = used.map(|u| u.kind).or_else(|| {
                                    is_selected.then(|| view_kind(&view)).flatten()
                                });
                                if let Some(kind) = kind {
                                    readable(list, kind, &view);
                                }
                                if let Some(title) = title_first
                                    && crate::descriptor::host::is_texture_view(&view)
                                {
                                    host.texture_slot_tabled(title + k, kind.is_some());
                                    if kind.is_some() {
                                        host.mirror_after(list, title + k, table + u64::from(k) * 32);
                                    }
                                }
                            } else {
                                host.make_null_for_batched(list, index, copy_batch);
                            }
                            filled_now |= 1u64 << k;
                        }
                    });
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                let staged_title = staged
                    .contains(&(table, n))
                    .then(|| heap.index(table).filter(|at| at + n <= host.count()))
                    .flatten();
                let mut all_buf_no_parent = true;
                crate::descriptor::host::with_list_views_ref(|views| {
                    for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                        let k = u.table_offset_dwords / 8;
                        if k < 64 && (filled_now & (1u64 << k)) != 0 {
                            all_buf_no_parent = false;
                            continue;
                        }
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        if let Some(views) = views
                            && let Some(words) = crate::descriptor::record_at(handle)
                            && let Some((view, buf_opt, is_tex)) = views.entry_ref(words)
                        {
                            if let Some(resolved) = buf_opt {
                                if resolved.1.is_some() {
                                    all_buf_no_parent = false;
                                }
                                readable_buffer(list, u.kind, resolved);
                                continue;
                            }
                            all_buf_no_parent = false;
                            readable_inner(list, u.kind, view, !is_tex);
                            if let Some(title) = staged_title && is_tex {
                                host.texture_slot_tabled(title + k, true);
                                host.mirror_after(list, title + k, handle);
                            }
                            continue;
                        }
                        all_buf_no_parent = false;
                        if let Some(view) = crate::descriptor::view(handle) {
                            readable(list, u.kind, &view);
                            if let Some(title) = staged_title
                                && crate::descriptor::host::is_texture_view(&view)
                            {
                                host.texture_slot_tabled(title + k, true);
                                host.mirror_after(list, title + k, handle);
                            }
                        }
                    }
                });
                let mut prev_sel = u32::MAX;
                for &k in selected.iter() {
                    if k == prev_sel {
                        continue;
                    }
                    prev_sel = k;
                    if group.entry(k).is_some() || (k < 64 && (filled_now & (1u64 << k)) != 0) {
                        continue;
                    }
                    all_buf_no_parent = false;
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.epoch();
                    if known.epoch != epoch && !all_buf_no_parent {
                        known.epoch = epoch;
                        // Keep any `buf_only` readers across epoch changes.
                        let mut keep = 0usize;
                        for i in 0..known.ready_len as usize {
                            if known.ready[i].2 {
                                known.ready[keep] = known.ready[i];
                                keep += 1;
                            }
                        }
                        known.ready_len = keep as u8;
                    } else if known.epoch == 0 {
                        known.epoch = epoch;
                    }
                    known.refresh_gen = list_refresh_gen;
                    let n_ready = known.ready_len as usize;
                    if let Some(existing) = known.ready[..n_ready].iter_mut().find(|(r, _, _)| *r == reader) {
                        existing.1 = depth;
                        existing.2 = all_buf_no_parent;
                    } else if n_ready < known.ready.len() {
                        known.ready[n_ready] = (reader, depth, all_buf_no_parent);
                        known.ready_len = (n_ready + 1) as u8;
                    }
                }
                made.push((slot, first * 32));
                if let Some(t0) = tt {
                    BIND_PHASE_NS[2].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                continue;
            }
            BIND_TABLE_MISSES.fetch_add(1, Ordering::Relaxed);
            if let Some(t0) = tt.as_mut() {
                BIND_PHASE_NS[2].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                *t0 = std::time::Instant::now();
            }
            let Some(first) = self.alloc_dynamic(heap, host, n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(
                key,
                FreshTable {
                    first,
                    epoch: 0,
                    refresh_gen: list_refresh_gen,
                    filled: need_mask,
                    ready_len: 0,
                    ready: [((0, 0, false, 0), false, false); 8],
                },
            );
            if !spans.is_empty() {
                staged.push((table, n));
            }
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // Mark only the slots we actually fill as tabled so unused neighbour
            // slots in the heap are not suppressed from bindless texture uploads.
            if let Some(title) = title_first {
                if lazy_ok {
                    let mut rem = need_mask;
                    while rem != 0 {
                        let k = rem.trailing_zeros();
                        rem &= rem - 1;
                        host.slot_tabled(title + k);
                    }
                } else {
                    for k in (0..n).filter(|&k| group.entry(k).is_some()) {
                        host.slot_tabled(title + k);
                    }
                }
            }
            let list_views = crate::descriptor::host::list_views();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            let by_desc = &group.by_descriptor;
            let mut desc_cur = 0usize;
            let mut sel_cur = 0usize;
            let mut list_epoch = list.epoch();
            let mut ns_lv = 0u64;
            let mut ns_rd = 0u64;
            let mut ns_null = 0u64;
            let mut ns_fb = 0u64;
            // Hoist thread-local `LIST_VIEWS` borrow + freshness check ONCE per table
            // instead of per slot `k`, eliminating per-slot TLS/RefCell and `Arc` clones.
            crate::descriptor::host::with_list_views_mut(list_views, |mut views| {
                let frame = if views.is_some() { crate::frame::current() } else { 0 };
                if let Some(v) = views.as_deref_mut() {
                    let buffers_gen = crate::shadow::buffers_removed();
                    if v.is_stale(frame, buffers_gen) {
                        copy_batch.flush();
                        v.reset(frame, buffers_gen);
                    }
                }
                let mut rem_mask = need_mask;
                let mut k_lin = 0u32;
                loop {
                    let k = if lazy_ok {
                        if rem_mask == 0 {
                            break;
                        }
                        let bit = rem_mask.trailing_zeros();
                        rem_mask &= rem_mask - 1;
                        bit
                    } else {
                        if k_lin >= n {
                            break;
                        }
                        let cur = k_lin;
                        k_lin += 1;
                        cur
                    };
                    let index = first + k;
                    while desc_cur < by_desc.len() && by_desc[desc_cur].0 < k {
                        desc_cur += 1;
                    }
                    let used = (desc_cur < by_desc.len() && by_desc[desc_cur].0 == k)
                        .then(|| &group.entries[by_desc[desc_cur].1]);
                    while sel_cur < selected.len() && selected[sel_cur] < k {
                        sel_cur += 1;
                    }
                    let is_selected = sel_cur < selected.len() && selected[sel_cur] == k;
                    let words = if (k as usize) < cached_words.len() {
                        // SAFETY: initialized in the `0..n` hash loop above.
                        unsafe { cached_words[k as usize].assume_init() }
                    } else {
                        // SAFETY: descriptor slot in title memory.
                        unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() }
                    };
                    // Fast-path empty/unwritten slots directly without calling
                    // `make_listed_step_in` or re-reading title memory via `descriptor::view`.
                    if words[0] != crate::descriptor::VIEW_TAG {
                        let nt = sample_sub.then(std::time::Instant::now);
                        MISS_NULL_SLOTS.fetch_add(1, Ordering::Relaxed);
                        host.make_null_for_batched(list, index, copy_batch);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                        if let Some(t0) = nt {
                            ns_null += t0.elapsed().as_nanos() as u64;
                        }
                        continue;
                    }
                    // A view this list has made before: its descriptor copied,
                    // and nothing more if nothing changed in the list since.
                    if let Some(v) = views.as_deref_mut() {
                        let tested = TESTED_DEPTH.get();
                        let lt = sample_sub.then(std::time::Instant::now);
                        let listed_res = host.make_listed_step_in(
                            v,
                            frame,
                            list,
                            copy_batch,
                            recording,
                            words,
                            index,
                            used.map(|u| u.kind),
                            is_selected,
                            list_epoch,
                            list_refresh_gen,
                            tested.0,
                            title_first.map(|t| t + k),
                        );
                        if let Some(t0) = lt {
                            ns_lv += t0.elapsed().as_nanos() as u64;
                        }
                        if let Some((step, mirror_after)) = listed_res {
                            let rt = sample_sub.then(std::time::Instant::now);
                            match step {
                                crate::descriptor::host::ListedStep::Done => {}
                                crate::descriptor::host::ListedStep::ReadyDepth => {
                                    TESTED_DEPTH.set((tested.0, true));
                                }
                                crate::descriptor::host::ListedStep::ReadBuffer(kind, resolved) => {
                                    readable_buffer(list, kind, resolved);
                                }
                                crate::descriptor::host::ListedStep::ReadView(kind, view, is_tex) => {
                                    TESTED_DEPTH.set((tested.0, false));
                                    readable_inner(list, kind, view, !is_tex);
                                    let depth = TESTED_DEPTH.get().1;
                                    TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                    list_epoch = list.epoch();
                                    if kind == ResourceType::Srv {
                                        v.set_ready(words, (list_epoch, tested.0, depth));
                                    }
                                }
                                crate::descriptor::host::ListedStep::CopyConstant(address, size, not_in_place) => {
                                    if crate::port_cbv::in_place_on() {
                                        crate::port_cbv::copied(not_in_place);
                                    }
                                    if let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) {
                                        let slot = (std::ptr::from_ref(heap) as usize, index);
                                        list.defer_constants(to, address as *const u8, size as usize, slot);
                                        host.constant_at_for(list, index, &buffer, gpu, size);
                                    } else {
                                        host.make_null_for_batched(list, index, copy_batch);
                                    }
                                }
                            }
                            if mirror_after && let Some(title) = title_first {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                            if let Some(t0) = rt {
                                ns_rd += t0.elapsed().as_nanos() as u64;
                            }
                            continue;
                        }
                    }
                    let fbt = sample_sub.then(std::time::Instant::now);
                    MISS_FALLBACK_SLOTS.fetch_add(1, Ordering::Relaxed);
                    match crate::descriptor::view(table + u64::from(k) * 32) {
                        Some(View::Constant(address, size)) => {
                            // Renderer port 5: title memory in place is the
                            // card's to read where it is; nothing is copied.
                            if crate::port_cbv::in_place_on() {
                                match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
                                    Some(shadow) => {
                                        if host.constant_raw_at(
                                            list,
                                            index,
                                            &shadow.buffer,
                                            shadow.gpu(address),
                                            shadow.offset(address),
                                            shadow.width(),
                                            size,
                                        ) {
                                            crate::port_cbv::in_place(size);
                                            if let Some(t0) = fbt {
                                                ns_fb += t0.elapsed().as_nanos() as u64;
                                            }
                                            continue;
                                        }
                                        crate::port_cbv::copied(false);
                                    }
                                    None => crate::port_cbv::copied(true),
                                }
                            }
                            let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                                host.make_null_for_batched(list, index, copy_batch);
                                if let Some(t0) = fbt {
                                    ns_fb += t0.elapsed().as_nanos() as u64;
                                }
                                continue;
                            };
                            let slot = (std::ptr::from_ref(heap) as usize, index);
                            list.defer_constants(to, address as *const u8, size as usize, slot);
                            host.constant_at_for(list, index, &buffer, gpu, size);
                        }
                        Some(view) => {
                            host.make_at_for(list, index, &view);
                            let kind = used.map(|u| u.kind).or_else(|| {
                                is_selected.then(|| view_kind(&view)).flatten()
                            });
                            if let Some(kind) = kind {
                                readable(list, kind, &view);
                            }
                            // The title's slot is a table's: out of the queue
                            // of textures picked by index if the draw read it
                            // (its texture is up to date now), and made in
                            // place as the texture pass would have made it,
                            // for a shader that picks it by index all the same.
                            if let Some(title) = title_first
                                && crate::descriptor::host::is_texture_view(&view)
                            {
                                host.texture_slot_tabled(title + k, kind.is_some());
                                if kind.is_some() {
                                    host.mirror_after(list, title + k, table + u64::from(k) * 32);
                                }
                            }
                        }
                        None => {
                            host.make_null_for_batched(list, index, copy_batch);
                            if used.is_some() {
                                once!(slot, "a table entry without a view");
                            }
                        }
                    }
                    if let Some(t0) = fbt {
                        ns_fb += t0.elapsed().as_nanos() as u64;
                    }
                }
            });
            if sample_sub {
                if ns_lv != 0 {
                    MISS_SUB_NS[0].fetch_add(ns_lv, Ordering::Relaxed);
                }
                if ns_rd != 0 {
                    MISS_SUB_NS[1].fetch_add(ns_rd, Ordering::Relaxed);
                }
                if ns_null != 0 {
                    MISS_SUB_NS[2].fetch_add(ns_null, Ordering::Relaxed);
                }
                if ns_fb != 0 {
                    MISS_SUB_NS[3].fetch_add(ns_fb, Ordering::Relaxed);
                }
            }
            made.push((slot, first * 32));
            if let Some(t0) = tt {
                BIND_PHASE_NS[3].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if crate::pipeline::is_live_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let _prof = list.prof_span(|| self.prof_label("DR"));
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            drop(_prof);
            let pipe = crate::pipeline::host_pipeline(self.pipeline as This);
            if self.after_exposure(list, pipe) {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
            self.drew(pipe);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// With a 1440p output (`VICTORY_NATIVE_1440P=1`, set by the runner when
    /// it patches the image for it): the frontend's last triangle is drawn
    /// in output pixels, but some screens project it against the legacy
    /// 3840x2160 canvas; for that draw the viewport is the canvas, so that
    /// the projection lands on the 2560x1440 target. The scissor and target
    /// stay 1440p. From DexNom's fork (`State::native_frontend_viewport`,
    /// GPL-3.0-or-later), via `cool_fox` `a434be14`.
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("VICTORY_NATIVE_1440P").as_deref() == Ok("1"))
            || self.depth != 0
        {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 2560.0, 1440.0) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix
            .as_chunks::<4>()
            .0
            .iter()
            .zip(legacy_projection)
            .all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.raw().IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        if crate::pipeline::is_live_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            let _prof = list.prof_span(|| self.prof_label("IX"));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            drop(_prof);
            let pipe = crate::pipeline::host_pipeline(self.pipeline as This);
            if self.after_exposure(list, pipe) {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
            self.drew(pipe);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Inspects and automatically clamps (or optionally overrides)
    /// `PS_CalculateExposure`'s 1x1 `RGBA32F` render target
    /// (`[multiplier = 2^EV, EV, EV, 1.0]`, per Belobug #139):
    /// - `exposure_ev_x10 > 0`: manual fixed `-EV` override (e.g. `75` = `-7.5 EV`).
    /// - `exposure_max_ev_x10 > 0` (or `VICTORY_EXPOSURE_MAX_EV_X10`, default `65` = `-6.5 EV`):
    ///   1-thread GPU ceiling clamp — leaves normal daylight/indoors untouched,
    ///   only prevents whiteout EV runaway and scrubs NaN/Inf.
    fn after_exposure(&self, list: &HostList, p: Option<&HostPipeline>) -> bool {
        let Some(p) = p else {
            return false;
        };
        if !p.stages.iter().any(|s| s.shader.is_exposure) {
            return false;
        }
        let Some(host) = crate::host::host() else {
            return false;
        };
        let ev_x10 = crate::livecfg::get_u64(crate::livecfg::Key::ExposureForce).unwrap_or(0);
        static DEFAULT_MAX_EV: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let default_max_ev = *DEFAULT_MAX_EV.get_or_init(|| {
            std::env::var("VICTORY_EXPOSURE_MAX_EV_X10")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(65)
        });
        let max_ev_x10 = crate::livecfg::get_u64(crate::livecfg::Key::ExposureMaxEv).unwrap_or(default_max_ev);
        static DEFAULT_BIAS_EV: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let default_bias_ev = *DEFAULT_BIAS_EV.get_or_init(|| {
            std::env::var("VICTORY_EXPOSURE_BIAS_X10")
                .ok()
                .and_then(|v| v.trim().parse::<i64>().ok())
                .map_or(0.0, |v| (v.clamp(-100, 100) as f32) / 10.0)
        });
        let bias_ev = crate::livecfg::get_exposure_bias_ev().unwrap_or(default_bias_ev);
        let mut changed_compute = false;
        for (idx, &t) in self.targets.iter().enumerate() {
            let Some(tex) = crate::resource::host_resource(t as This) else {
                continue;
            };
            // SAFETY: live D3D12 resource.
            let desc = unsafe { tex.GetDesc() };
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 6 {
                tracing::info!(
                    pipeline = %p.name,
                    rt_index = idx,
                    target = format_args!("{t:#x}"),
                    size = ?[desc.Width as u32, desc.Height],
                    format = desc.Format.0,
                    flags = desc.Flags.0,
                    "PS_CalculateExposure render target observed"
                );
            }
            if ev_x10 > 0 && desc.Width <= 4 && desc.Height <= 4 {
                let ev = -((ev_x10 as f32) / 10.0);
                let mult = 2.0f32.powf(ev);
                let rtv = host.rtv(Some(tex), None);
                // SAFETY: `tex` is bound as RTV on `list` in RENDER_TARGET state.
                unsafe { list.list.ClearRenderTargetView(rtv, &[mult, ev, ev, 1.0], None) };
            } else if (max_ev_x10 > 0 || bias_ev != 0.0)
                && desc.Width == 1
                && desc.Height == 1
                && desc.Format.0 == 2
            {
                let max_ev = if max_ev_x10 > 0 { -((max_ev_x10 as f32) / 10.0) } else { 0.0 };
                if crate::ambient::clamp_exposure_1x1(list, tex, max_ev, bias_ev) {
                    changed_compute = true;
                }
            }
        }
        changed_compute
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        self.uav_clean = false;
        self.uav_scoped = [0; 4];
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, p: Option<&HostPipeline>) {
        self.uav_clean = false;
        self.uav_scoped = [0; 4];
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.uav_clean = false;
        self.uav_scoped = [0; 4];
        self.window = None;
        self.batch = None;
    }

    /// Any GPU work that can write a texture or buffer occurred in this list.
    pub(crate) fn uav_dirty(&mut self) {
        self.uav_clean = false;
        self.uav_scoped = [0; 4];
    }

    fn coalesce_barriers_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_COALESCE_BARRIERS").is_none_or(|v| v != "0")
        })
    }

    /// Returns whether a global `UAV_BARRIER(NULL)` is needed right now, and
    /// marks the list clean if so. Coalesces back-to-back global barriers with
    /// zero GPU work between them (`VICTORY_COALESCE_BARRIERS=0` disables).
    pub(crate) fn take_uav_barrier(&mut self) -> bool {
        if !Self::coalesce_barriers_on() {
            return true;
        }
        if self.uav_clean {
            false
        } else {
            self.uav_clean = true;
            true
        }
    }

    /// Returns whether a scoped Enhanced Global Barrier `(sb, sa, ab, aa)` is
    /// needed right now; skips only if a full `UAV_BARRIER(NULL)` or an
    /// identical/superset scoped barrier already ran since the last GPU work.
    pub(crate) fn take_enhanced_barrier(&mut self, sb: u32, sa: u32, ab: u32, aa: u32) -> bool {
        if !Self::coalesce_barriers_on() {
            return true;
        }
        if self.uav_clean {
            return false;
        }
        let [psb, psa, pab, paa] = self.uav_scoped;
        if (psb & sb) == sb && (psa & sa) == sa && (pab & ab) == ab && (paa & aa) == aa {
            return false;
        }
        self.uav_scoped = [psb | sb, psa | sa, pab | ab, paa | aa];
        true
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::skips_rt_skin(self.pipeline as This)
            || crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs()
        {
            return false;
        }
        if crate::pipeline::is_idle_without_rays(self.pipeline as This)
            || crate::pipeline::is_live_skipped(self.pipeline as This)
        {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("compute shader skipped without rays / livecfg".to_owned());
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // One mesh record of a pipeline with the launch stage: the draw
        // reads it itself (`crate::launch`), no clamp of ours before it, and
        // no `host_signature` needed (~4,100 mesh launches/frame skip the lock).
        if kind == MESH
            && max == 1
            && count.is_none()
            && let Some(launch) = &p.launch
            && crate::launch::now()
        {
            let offset = args.offset(arguments);
            if !offset.is_multiple_of(4) {
                why("a mesh record not 4-byte aligned");
                return false;
            }
            self.window = None;
            self.batch = None;
            args.refresh(list, arguments, len);
            if !self.prepare_for(list, false, true) {
                why("prepare failed");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x} launched"), false));
            #[cfg(feature = "diagnostics")]
            list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
            let record = args.gpu(arguments);
            list.keep(&args.buffer);
            self.mesh_scissor(list, true);
            let _prof = list.prof_span(|| format!("IN-MS:{}", p.name));
            let launched = crate::launch::record(list, launch.roots, crate::launch::Launch::Record(record));
            drop(_prof);
            self.drew(Some(p));
            self.mesh_scissor(list, false);
            if !launched {
                why("no budget for the launch");
                return false;
            }
            DRAWN.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        // Renderer port 1: arguments (or their count) in the title's memory
        // read in place ([`in_place_order`]): clamped alone, right before
        // their execution, after a wait for every earlier shader write.
        let in_place = args.in_place() || counter.as_ref().is_some_and(|(s, _)| s.in_place());
        if in_place {
            in_place_indirect(arguments, kind);
        }
        let ordered = in_place && in_place_order();
        let alone = ordered && in_place_alone();
        if ordered {
            if alone || self.batch.as_ref().is_some_and(|b| b.wrote) {
                self.batch = None;
            }
            self.window = None;
        }
        // One record without a count: clamped in a batch (`batches`).
        let batch = if !alone && batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && !ordered
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            if let Some(launch) = &p.launch {
                let Some(plain) = launch.plain() else {
                    why("no host pipeline without the launch stage");
                    return false;
                };
                // SAFETY: an open list and a live pipeline of the same root signature.
                unsafe { list.list.raw().SetPipelineState(plain) };
                self.host_pipeline = windows::core::Interface::as_raw(plain) as usize;
                list.keep(plain);
            }
            self.mesh_scissor(list, true);
        }
        let _prof = list.prof_span(|| {
            let tag = match kind {
                DISPATCH => "IN-CS",
                MESH => "IN-MS",
                DRAW => "IN-DR",
                INDEXED => "IN-IX",
                _ => "IN",
            };
            format!("{tag}:{}", p.name)
        });
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        drop(_prof);
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            self.buffers_written();
        } else {
            self.drew(Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            // The title dispatches `CS_UpdateHistory` and some HDR/bloom passes indirectly.
            if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
                && matches!(role, crate::ambient::Role::Reflections | crate::ambient::Role::ScrubHdr)
                && (if role == crate::ambient::Role::ScrubHdr {
                    crate::ambient::scrub_on()
                } else {
                    crate::ambient::on()
                })
                && self.ambient(list, p, role)
            {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::RwLock<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::RwLock::new(Vec::new());
    if let Some((_, s)) = MADE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(k, _)| *k == (kind, stride))
    {
        return Some(s.clone());
    }
    let mut made = MADE.write().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
/// Inline fixed-size `ready` avoids per-entry heap `Vec` alloc/free on `State::bind`
/// and `fresh_tables.clear()` (`needs_drop::<FreshTable>() == false`).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    /// List refresh generation for buffer-only readers that survive `epoch` changes.
    refresh_gen: u64,
    /// Bitmask of dynamic slots `< 64` already populated at `first + k`
    /// (`u64::MAX` when `n > 64`, all slots eagerly populated).
    filled: u64,
    ready_len: u8,
    /// `(reader_key, depth_hit, all_buf_no_parent)`.
    ready: [((usize, usize, bool, usize), bool, bool); 8],
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// Whether the stages of one draw share fresh descriptor tables they both need
/// (`VICTORY_TABLE_STAGES=1`; off by default). After fxceless 5d659e0 (GPL-3.0-or-later).
fn table_stages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_STAGES").is_some_and(|v| v == "1"))
}



/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

/// Fast buffer-only path of [`readable`] when `ListView` already cached
/// `(shadow, parent, address, len)` — avoids `placed_texture` + `shadow::find` + `view_home`.
fn readable_buffer(
    list: &HostList,
    kind: ResourceType,
    (shadow, parent, address, len): &crate::descriptor::host::ResolvedBuffer,
) {
    let synced = kind == ResourceType::Srv
        && parent.as_ref().is_some_and(|p| p.gpu_written())
        && !shadow.gpu_written()
        && parent.as_ref().is_some_and(|p| {
            if list.defer_exact_sync(shadow, p) {
                p.refresh(list, *address, *len);
                true
            } else {
                false
            }
        });
    if !synced {
        shadow.refresh(list, *address, *len);
    }
    if kind == ResourceType::Uav {
        if STORES.get() || !write_skip() {
            #[cfg(feature = "diagnostics")]
            crate::host::wide_write(*address, *len, 0);
            shadow.gpu_writes(list, *address, *len);
        } else {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, *len);
            }
        }
    }
}

enum DirectMeta {
    Empty,
    Const,
    Buf(crate::descriptor::host::ResolvedBuffer),
    Tex(View),
    Other(View),
}

enum DirectHandled {
    Const,
    BufNoParent,
    BufRedirected,
    Tex(bool),
}

struct DirectMetaCache {
    buf_gen: u64,
    frame: u64,
    entries: Box<[(u64, DirectMeta); 4096]>,
}

impl DirectMetaCache {
    fn new(buf_gen: u64, frame: u64) -> Self {
        let mut v = Vec::with_capacity(4096);
        for _ in 0..4096 {
            v.push((0u64, DirectMeta::Empty));
        }
        Self {
            buf_gen,
            frame,
            entries: v.into_boxed_slice().try_into().ok().unwrap(),
        }
    }

    fn clear_retiring(&mut self, buf_gen: u64, frame: u64) {
        self.buf_gen = buf_gen;
        self.frame = frame;
        let mut trash: Vec<crate::descriptor::host::ResolvedBuffer> = Vec::new();
        for (k, m) in self.entries.iter_mut() {
            if *k != 0 {
                *k = 0;
                if let DirectMeta::Buf(r) = std::mem::replace(m, DirectMeta::Empty) {
                    trash.push(r);
                }
            }
        }
        if !trash.is_empty() {
            crate::host::retire(trash);
        }
    }
}

thread_local! {
    static DIRECT_META: std::cell::RefCell<Option<DirectMetaCache>> = const { std::cell::RefCell::new(None) };
}

fn direct_meta_insert(buf_gen: u64, frame: u64, rec_key: u64, meta: DirectMeta) {
    let slot = ((rec_key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 52) as usize;
    DIRECT_META.with(|cell| {
        let mut guard = cell.borrow_mut();
        let cache = guard.get_or_insert_with(|| DirectMetaCache::new(buf_gen, frame));
        if cache.buf_gen != buf_gen || frame.saturating_sub(cache.frame) >= 40 {
            cache.clear_retiring(buf_gen, frame);
        }
        cache.entries[slot] = (rec_key, meta);
    });
}

fn direct_meta_run(
    list: &HostList,
    kind: ResourceType,
    buf_gen: u64,
    frame: u64,
    rec_key: u64,
    tested: (usize, bool),
    host: &crate::descriptor::host::HostHeap,
    index: u32,
) -> Option<DirectHandled> {
    let slot = ((rec_key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 52) as usize;
    DIRECT_META.with(|cell| {
        let mut guard = cell.borrow_mut();
        let cache = guard.as_mut()?;
        if cache.buf_gen != buf_gen || frame.saturating_sub(cache.frame) >= 40 {
            cache.clear_retiring(buf_gen, frame);
            return None;
        }
        let (k, ref meta) = cache.entries[slot];
        if k != rec_key {
            return None;
        }
        match meta {
            DirectMeta::Empty => None,
            DirectMeta::Const => {
                host.slot_tabled(index);
                Some(DirectHandled::Const)
            }
            DirectMeta::Buf(resolved) => {
                readable_buffer(list, kind, resolved);
                host.slot_tabled(index);
                if resolved.1.is_none() {
                    Some(DirectHandled::BufNoParent)
                } else {
                    Some(DirectHandled::BufRedirected)
                }
            }
            DirectMeta::Tex(view) => {
                TESTED_DEPTH.set((tested.0, false));
                readable_inner(list, kind, view, false);
                let hit = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((tested.0, tested.1 || hit));
                host.texture_slot_tabled(index, true);
                Some(DirectHandled::Tex(hit))
            }
            DirectMeta::Other(view) => {
                TESTED_DEPTH.set((tested.0, false));
                readable_inner(list, kind, view, false);
                let hit = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((tested.0, tested.1 || hit));
                host.slot_tabled(index);
                Some(DirectHandled::Tex(hit))
            }
        }
    })
}

/// Returns `true` when every `ResourceType::Cbv` entry in `entries` at `table`
/// points to an in-place Port-5 constant buffer (`shadow.in_place() && raw_ok(offset)`),
/// using a 4096-slot per-thread direct-mapped cache invalidated by `buffers_removed()`.
fn all_cbvs_in_place(table: u64, entries: &[UsedResource]) -> bool {
    thread_local! {
        static CBV_INPLACE_CACHE: std::cell::RefCell<Box<[(u64, u64, u8); 4096]>> =
            std::cell::RefCell::new(Box::new([(0, 0, 0); 4096]));
    }
    let buf_gen = crate::shadow::buffers_removed().wrapping_add(1);
    CBV_INPLACE_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        for u in entries {
            if u.kind != ResourceType::Cbv {
                continue;
            }
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            // SAFETY: descriptor slot in live title heap.
            let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            if words[0] != crate::descriptor::VIEW_TAG {
                return false;
            }
            let rec_key = (u64::from(words[2]) << 32) | u64::from(words[1]);
            let slot = ((rec_key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 52) as usize;
            let entry = cache[slot];
            let ok = if entry.0 == buf_gen && entry.1 == rec_key && entry.2 != 0 {
                entry.2 == 2
            } else {
                let is_ok = match crate::descriptor::view_at(words[1], words[2]) {
                    Some(View::Constant(addr, size)) => crate::shadow::find(addr, u64::from(size))
                        .is_some_and(|s| s.in_place() && crate::port_cbv::raw_ok(s.offset(addr))),
                    _ => false,
                };
                cache[slot] = (buf_gen, rec_key, if is_ok { 2 } else { 1 });
                is_ok
            };
            if !ok {
                return false;
            }
        }
        true
    })
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    readable_inner(list, kind, view, true);
}

fn readable_inner(list: &HostList, kind: ResourceType, view: &View, check_buffer: bool) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    // When an unaligned SRV view was redirected to a view-relative `exact`
    // buffer whose backing parent has GPU writes, sync from the parent's GPU
    // buffer in the list prelude so draws see fresh shader output without
    // waiting for CPU readback.
    if check_buffer && let Some(resolved) = crate::descriptor::host::buffer_copy_with_parent(view) {
        readable_buffer(list, kind, &resolved);
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list (sanitized for PC D3D12
/// validation so Xbox-permissive rects/viewports/depth-bounds cannot poison Close()).
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    if viewports.is_empty() {
        return;
    }
    let slice = &viewports[..viewports.len().min(16)];
    let clean = slice.iter().all(|v| {
        v.TopLeftX.is_finite()
            && v.TopLeftY.is_finite()
            && v.Width.is_finite()
            && v.Height.is_finite()
            && v.MinDepth.is_finite()
            && v.MaxDepth.is_finite()
            && v.Width >= 0.0
            && v.Height >= 0.0
            && (0.0..=1.0).contains(&v.MinDepth)
            && (0.0..=1.0).contains(&v.MaxDepth)
            && v.MinDepth <= v.MaxDepth
    });
    if clean {
        // SAFETY: an open list.
        unsafe { list.list.raw().RSSetViewports(slice) };
        return;
    }
    let mut fixed = [D3D12_VIEWPORT::default(); 16];
    for (dst, &v) in fixed.iter_mut().zip(slice.iter()) {
        let lo = if v.MinDepth.is_finite() { v.MinDepth.clamp(0.0, 1.0) } else { 0.0 };
        let hi = if v.MaxDepth.is_finite() { v.MaxDepth.clamp(0.0, 1.0) } else { 1.0 };
        *dst = D3D12_VIEWPORT {
            TopLeftX: if v.TopLeftX.is_finite() { v.TopLeftX.clamp(-32768.0, 32767.0) } else { 0.0 },
            TopLeftY: if v.TopLeftY.is_finite() { v.TopLeftY.clamp(-32768.0, 32767.0) } else { 0.0 },
            Width: if v.Width.is_finite() { v.Width.clamp(0.0, 32768.0) } else { 0.0 },
            Height: if v.Height.is_finite() { v.Height.clamp(0.0, 32768.0) } else { 0.0 },
            MinDepth: lo.min(hi),
            MaxDepth: lo.max(hi),
        };
    }
    // SAFETY: an open list with sanitized D3D12 viewports.
    unsafe { list.list.raw().RSSetViewports(&fixed[..slice.len()]) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    if rects.is_empty() {
        return;
    }
    let slice = &rects[..rects.len().min(16)];
    let clean = slice
        .iter()
        .all(|r| r.left >= 0 && r.top >= 0 && r.right >= r.left && r.bottom >= r.top);
    if clean {
        // SAFETY: an open list.
        unsafe { list.list.raw().RSSetScissorRects(slice) };
        return;
    }
    let mut fixed = [RECT::default(); 16];
    for (dst, &r) in fixed.iter_mut().zip(slice.iter()) {
        let left = r.left.max(0);
        let top = r.top.max(0);
        *dst = RECT {
            left,
            top,
            right: r.right.max(left),
            bottom: r.bottom.max(top),
        };
    }
    // SAFETY: an open list with sanitized D3D12 scissor rects.
    unsafe { list.list.raw().RSSetScissorRects(&fixed[..slice.len()]) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.raw().OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.raw().OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.raw().cast::<ID3D12GraphicsCommandList1>()
    {
        let a = if min.is_finite() { min.clamp(0.0, 1.0) } else { 0.0 };
        let b = if max.is_finite() { max.clamp(0.0, 1.0) } else { 1.0 };
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        // SAFETY: an open list on a device that supports depth bounds (`0 <= lo <= hi <= 1`).
        unsafe { l1.OMSetDepthBounds(lo, hi) };
    }
}

/// The longest wait, in milliseconds, between two looks at a texture slot
/// whose memory is not there yet (`VICTORY_TEXTURE_LOOK_MS`; avatarmanz 9386b82).
fn look_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = std::env::var("VICTORY_TEXTURE_LOOK_MS").ok()?.trim().parse::<u64>().ok().filter(|&ms| ms > 0)?;
        tracing::info!(ms, "texture slots waiting for their memory are looked at at least this often (VICTORY_TEXTURE_LOOK_MS)");
        Some(ms)
    })
}

/// Smoothed frame time in ms from the texture pass's frame number and clock.
fn frame_ms(frame: u64, now: u64) -> u64 {
    use std::sync::Mutex;
    static LAST: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 50.0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was_frame, was_ms, mean) = *last;
    if frame > was_frame {
        if was_frame != 0 {
            let each = now.saturating_sub(was_ms) as f64 / (frame - was_frame) as f64;
            last.2 = mean * 0.9 + each.clamp(1.0, 2000.0) * 0.1;
        }
        last.0 = frame;
        last.1 = now;
    }
    (last.2 as u64).max(1)
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}
