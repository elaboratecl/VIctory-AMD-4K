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
use crate::descriptor::host::TextureRecheck;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

const SLOT_KIND_UNUSED: u8 = 0;
const SLOT_KIND_CBV: u8 = 1;
const SLOT_KIND_SRV: u8 = 2;
const SLOT_KIND_UAV: u8 = 3;
const SLOT_KIND_SAMPLER: u8 = 4;
const SLOT_KIND_FALLBACK: u8 = 5;

#[inline(always)]
fn resource_type_to_slot_kind(kind: ResourceType) -> u8 {
    match kind {
        ResourceType::Cbv => SLOT_KIND_CBV,
        ResourceType::Srv => SLOT_KIND_SRV,
        ResourceType::Uav => SLOT_KIND_UAV,
        ResourceType::Sampler => SLOT_KIND_SAMPLER,
        ResourceType::Other(_) => SLOT_KIND_FALLBACK,
    }
}

#[inline(always)]
fn slot_kind_to_resource_type(code: u8) -> Option<ResourceType> {
    match code {
        SLOT_KIND_CBV => Some(ResourceType::Cbv),
        SLOT_KIND_SRV => Some(ResourceType::Srv),
        SLOT_KIND_UAV => Some(ResourceType::Uav),
        SLOT_KIND_SAMPLER => Some(ResourceType::Sampler),
        _ => None,
    }
}

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    /// Precomputed `groups.iter().any(|g| !g.has_cbv)` to skip per-draw scans.
    any_non_cbv: bool,
    /// Precomputed O(1) lookup for [`static_view_table_max_slot`] for `slot < 16`:
    /// `u32::MAX` = sampler-only (`None`), otherwise `Some(val)`.
    static_view_max_fast: [u32; 16],
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
    /// Asynchronously computed per-group static slot bitmasks (`0` = dense/dynamic `0..n` fallback,
    /// non-zero = exact bitmask of 32-byte slots in `0..64` read by this shader).
    static_masks: std::sync::OnceLock<Vec<u64>>,
    static_masks_state: std::sync::atomic::AtomicU8,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    has_non_cbv: bool,
    has_view: bool,
    max_dword: u32,
    /// Maximum `table_offset_dwords` over non-sampler (`ResourceType != Sampler`)
    /// entries in this table group, for bind-time static view table range clamping.
    max_view_dword: u32,
    /// Precomputed bitmask of descriptor slots `< 64` referenced by `by_descriptor`.
    read_mask: u64,
    /// True when `!has_uav` and every non-CBV entry in `entries` is an aligned
    /// (`table_offset_dwords % 8 == 0`, `desc < 64`) `ResourceType::Srv`.
    srv_only_fast: bool,
    /// Exact bitmask of aligned `ResourceType::Srv` slots `< 64` when `srv_only_fast` is true.
    srv_only_mask: u64,
    /// Precomputed O(1) per-slot [`ResourceType`] code for `k < 64` (matches first
    /// declaration in `by_descriptor`, eliminating binary/cursor search in `run_slot`).
    slot_kind: [u8; 64],
    entries: Vec<UsedResource>,
    /// Pre-filtered non-CBV declarations for `sync_hit_readers` when `!srv_only_fast`.
    non_cbv_entries: Vec<UsedResource>,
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
                has_non_cbv: false,
                has_view: false,
                max_dword: 0,
                max_view_dword: 0,
                read_mask: 0,
                srv_only_fast: true,
                srv_only_mask: 0,
                slot_kind: [SLOT_KIND_UNUSED; 64],
                entries: Vec::new(),
                non_cbv_entries: Vec::new(),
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
            group.has_non_cbv |= u.kind != ResourceType::Cbv;
            if u.kind != ResourceType::Sampler {
                group.has_view = true;
                group.max_view_dword = group.max_view_dword.max(u.table_offset_dwords);
            }
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            let desc = u.table_offset_dwords / 8;
            if desc < 64 {
                group.read_mask |= 1u64 << desc;
            }
            if u.kind != ResourceType::Cbv {
                group.non_cbv_entries.push(u);
                if u.kind == ResourceType::Srv && u.table_offset_dwords.is_multiple_of(8) && desc < 64 {
                    group.srv_only_mask |= 1u64 << desc;
                } else {
                    group.srv_only_fast = false;
                }
            }
            group
                .by_descriptor
                .push((desc, group.entries.len()));
            group.entries.push(u);
        }
        let mut any_non_cbv = false;
        let mut static_view_max_fast = [0u32; 16];
        for group in &mut groups {
            if !group.srv_only_fast || group.has_uav {
                group.srv_only_fast = false;
                group.srv_only_mask = 0;
            }
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
            for &(desc, idx) in &group.by_descriptor {
                if desc < 64 {
                    group.slot_kind[desc as usize] = resource_type_to_slot_kind(group.entries[idx].kind);
                }
            }
            if !group.has_cbv {
                any_non_cbv = true;
            }
            if usize::from(group.slot) < static_view_max_fast.len() {
                static_view_max_fast[usize::from(group.slot)] = if group.has_view {
                    group.max_view_dword / 8
                } else {
                    u32::MAX
                };
            }
        }
        Self {
            groups,
            any_non_cbv,
            static_view_max_fast,
            direct,
            static_masks: std::sync::OnceLock::new(),
            static_masks_state: std::sync::atomic::AtomicU8::new(0),
        }
    }

    /// Maximum static view descriptor slot index (`table_offset_dwords / 8`)
    /// read through root table parameter `slot`, or `None` if `slot` is a
    /// sampler-only table (samplers keep their `umin(..., 2047)` shader clamp).
    #[inline]
    fn static_view_table_max_slot(&self, slot: u8) -> Option<u32> {
        if usize::from(slot) < self.static_view_max_fast.len() {
            let v = self.static_view_max_fast[usize::from(slot)];
            return (v != u32::MAX).then_some(v);
        }
        if let Some(group) = self.groups.iter().find(|g| g.slot == slot) {
            group.has_view.then_some(group.max_view_dword / 8)
        } else {
            Some(0)
        }
    }

    fn static_mask(&self, shader: &std::sync::Arc<crate::pipeline::Shader>, gi: usize) -> u64 {
        if let Some(masks) = self.static_masks.get() {
            return masks.get(gi).copied().unwrap_or(0);
        }
        if self
            .static_masks_state
            .compare_exchange(0, 1, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed)
            .is_ok()
        {
            ask_static_masks(shader.clone());
        }
        0
    }
}

fn ask_static_masks(shader: std::sync::Arc<crate::pipeline::Shader>) {
    use std::sync::{Mutex, OnceLock, mpsc};
    static ASKS: OnceLock<Mutex<mpsc::Sender<std::sync::Arc<crate::pipeline::Shader>>>> = OnceLock::new();
    let asks = ASKS.get_or_init(|| {
        let (send, recv) = mpsc::channel::<std::sync::Arc<crate::pipeline::Shader>>();
        let _ = std::thread::Builder::new().name("victory-sparse-plan".into()).spawn(move || {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            };
            // SAFETY: current thread handle.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            for shader in recv {
                if let Some(t) = shader.translated() {
                    if t.tables.static_masks.get().is_none() {
                        let masks = compute_static_table_masks(&shader, &t.tables.groups);
                        let _ = t.tables.static_masks.set(masks);
                    }
                }
            }
        });
        Mutex::new(send)
    });
    let _ = asks.lock().unwrap_or_else(|e| e.into_inner()).send(shader);
}

/// Statically proves which descriptor slots in `0..64` of each `TableGroup` are
/// reachable by `shader`, using `victory_shader::resource::track`. Any table
/// with dynamic indexing, `Source::Built` table references, untracked descriptor
/// loads, or `ambient`/`probe` hooks returns `0` (conservative full `0..n` dense path).
fn compute_static_table_masks(shader: &crate::pipeline::Shader, groups: &[TableGroup]) -> Vec<u64> {
    use victory_shader::HwStage;
    use victory_shader::resource::Source;
    let mut masks = vec![0u64; groups.len()];
    if shader.ambient.is_some() || shader.probe.is_some() {
        return masks;
    }
    let Some(programs) = shader.programs() else {
        return masks;
    };
    if programs.len() != 1 {
        return masks;
    }
    let Some(program) = programs
        .iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
    else {
        return masks;
    };
    let Ok(p) = victory_shader::spill::build(program) else {
        return masks;
    };
    let plain = victory_shader::resource::track(&p, &program.layout, program.stage, None);
    let res = plain.or_else(|_| {
        let st = victory_shader::structure::structure(&p);
        victory_shader::resource::track(&p, &program.layout, program.stage, st.as_ref().ok())
    });
    let Ok(res) = res else {
        return masks;
    };
    // Every descriptor leaf loaded from memory must appear in `res.scalar`,
    // otherwise conservatively keep all tables dense.
    let all_descs_tracked = res.descriptors.iter().all(|d| {
        d.source.leaves().into_iter().all(|leaf| match leaf {
            Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
                res.scalar.iter().any(|(site, _)| site == load)
            }
            _ => true,
        })
    });
    if !all_descs_tracked {
        return masks;
    }
    let mut dynamic_slots = [false; 256];
    let mut touched_masks = [0u64; 256];
    for &(site, a) in &res.scalar {
        let Some(rp) = program.layout.get(a.param) else {
            continue;
        };
        if rp.root != RootType::Table {
            continue;
        }
        let slot = usize::from(rp.slot);
        if a.dynamic.is_some() {
            dynamic_slots[slot] = true;
            continue;
        }
        let name = p.blocks[site.0].insts[site.1].name();
        let load_bytes: u32 = if name.ends_with("x16") {
            64
        } else if name.ends_with("x8") {
            32
        } else if name.ends_with("x4") {
            16
        } else if name.ends_with("x3") {
            12
        } else if name.ends_with("x2") {
            8
        } else {
            4
        };
        let first_slot = a.offset / 32;
        let last_slot = a.offset.saturating_add(load_bytes.saturating_sub(1)) / 32;
        if last_slot >= 64 {
            dynamic_slots[slot] = true;
            continue;
        }
        for k in first_slot..=last_slot {
            touched_masks[slot] |= 1u64 << k;
        }
    }
    for d in &res.descriptors {
        for leaf in d.source.leaves() {
            if let Source::Built { address, .. } = leaf
                && let Some(rp) = program.layout.get(address.param)
                && rp.root == RootType::Table
            {
                dynamic_slots[usize::from(rp.slot)] = true;
            }
        }
    }
    for (i, group) in groups.iter().enumerate() {
        if !group.indexed.is_empty() || group.max_dword / 8 >= 64 {
            continue;
        }
        let slot = usize::from(group.slot);
        if dynamic_slots[slot] {
            continue;
        }
        let mut mask = touched_masks[slot];
        for &(desc, _) in &group.by_descriptor {
            if desc >= 64 {
                mask = 0;
                break;
            }
            mask |= 1u64 << desc;
        }
        masks[i] = mask;
    }
    masks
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

/// Inline storage for small root constant arrays (up to 16 dwords, 64 bytes),
/// spilling to a heap `Vec<u32>` only when a root parameter exceeds 16 dwords.
#[derive(Clone)]
enum RootConstants {
    Inline { vals: [u32; 16], len: u8 },
    Heap(Vec<u32>),
}

impl RootConstants {
    #[inline]
    fn new() -> Self {
        Self::Inline { vals: [0; 16], len: 0 }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { vals, len } => &vals[..usize::from(*len)],
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u32] {
        match self {
            Self::Inline { vals, len } => &mut vals[..usize::from(*len)],
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn resize(&mut self, new_len: usize, value: u32) {
        match self {
            Self::Inline { vals, len } => {
                let cur = usize::from(*len);
                if new_len <= vals.len() {
                    if new_len > cur {
                        vals[cur..new_len].fill(value);
                    }
                    *len = new_len as u8;
                } else {
                    let mut v = Vec::with_capacity(new_len);
                    v.extend_from_slice(&vals[..cur]);
                    v.resize(new_len, value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.resize(new_len, value),
        }
    }
}

impl std::fmt::Debug for RootConstants {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl std::ops::Deref for RootConstants {
    type Target = [u32];
    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for RootConstants {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u32] {
        self.as_mut_slice()
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(RootConstants),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
    /// Title ranges the command being prepared declared its shaders write
    /// (`Shadow::gpu_writes`), since its `State::bind`; `None` once more
    /// than [`EXACT_MOST`] (unknown: what ends a batch, [`exact`]).
    static PENDING_WRITES: std::cell::RefCell<Option<Vec<(u64, u64)>>> = const { std::cell::RefCell::new(Some(Vec::new())) };
    static PENDING_WRITES_DIRTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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
    /// Incremented whenever this thread records a `Shadow::gpu_writes` step,
    /// invalidating per-list CBV page refresh deduplication in `State`.
    static GPU_WRITE_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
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
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 200))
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
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

pub(crate) fn is_bake_shader(hash: &str) -> bool {
    BAKE_PIXEL_SHADERS.contains(&hash)
}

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

/// `VICTORY_BATCH_EXACT` (on unless `0`): an indirect batch ([`batches`]) is
/// not ended by a command whose shaders store to buffers when that command
/// declared what it writes and none of it holds the arguments a later
/// execution of the batch reads; that execution opens a new batch instead.
/// Ended as before when the writes are not known (none declared, more than
/// [`EXACT_MOST`]). Run of 2026-11-28: 1,657 batches a frame, each our clamp
/// between two full waits (~37 ms of the frame's card time in indirect work).
fn exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BATCH_EXACT").is_none_or(|v| v != "0"))
}

/// `VICTORY_CLAMP_FENCED` (on unless `0`): a batch's clamp opened with
/// nothing that may write buffers recorded since the title's last barrier
/// group leaves out its own wait for every earlier shader write (the title's
/// was just made); its scratch buffer's move stays.
fn clamp_fenced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_FENCED").is_none_or(|v| v != "0"))
}

/// `VICTORY_BATCH_TRUST` (on unless `0`): a command whose shaders declared no
/// buffer writes ends no indirect batch. Run diag-ends3/4: ~890 batches a
/// frame were ended by compute passes binding only texture views (their
/// `stores` set by typed-buffer or undecoded code); the emulator copies back
/// only declared writes as well. Runs send1m(-trust): 24.9 -> 25.8 fps, p10
/// 20.8 -> 24.0. Shared memory grew with the submissions this lets into the
/// air until list scratch chunks went 4 -> 1 MiB: then 26.2 -> 29.6 fps
/// (runs chunk1m-notrust / chunk1m-trust1,2).
fn trust() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BATCH_TRUST").is_none_or(|v| v != "0"))
}

/// Written ranges a batch remembers before it is ended anyway.
const EXACT_MOST: usize = 64;

/// Maximum exact UAV texture pointers or buffer VA intervals tracked per list
/// before failing closed (`dirty_uav_tracked = false`).
const UAV_TRACK_CAP: usize = 32;

thread_local! {
    static PENDING_UAV_DIRTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PENDING_UAV_BUFS: std::cell::RefCell<Option<Vec<(u64, u64)>>> =
        const { std::cell::RefCell::new(Some(Vec::new())) };
    static PENDING_UAV_TEXS: std::cell::RefCell<Option<Vec<usize>>> =
        const { std::cell::RefCell::new(Some(Vec::new())) };
}

fn clear_pending_uav() {
    if !PENDING_UAV_DIRTY.replace(false) {
        return;
    }
    PENDING_UAV_BUFS.with_borrow_mut(|b| match b {
        Some(v) => v.clear(),
        None => *b = Some(Vec::new()),
    });
    PENDING_UAV_TEXS.with_borrow_mut(|t| match t {
        Some(v) => v.clear(),
        None => *t = Some(Vec::new()),
    });
}

fn note_uav_texture(resource: This, is_twin: bool) {
    PENDING_UAV_DIRTY.set(true);
    PENDING_UAV_TEXS.with_borrow_mut(|t| {
        if is_twin {
            *t = None;
            return;
        }
        let Some(host_res) = crate::resource::host_resource(resource) else {
            *t = None;
            return;
        };
        let ptr = host_res.as_raw() as usize;
        if ptr == 0 {
            *t = None;
            return;
        }
        if let Some(v) = t {
            if !v.contains(&ptr) {
                if v.len() < UAV_TRACK_CAP {
                    v.push(ptr);
                } else {
                    *t = None;
                }
            }
        }
    });
}

/// The command being prepared declared that its shaders write `len` bytes at
/// title address `at`.
pub(crate) fn note_write(at: u64, len: u64) {
    PENDING_WRITES_DIRTY.set(true);
    PENDING_WRITES.with_borrow_mut(|w| {
        if let Some(v) = w {
            if v.len() < EXACT_MOST {
                v.push((at, len));
            } else {
                *w = None;
            }
        }
    });
    PENDING_UAV_DIRTY.set(true);
    PENDING_UAV_BUFS.with_borrow_mut(|b| {
        if let Some(v) = b {
            let end = at.saturating_add(len);
            if end <= at {
                *b = None;
            } else if !v.contains(&(at, end)) {
                if v.len() < UAV_TRACK_CAP {
                    v.push((at, end));
                } else {
                    *b = None;
                }
            }
        }
    });
}

/// Visits what the command recorded last declared it writes (`None`: unknown),
/// then clears the TLS buffer in-place without freeing or reallocating its Vec.
#[inline]
fn drain_writes<R>(visit: impl FnOnce(Option<&[(u64, u64)]>) -> R) -> R {
    if !PENDING_WRITES_DIRTY.replace(false) {
        return visit(Some(&[]));
    }
    PENDING_WRITES.with_borrow_mut(|w| match w {
        Some(v) => {
            let r = visit(Some(v.as_slice()));
            v.clear();
            r
        }
        None => {
            *w = Some(Vec::new());
            visit(None)
        }
    })
}

/// Clears any pending write declarations without constructing or dropping an
/// `Option<Vec<_>>` on the hot `State::bind` path.
#[inline]
fn clear_pending_writes() {
    if !PENDING_WRITES_DIRTY.replace(false) {
        return;
    }
    PENDING_WRITES.with_borrow_mut(|w| match w {
        Some(v) => v.clear(),
        None => *w = Some(Vec::new()),
    });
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
    /// Title ranges written since the batch was clamped ([`exact`]).
    written: Vec<(u64, u64)>,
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

/// Direct-mapped cache entry for an SRV direct-table slot already mirrored,
/// marked readable, and tabled at `epoch` for `tested_depth` in this list.
#[derive(Clone, Copy, Default)]
struct DirectSrvEntry {
    handle: u64,
    words: [u32; 3],
    reset_gen: u32,
    tested_depth: usize,
    epoch: u64,
    tex_epoch: u64,
    depth_hit: bool,
}

/// Direct-mapped cache entry for an SRV record `words` already marked readable
/// at `epoch` for `(tested_depth, compute)` in this list (stage-isolated across
/// graphics vs compute pipelines/tables).
#[derive(Clone, Copy, Default)]
struct SrvReadableEntry {
    words: [u32; 3],
    reset_gen: u32,
    tested_depth: usize,
    epoch: u64,
    forget_gen: u64,
    tex_epoch: u64,
    depth_hit: bool,
    compute: bool,
}

pub(crate) const STAGE_DIRTY_CS: u8 = 1 << 0;
pub(crate) const STAGE_DIRTY_GFX: u8 = 1 << 1;
pub(crate) const STAGE_DIRTY_COPY: u8 = 1 << 2;
pub(crate) const STAGE_READ_CS: u8 = 1 << 3;
pub(crate) const STAGE_READ_GFX: u8 = 1 << 4;
pub(crate) const STAGE_INITED: u8 = 1 << 5;
pub(crate) const STAGE_ALL_DIRTY: u8 =
    STAGE_INITED | STAGE_DIRTY_CS | STAGE_DIRTY_GFX | STAGE_DIRTY_COPY | STAGE_READ_CS | STAGE_READ_GFX;

/// Dirty bits for graphics fixed-function state deferred until `prepare_for`
/// (or replayed immediately in `State::replay` after a list cut).
const FF_TOPOLOGY: u8 = 1 << 0;
const FF_VIEWPORTS: u8 = 1 << 1;
const FF_SCISSORS: u8 = 1 << 2;
const FF_BLEND: u8 = 1 << 3;
const FF_STENCIL: u8 = 1 << 4;
const FF_DEPTH_BOUNDS: u8 = 1 << 5;
const FF_TARGETS: u8 = 1 << 6;

/// Whether host bind-state caching (`OMSetRenderTargets`, fixed-function state,
/// per-slot VB/IB filtering) is enabled (`VICTORY_BIND_CACHE`, on unless `"0"`).
#[inline]
fn bind_cache_on() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
}

/// Experimental early-return in `State::bind` skipping `State::tables` when
/// only `BIND_DIRTY_CONSTS` (or nothing) changed (`VICTORY_BIND_DIRTY_FAST=1`,
/// default OFF: GTA VI mutates Zone-2 descriptors & skinned bone CBVs in-place
/// between back-to-back draws sharing a PSO).
#[inline]
fn bind_dirty_fast_on() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| std::env::var("VICTORY_BIND_DIRTY_FAST").is_ok_and(|v| v == "1"))
}

#[inline]
fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

#[inline]
fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom
        })
}

#[inline]
fn f32_arr4_eq(a: [f32; 4], b: [f32; 4]) -> bool {
    a.map(f32::to_bits) == b.map(f32::to_bits)
}

#[inline]
fn f32_arr2_eq(a: [f32; 2], b: [f32; 2]) -> bool {
    a.map(f32::to_bits) == b.map(f32::to_bits)
}

#[inline]
fn emit_scissors(list: &HostList, rects: &[RECT]) {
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

const BIND_DIRTY_PSO: u32 = 1 << 0;
const BIND_DIRTY_HEAPS: u32 = 1 << 1;
const BIND_DIRTY_TABLES: u32 = 1 << 2;
const BIND_DIRTY_CONSTS: u32 = 1 << 3;
const BIND_DIRTY_VIEWS: u32 = 1 << 4;
const BIND_DIRTY_TARGETS: u32 = 1 << 5;
const BIND_DIRTY_EXTERNAL: u32 = 1 << 6;
const BIND_DIRTY_ALL: u32 = 0x7f;

/// Inline pinned `Zone2Slab` storage for up to 8 slabs per command list with
/// zero heap allocation in steady state (spills to `overflow` only past 8).
#[derive(Default)]
struct InlineSlabs {
    inline: [Option<std::sync::Arc<crate::descriptor::host::Zone2Slab>>; 8],
    len: u8,
    overflow: Vec<std::sync::Arc<crate::descriptor::host::Zone2Slab>>,
}

impl InlineSlabs {
    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0 && self.overflow.is_empty()
    }

    #[inline]
    fn contains_ptr(&self, slab: &std::sync::Arc<crate::descriptor::host::Zone2Slab>) -> bool {
        for slot in &self.inline[..usize::from(self.len)] {
            if slot.as_ref().is_some_and(|s| std::sync::Arc::ptr_eq(s, slab)) {
                return true;
            }
        }
        self.overflow.iter().any(|s| std::sync::Arc::ptr_eq(s, slab))
    }

    #[inline]
    fn push(&mut self, slab: std::sync::Arc<crate::descriptor::host::Zone2Slab>) {
        let len = usize::from(self.len);
        if len < self.inline.len() {
            self.inline[len] = Some(slab);
            self.len = (len + 1) as u8;
        } else {
            self.overflow.push(slab);
        }
    }

    #[inline]
    fn clear(&mut self) {
        for slot in &mut self.inline[..usize::from(self.len)] {
            *slot = None;
        }
        self.len = 0;
        self.overflow.clear();
    }

    #[inline]
    fn take_preserving_overflow_cap(&mut self) -> Self {
        let len = self.len;
        self.len = 0;
        let mut inline = [const { None }; 8];
        for i in 0..usize::from(len) {
            inline[i] = self.inline[i].take();
        }
        let overflow = if self.overflow.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut self.overflow)
        };
        Self { inline, len, overflow }
    }
}

/// What one title list has set, and what its host list was last given.
pub(crate) struct State {
    direct_srv: Option<Box<[DirectSrvEntry; 256]>>,
    srv_readable: Option<Box<[SrvReadableEntry; SRV_READABLE_SLOTS]>>,
    /// Generation stamped into `direct_srv` / `srv_readable` entries so
    /// [`State::reset_preserving_capacity`] invalidates both caches in O(1)
    /// without zeroing ~18 KiB per list reset.
    reset_gen: u32,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    /// Cached `[start, end)` byte bounds for `heaps[0..2]` (populated in
    /// `set_heaps` / `lent_heap`, cleared in `reset`), avoiding `Heap::index`
    /// calls per table dword in `user_value` / `heap_of`.
    heap_bounds: [(u64, u64); 2],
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
    incompatible_depth_target: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Few<TargetKey, 8>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// Dirty bitmask of fixed-function state (`FF_*`) pending emission onto the
    /// host command list before the next graphics draw (`flush_fixed_function`).
    ff_dirty: u8,
    /// Last host-side fixed-function state emitted on the current host list.
    host_topology: Option<i32>,
    host_viewports: Vec<D3D12_VIEWPORT>,
    host_viewports_set: bool,
    host_scissors: Vec<RECT>,
    host_scissors_set: bool,
    host_blend: Option<[f32; 4]>,
    host_stencil: Option<u32>,
    host_depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// Nothing that may write buffers was recorded since the title's last
    /// barrier group (a wait for every earlier shader write): a batch's clamp
    /// opened now needs no full wait of its own (`VICTORY_CLAMP_FENCED`).
    fenced: bool,
    /// Whether any skipped or dropped pipeline was encountered on this list
    /// (forces indirect passthrough to fall back to clamping).
    list_skipped: bool,
    /// Per-list dirty/read stage tracker for `+0x490` Enhanced Barrier narrowing
    /// (`VICTORY_BARRIER_TRACK`, on unless `0`). Bit 5 (`INITED`) = 0 on a fresh
    /// or reset list, meaning all stages start conservatively dirty (prior
    /// command lists on the queue may have dirty work in any stage).
    stage_dirty: u8,
    /// Fail-closed per-list UAV write tracker for intra-list disjoint `+0x490`
    /// UAV barrier elision (`list.rs`). `false` on fresh/reset list (or after
    /// `stores_by_address`, `picks != 0`, `has_memory_srv`, copies, depth-twin
    /// UAVs, or `>32` overflow) means opaque — no UAV barrier may be elided.
    dirty_uav_tracked: bool,
    dirty_uav_tex_len: u8,
    dirty_uav_buf_len: u8,
    dirty_uav_tex: [usize; UAV_TRACK_CAP],
    dirty_uav_buf: [(u64, u64); UAV_TRACK_CAP],
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, interned root signature ID, heaps.
    host_pipeline: usize,
    /// Graphics, compute (interned `HostPipeline::root_id`; `0` = unset).
    host_roots: [u64; 2],
    /// Cached host root arguments per (compute: 0..2, param: 0..16): (kind, value)
    /// where kind: 0=unset, 1=CBV, 2=SRV, 3=UAV, 4=Table.
    host_root_val: [[(u8, u64); 16]; 2],
    /// Cached host root 32-bit constants per (compute: 0..2, param: 0..8) for <=64 dwords.
    host_root_consts: [[RootConstsSlot; 8]; 2],
    /// Per-slot vertex buffer dirty mask and resolved host views + index buffer
    /// cache to avoid redundant `IASet*` and `shadow::find_any` lookups.
    vb_dirty_mask: u32,
    ib_dirty: bool,
    host_vb_mask: u32,
    host_vb_views: [D3D12_VERTEX_BUFFER_VIEW; 32],
    host_vb_epoch: u64,
    host_ib_epoch: u64,
    host_ib_valid: bool,
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, slot_mask, contents) → first
    /// dynamic slot. Dense `0..n` tables use `slot_mask = u64::MAX`.
    fresh_tables: std::collections::HashMap<(u64, u32, u64, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Reusable flat arena for `FreshTable` packed descriptor words (cleared in lockstep with `fresh_tables`).
    fresh_words: Vec<[u32; 3]>,
    /// Reusable overflow chain for `FreshTable` readers beyond the 1 inline slot: `(entry, next_idx)`.
    fresh_ready_overflow: Vec<(FreshReader, u32)>,
    /// Per-list 4 KiB page dedup for direct shadow CBV refreshes (`port_cbv`).
    cbv_refresh_epoch: (u64, u64),
    cbv_pages: std::collections::HashSet<(usize, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released. Inline up to 8 chunks
    /// (4,096 slots) to eliminate per-submit `mi_malloc_aligned` churn.
    dynamic: Few<(usize, u32, u32), 8>,
    /// Shared read-only dynamic tables pinned by this list (`VICTORY_SHARE_TABLES=1`),
    /// released on `tables_done()` or `Drop`.
    shared_held: Vec<std::sync::Arc<SharedTable>>,
    /// Fence-gated `Zone2Slab` chunks pinned by this list for cached tables from
    /// the per-worker TLS `FrameTableCache` (`VICTORY_TABLE_CACHE`); moved into
    /// `DetachedTables` on submit and released only after GPU completion.
    frame_slabs_held: InlineSlabs,
    /// 1-entry fast check `(Arc::as_ptr, slab_gen)` avoiding duplicate `Arc::clone`
    /// when consecutive draws hit tables in the same active slab.
    last_frame_slab: (usize, u64),
    /// Per-list bump slab of dynamic descriptor slots `(heap_ptr, next_slot, remaining)`
    /// carved from `HostHeap::dynamic` in 128-slot chunks to avoid taking the
    /// global `HostHeap::next` mutex on every table (~9.5k/frame -> ~500/frame).
    dynamic_slab: Option<(usize, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// Cached `(raw ID3D12Resource ptr, GPU VA base)` for scratch buffers so
    /// `constant_at_known` avoids 13k+ `GetGPUVirtualAddress()` COM calls/frame.
    scratch_base: (usize, u64),
    /// Cached `(view_heap_handle, recording, strides_gpu)` for `State::heap_buffers`
    /// so repeated `SLOT_STRIDES` draws in the same recording skip heap scans.
    heap_buf_cache: Option<(usize, u64, u64)>,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed_into`]
    /// (0: it has none yet).
    recording: u64,
    /// Single-word dirty mask (`BIND_DIRTY_*`) enabling O(1) fast return in
    /// `State::bind` when PSO, heaps, root args, and targets did not change
    /// between back-to-back draws, plus a root-constants-only fast path when
    /// only `BIND_DIRTY_CONSTS` is set.
    bind_dirty: u32,
    last_bind_p: usize,
    last_bind_compute: bool,
    last_bind_list_epoch: u64,
    last_bind_write_epoch: u64,
    last_bind_gpu_wgen: u64,
    last_bind_frame: u64,
    last_bind_depth_hit: bool,
    last_bind_consts_fast_ok: bool,
    last_bind_const_stage_mask: u8,
    last_stage_tables: [(u8, u32); 16],
    last_stage_ends: [u8; 8],
}

impl Default for State {
    fn default() -> Self {
        Self {
            direct_srv: None,
            srv_readable: None,
            reset_gen: 0,
            pipeline: 0,
            heaps: [0; 2],
            heap_bounds: [(0, 0); 2],
            graphics: Vec::new(),
            compute: Vec::new(),
            vertex: [VertexView::default(); 32],
            index: IndexView::default(),
            targets: Vec::new(),
            depth: 0,
            depth_state: 0,
            topology: 0,
            topology_set: false,
            target_handles: Vec::new(),
            depth_handle: 0,
            targets_set: false,
            incompatible_depth_target: false,
            host_targets: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            blend: None,
            stencil: None,
            depth_bounds: None,
            ff_dirty: 0,
            host_topology: None,
            host_viewports: Vec::new(),
            host_viewports_set: false,
            host_scissors: Vec::new(),
            host_scissors_set: false,
            host_blend: None,
            host_stencil: None,
            host_depth_bounds: None,
            window: None,
            batch: None,
            fenced: false,
            list_skipped: false,
            stage_dirty: 0,
            dirty_uav_tracked: false,
            dirty_uav_tex_len: 0,
            dirty_uav_buf_len: 0,
            dirty_uav_tex: [0; UAV_TRACK_CAP],
            dirty_uav_buf: [(0, 0); UAV_TRACK_CAP],
            #[cfg(feature = "diagnostics")]
            user: Vec::new(),
            ambient_tables: Vec::new(),
            host_pipeline: 0,
            host_roots: [0; 2],
            host_root_val: [[(0, 0); 16]; 2],
            host_root_consts: std::array::from_fn(|_| std::array::from_fn(|_| RootConstsSlot::default())),
            vb_dirty_mask: 0,
            ib_dirty: false,
            host_vb_mask: 0,
            host_vb_views: [D3D12_VERTEX_BUFFER_VIEW::default(); 32],
            host_vb_epoch: 0,
            host_ib_epoch: 0,
            host_ib_valid: false,
            host_heaps: [0; 2],
            host_heaps_set: false,
            fresh_tables: Default::default(),
            fresh_words: Vec::new(),
            fresh_ready_overflow: Vec::new(),
            cbv_refresh_epoch: (0, 0),
            cbv_pages: Default::default(),
            dynamic: Few::default(),
            shared_held: Vec::new(),
            frame_slabs_held: InlineSlabs::default(),
            last_frame_slab: (0, 0),
            dynamic_slab: None,
            root_srv_slots: Default::default(),
            root_uav_slots: Default::default(),
            tables_gone: false,
            scratch_base: (0, 0),
            heap_buf_cache: None,
            recording: 0,
            bind_dirty: BIND_DIRTY_ALL,
            last_bind_p: 0,
            last_bind_compute: false,
            last_bind_list_epoch: 0,
            last_bind_write_epoch: 0,
            last_bind_gpu_wgen: 0,
            last_bind_frame: u64::MAX,
            last_bind_depth_hit: false,
            last_bind_consts_fast_ok: false,
            last_bind_const_stage_mask: 0,
            last_stage_tables: [(0, 0); 16],
            last_stage_ends: [0; 8],
        }
    }
}

/// Dynamic descriptor slots and shared tables detached from a submitted list's
/// [`State`] so they stay pinned until GPU completion / `bury_lag`, while
/// keeping [`State`] and all its heap container capacities warm on the `List`.
#[derive(Default)]
pub(crate) struct DetachedTables {
    dynamic: Few<(usize, u32, u32), 8>,
    shared_held: Vec<std::sync::Arc<SharedTable>>,
    frame_slabs_held: InlineSlabs,
}

impl DetachedTables {
    pub(crate) fn tables_done(&mut self) {
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
            self.dynamic.clear();
        }
        if !self.shared_held.is_empty() {
            self.shared_held.clear();
        }
        if !self.frame_slabs_held.is_empty() {
            self.frame_slabs_held.clear();
        }
        crate::host::flush_retired_tls();
    }
}

impl Drop for DetachedTables {
    fn drop(&mut self) {
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
        }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.dynamic_slab = None;
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
        }
    }
}

impl State {
    const DYNAMIC_SLAB: u32 = 512;

    #[inline]
    fn cur_reset_gen(&self) -> u32 {
        if self.reset_gen == 0 { 1 } else { self.reset_gen }
    }

    /// Moves only the GPU-in-flight dynamic descriptor slots and shared tables
    /// out into [`DetachedTables`], resetting all other state in-place while
    /// keeping container capacities warm on the `List` and dropping every
    /// `Window`/`Batch`/`RootSlot` reference immediately.
    pub(crate) fn take_detached_tables(&mut self) -> DetachedTables {
        self.dynamic_slab = None;
        let dynamic = if self.dynamic.is_empty() {
            Few::default()
        } else {
            std::mem::take(&mut self.dynamic)
        };
        let shared_held = if self.shared_held.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut self.shared_held)
        };
        let frame_slabs_held = if self.frame_slabs_held.is_empty() {
            InlineSlabs::default()
        } else {
            self.frame_slabs_held.take_preserving_overflow_cap()
        };
        self.last_frame_slab = (0, 0);
        self.reset_preserving_capacity(std::ptr::null());
        DetachedTables {
            dynamic,
            shared_held,
            frame_slabs_held,
        }
    }

    #[inline]
    fn pin_frame_slab(&mut self, slab: &std::sync::Arc<crate::descriptor::host::Zone2Slab>) {
        let tag = (std::sync::Arc::as_ptr(slab) as usize, slab.slab_gen());
        if self.last_frame_slab == tag {
            return;
        }
        self.last_frame_slab = tag;
        if !self.frame_slabs_held.contains_ptr(slab) {
            self.frame_slabs_held.push(std::sync::Arc::clone(slab));
        }
    }

    fn alloc_dynamic(
        &mut self,
        heap_ptr: usize,
        host: &crate::descriptor::host::HostHeap,
        n: u32,
    ) -> Option<u32> {
        if let Some((slab_heap, next, rem)) = &mut self.dynamic_slab
            && *slab_heap == heap_ptr
            && *rem >= n
        {
            let first = *next;
            *next += n;
            *rem -= n;
            return Some(first);
        }
        if n <= Self::DYNAMIC_SLAB
            && let Some(base) = host.dynamic(Self::DYNAMIC_SLAB)
        {
            self.dynamic.push((heap_ptr, base, Self::DYNAMIC_SLAB));
            self.dynamic_slab = Some((heap_ptr, base + n, Self::DYNAMIC_SLAB - n));
            return Some(base);
        }
        let first = host.dynamic(n)?;
        self.dynamic.push((heap_ptr, first, n));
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
        if self.tables_gone
            && self.dynamic.is_empty()
            && self.shared_held.is_empty()
            && self.frame_slabs_held.is_empty()
        {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        self.dynamic_slab = None;
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
            self.dynamic.clear();
        }
        self.shared_held.clear();
        self.frame_slabs_held.clear();
        self.last_frame_slab = (0, 0);
        self.fresh_tables.clear();
        self.fresh_words.clear();
        self.fresh_ready_overflow.clear();
        self.cbv_pages.clear();
        self.cbv_refresh_epoch = (0, 0);
        self.scratch_base = (0, 0);
        self.heap_buf_cache = None;
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.bind_dirty = BIND_DIRTY_ALL;
        self.last_bind_p = 0;
        self.last_bind_consts_fast_ok = false;
        crate::host::flush_retired_tls();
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
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// Cached host root 32-bit constants for one root parameter (up to 64 dwords).
struct RootConstsSlot {
    len: u8,
    values: [u32; 64],
}

impl Default for RootConstsSlot {
    fn default() -> Self {
        Self { len: 0, values: [0; 64] }
    }
}

/// A root SRV or UAV's dynamic slot in a list, the host copy it shows, the
/// `list.write_epoch()` at which `shadow.refresh` was last recorded, and its
/// 16-byte alignment bias `(offset & 15) as u8`.
struct RootSlot {
    index: u32,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    refresh_epoch: u64,
    bias: u8,
}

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

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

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
/// ([`State::heap_buffers`]), by slot.
#[cfg(test)]
#[derive(Default)]
struct HeapRanges<T>(Vec<Option<(T, u64, u64)>>);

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
/// Per-copy incrementally maintained span across all active heap slots.
/// Updating or removing a slot touches ONLY its own copy (typically ~5 slots)
/// instead of rescanning all 80,000 slots across all 16 parts every frame.
struct CopySpans {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// Active `slot -> (from, to)` entries referencing this copy.
    slots: crate::host::ByCopy<(u64, u64)>,
    /// Cached union `(min_from, max_to)` across `slots`.
    merged: (u64, u64),
    /// True only when a boundary slot was removed/shrunk and `merged` needs recompute.
    dirty: bool,
}

impl CopySpans {
    fn new(shadow: std::sync::Arc<crate::shadow::Shadow>) -> Self {
        Self {
            shadow,
            slots: Default::default(),
            merged: (u64::MAX, 0),
            dirty: false,
        }
    }

    #[inline]
    fn insert_slot(&mut self, slot: u32, from: u64, to: u64) -> bool {
        let prev = self.slots.insert(slot as usize, (from, to));
        if let Some((old_from, old_to)) = prev
            && !self.dirty
            && (old_from <= self.merged.0 || old_to >= self.merged.1)
        {
            if from <= old_from && to >= old_to {
                // Strictly widened or kept the boundary: no rescan needed!
                self.merged.0 = self.merged.0.min(from);
                self.merged.1 = self.merged.1.max(to);
                return false;
            }
            self.dirty = true;
            return true;
        }
        if !self.dirty {
            self.merged.0 = self.merged.0.min(from);
            self.merged.1 = self.merged.1.max(to);
        }
        false
    }

    /// Removes `slot`. Returns `(now_empty, became_dirty)`.
    #[inline]
    fn remove_slot(&mut self, slot: u32) -> (bool, bool) {
        let Some((old_from, old_to)) = self.slots.remove(&(slot as usize)) else {
            return (self.slots.is_empty(), false);
        };
        if self.slots.is_empty() {
            self.merged = (u64::MAX, 0);
            self.dirty = false;
            return (true, false);
        }
        if !self.dirty && (old_from <= self.merged.0 || old_to >= self.merged.1) {
            self.dirty = true;
            return (false, true);
        }
        (false, false)
    }

    #[inline]
    fn recompute_if_dirty(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        let mut lo = u64::MAX;
        let mut hi = 0u64;
        for &(f, t) in self.slots.values() {
            lo = lo.min(f);
            hi = hi.max(t);
        }
        self.merged = (lo, hi);
    }
}

/// let go starts afresh (codec-d/cool_fox c64fc9b4).
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    /// Per-slot lightweight record `(copy_key, from, to)` (no per-slot `Arc` clone/drop).
    slot_info: Vec<Option<(usize, u64, u64)>>,
    /// Bitset of occupied indices in `slot_info` (1 bit/slot, ~155 KiB for 1M slots)
    /// so `prune_stale_in_part` skips empty slots without striding 24 MB of `slot_info`.
    active_bits: Vec<u64>,
    /// Per-slot last mirrored descriptor record key and whether it was a UAV.
    slot_meta: Vec<(u64, bool)>,
    /// Active copies and their incrementally maintained spans.
    copies: crate::host::ByCopy<CopySpans>,
    /// Copy keys whose boundary shrunk since the last `flush_dirty`.
    dirty_copies: Vec<usize>,
    /// Total active buffer-view slots tracked.
    active_views: u32,
    /// Last `shadow::buffers_removed()` generation at which `copies` had zero removed shadows.
    last_removed_gen: u64,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
}

impl BufferSweep {
    fn clear_all(&mut self) {
        self.slot_info.clear();
        self.active_bits.clear();
        self.slot_meta.clear();
        self.copies.clear();
        self.dirty_copies.clear();
        self.active_views = 0;
    }

    #[inline]
    fn set_active_bit(&mut self, idx: usize, active: bool) {
        let wi = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if active {
            if wi >= self.active_bits.len() {
                self.active_bits.resize(wi + 1, 0);
            }
            self.active_bits[wi] |= bit;
        } else if let Some(w) = self.active_bits.get_mut(wi) {
            *w &= !bit;
        }
    }

    #[inline]
    fn has_slot(&self, slot: u32) -> bool {
        self.slot_info.get(slot as usize).is_some_and(Option::is_some)
    }

    #[inline]
    fn meta(&self, slot: u32) -> (u64, bool) {
        self.slot_meta.get(slot as usize).copied().unwrap_or((0, false))
    }

    #[inline]
    fn cached_range(&self, slot: u32) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
        let (key, from, to) = self.slot_info.get(slot as usize).copied().flatten()?;
        let entry = self.copies.get(&key)?;
        Some((entry.shadow.clone(), from, to))
    }

    #[inline]
    fn slot_alive(&self, slot: u32, dead: Option<&crate::host::ByCopy<()>>) -> bool {
        let Some((key, _, _)) = self.slot_info.get(slot as usize).copied().flatten() else {
            return false;
        };
        dead.is_none_or(|d| !d.contains_key(&key))
    }

    /// Evicts only slots in `part` whose title record or live status no longer matches,
    /// or that are now covered by a draw's descriptor table (`copied_tabled`), keeping
    /// live unchanged slots intact so `for_each_buffer_slot_of_not_in` skips them in O(1)/word.
    fn prune_stale_in_part(
        &mut self,
        part: u32,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        picked_on: bool,
        dead_copies: Option<&crate::host::ByCopy<()>>,
        unordered: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    ) -> u64 {
        const { assert!(HEAP_ROUND == 16) };
        let part_mask = 0x0001_0001_0001_0001u64 << (part & 15);
        let len = self.slot_info.len();
        let mut skipped = 0u64;
        for wi in 0..self.active_bits.len() {
            let mut word = self.active_bits[wi] & part_mask;
            if word == 0 {
                continue;
            }
            let base = wi << 6;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                word &= word - 1;
                let idx = base + tz;
                if idx >= len {
                    break;
                }
                let Some((old_key, from, to)) = self.slot_info[idx] else {
                    self.active_bits[wi] &= !(1u64 << tz);
                    continue;
                };
                let tabled = host.copied_tabled(idx as u32, frame);
                let (expected, was_uav) = self.slot_meta.get(idx).copied().unwrap_or((0, false));
                let shadow_alive = !tabled && dead_copies.is_none_or(|d| !d.contains_key(&old_key));
                let still_valid = shadow_alive
                    && expected != 0
                    && heap
                        .handle(idx as u32)
                        .is_some_and(|h| host.quick_record_matches(idx as u32, h, expected));
                if still_valid {
                    if was_uav
                        && picked_on
                        && let Some(entry) = self.copies.get(&old_key)
                    {
                        unordered.push((entry.shadow.clone(), from, to));
                    }
                    skipped += 1;
                } else {
                    self.slot_info[idx] = None;
                    self.active_bits[wi] &= !(1u64 << tz);
                    if let Some(m) = self.slot_meta.get_mut(idx) {
                        *m = (0, false);
                    }
                    self.active_views = self.active_views.saturating_sub(1);
                    if let Some(entry) = self.copies.get_mut(&old_key) {
                        let (empty, became_dirty) = entry.remove_slot(idx as u32);
                        if empty {
                            self.copies.remove(&old_key);
                        } else if became_dirty {
                            self.dirty_copies.push(old_key);
                        }
                    }
                }
            }
        }
        skipped
    }

    fn set(
        &mut self,
        slot: u32,
        range: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
        record_key: u64,
        is_uav: bool,
    ) {
        crate::phase2_prof::inc(crate::phase2_prof::c::SWEEP_SET_CALLS);
        let sidx = slot as usize;
        if range.is_some() && sidx >= self.slot_meta.len() {
            self.slot_meta.resize(sidx + 1, (0, false));
        }
        if let Some(m) = self.slot_meta.get_mut(sidx) {
            *m = if range.is_some() { (record_key, is_uav) } else { (0, false) };
        }
        let old = self.slot_info.get(sidx).copied().flatten();
        match (old, range) {
            (None, None) => {
                crate::phase2_prof::inc(crate::phase2_prof::c::SWEEP_SET_NOOP);
            }
            (Some((ok, of, ot)), Some((ns, nf, nt))) if ok == std::sync::Arc::as_ptr(&ns) as usize && of == nf && ot == nt => {
                crate::phase2_prof::inc(crate::phase2_prof::c::SWEEP_SET_NOOP);
            }
            (old_opt, new_opt) => {
                if new_opt.is_some() && sidx >= self.slot_info.len() {
                    self.slot_info.resize(sidx + 1, None);
                }
                let new_key_opt = new_opt.as_ref().map(|(ns, _, _)| std::sync::Arc::as_ptr(ns) as usize);
                if let Some((ok, _, _)) = old_opt
                    && new_key_opt != Some(ok)
                    && let Some(entry) = self.copies.get_mut(&ok)
                {
                    let (empty, became_dirty) = entry.remove_slot(slot);
                    if empty {
                        self.copies.remove(&ok);
                    } else if became_dirty {
                        self.dirty_copies.push(ok);
                    }
                }
                match (old_opt, new_opt) {
                    (None, Some((ns, nf, nt))) => {
                        let nk = std::sync::Arc::as_ptr(&ns) as usize;
                        self.slot_info[sidx] = Some((nk, nf, nt));
                        self.set_active_bit(sidx, true);
                        self.active_views += 1;
                        let entry = self.copies.entry(nk).or_insert_with(|| CopySpans::new(ns));
                        if entry.insert_slot(slot, nf, nt) {
                            self.dirty_copies.push(nk);
                        }
                    }
                    (Some(_), Some((ns, nf, nt))) => {
                        let nk = std::sync::Arc::as_ptr(&ns) as usize;
                        self.slot_info[sidx] = Some((nk, nf, nt));
                        self.set_active_bit(sidx, true);
                        let entry = self.copies.entry(nk).or_insert_with(|| CopySpans::new(ns));
                        if entry.insert_slot(slot, nf, nt) {
                            self.dirty_copies.push(nk);
                        }
                    }
                    (Some(_), None) => {
                        self.slot_info[sidx] = None;
                        self.set_active_bit(sidx, false);
                        self.active_views = self.active_views.saturating_sub(1);
                    }
                    (None, None) => {}
                }
            }
        }
    }

    fn flush_dirty(&mut self) -> u32 {
        let mut recomp = 0u64;
        for key in self.dirty_copies.drain(..) {
            if let Some(entry) = self.copies.get_mut(&key)
                && entry.dirty
            {
                entry.recompute_if_dirty();
                recomp += 1;
            }
        }
        crate::phase2_prof::inc_by(crate::phase2_prof::c::SWEEP_DIRTY_RECOMP, recomp);
        self.active_views
    }
}

#[cfg(test)]
impl<T> HeapRanges<T> {
    #[cfg(test)]
    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let _ = self.replace(slot, range);
    }

    fn replace(&mut self, slot: u32, range: Option<(T, u64, u64)>) -> Option<(T, u64, u64)> {
        let slot = slot as usize;
        if range.is_none() && slot >= self.0.len() {
            return None;
        }
        if slot >= self.0.len() {
            self.0.resize_with(slot + 1, || None);
        }
        std::mem::replace(&mut self.0[slot], range)
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    #[cfg(test)]
    fn forget_part(&mut self, part: u32, parts: u32) {
        self.0.iter_mut().skip(part as usize).step_by(parts as usize).for_each(|r| *r = None);
    }

    #[allow(dead_code)]
    fn part_ranges(&self, part: u32, parts: u32) -> impl Iterator<Item = &(T, u64, u64)> {
        self.0.iter().skip(part as usize).step_by(parts as usize).flatten()
    }

    #[cfg(test)]
    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.0.iter().flatten()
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
        let mut ranges = HeapRanges(Vec::new());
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
                assert!(ranges.0[slot as usize].is_none(), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    #[test]
    fn copy_spans_incremental_merge_and_clear() {
        let mut active = 0u16;
        let mut parts = [(u64::MAX, 0u64); HEAP_ROUND as usize];
        let mut merged = (u64::MAX, 0u64);
        let expand = |active: &mut u16, parts: &mut [(u64, u64); HEAP_ROUND as usize], merged: &mut (u64, u64), p: usize, f: u64, t: u64| {
            let bit = 1u16 << p;
            if *active & bit == 0 {
                *active |= bit;
                parts[p] = (f, t);
            } else {
                parts[p].0 = parts[p].0.min(f);
                parts[p].1 = parts[p].1.max(t);
            }
            merged.0 = merged.0.min(f);
            merged.1 = merged.1.max(t);
        };
        expand(&mut active, &mut parts, &mut merged, 2, 100, 300);
        expand(&mut active, &mut parts, &mut merged, 5, 50, 200);
        expand(&mut active, &mut parts, &mut merged, 2, 120, 450);
        assert_eq!(merged, (50, 450));
        // Clear part 5 -> merged should tighten to part 2's (100, 450).
        active &= !(1u16 << 5);
        parts[5] = (u64::MAX, 0);
        let (mut lo, mut hi, mut m) = (u64::MAX, 0u64, active);
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            m &= m - 1;
            lo = lo.min(parts[p].0);
            hi = hi.max(parts[p].1);
        }
        assert_eq!((lo, hi), (100, 450));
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
        let (mut table, mut slots) = (HashMap::new(), HeapRanges(Vec::new()));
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

fn next_texture_recheck(unchanged_looks: u8, changed_in_place: bool) -> Option<(u8, u64)> {
    let next = usize::from(unchanged_looks) + 1;
    if let Some(&wait) = RECHECK_FRAMES.get(next) {
        Some((next as u8, wait))
    } else {
        changed_in_place.then_some((unchanged_looks, RECHECK_FRAMES[RECHECK_FRAMES.len() - 1]))
    }
}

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

/// Whether, with the card full, a texture whose slot shows another one no
/// smaller is made anyway, to take its place
/// (`crate::descriptor::host::HostHeap::texture_slot_swaps`;
/// `VICTORY_SWAP_WHEN_FULL=0`: no).
fn swap_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWAP_WHEN_FULL").is_none_or(|v| v != "0"))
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
        roots.resize_with(slot + 1, || Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed (or retained in place for Port 1).
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> crate::host::aside::AsideResult {
    let _p2_hbp = crate::phase2_prof::span(crate::phase2_prof::t::HBP_TOTAL);
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let changed = {
        let _p2_chg = crate::phase2_prof::span(crate::phase2_prof::t::HBP_CHANGES);
        host.buffer_changes()
    };
    let all = kept.passes == 0 || (kept.passes.is_multiple_of(HEAP_ROUND) && !heap_spread());
    let spread = !all && heap_spread();
    crate::phase2_prof::inc(if all {
        crate::phase2_prof::c::HBP_PASS_ALL
    } else if spread {
        crate::phase2_prof::c::HBP_PASS_SPREAD
    } else {
        crate::phase2_prof::c::HBP_PASS_CHANGED
    });
    let mut unordered = Vec::new();
    let picked_on = crate::picked::on();
    let part = (kept.passes % HEAP_ROUND) as u32;
    let removed_gen = crate::shadow::buffers_removed();
    let dead_copies: Option<crate::host::ByCopy<()>> = if all {
        None
    } else if removed_gen != kept.last_removed_gen {
        let mut dead = crate::host::ByCopy::default();
        for (&k, entry) in &kept.copies {
            if entry.shadow.is_removed() {
                dead.insert(k, ());
            }
        }
        if dead.is_empty() {
            kept.last_removed_gen = removed_gen;
            None
        } else {
            Some(dead)
        }
    } else {
        None
    };
    let slots = {
        let _p2_sl = crate::phase2_prof::span(crate::phase2_prof::t::HBP_SLOTS);
        let mut skipped = 0u64;
        let all_slots = if all {
            kept.clear_all();
            kept.last_removed_gen = removed_gen;
            Some(host.buffer_slots())
        } else {
            if spread {
                skipped += kept.prune_stale_in_part(
                    part,
                    heap,
                    host,
                    frame,
                    picked_on,
                    dead_copies.as_ref(),
                    &mut unordered,
                );
            }
            None
        };
        let mut slots = Vec::new();
        if let Some(all_slots) = all_slots {
            for index in all_slots {
                if host.copied_tabled(index, frame) {
                    skipped += 1;
                } else {
                    slots.push(index);
                }
            }
        } else {
            let part_len = if spread {
                host.for_each_buffer_slot_of_not_in::<{ HEAP_ROUND as usize }>(
                    part as usize,
                    &kept.active_bits,
                    |index| {
                        if host.copied_tabled(index, frame) {
                            skipped += 1;
                        } else {
                            slots.push(index);
                        }
                    },
                );
                slots.len()
            } else {
                0
            };
            let mut changed_kept = 0usize;
            let dead_ref = dead_copies.as_ref();
            for index in changed {
                if host.copied_tabled(index, frame) {
                    if kept.has_slot(index) {
                        kept.set(index, None, 0, false);
                    }
                    skipped += 1;
                    continue;
                }
                let (expected_key, was_uav) = kept.meta(index);
                if expected_key != 0
                    && kept.slot_alive(index, dead_ref)
                    && heap
                        .handle(index)
                        .is_some_and(|h| host.quick_record_matches(index, h, expected_key))
                {
                    if was_uav
                        && picked_on
                        && let Some(r) = kept.cached_range(index)
                    {
                        unordered.push(r);
                    }
                    skipped += 1;
                    continue;
                }
                slots.push(index);
                changed_kept += 1;
            }
            if part_len > 0 && changed_kept > 0 {
                slots.sort_unstable();
                slots.dedup();
            }
        }
        if skipped > 0 {
            crate::phase2_prof::inc_by(crate::phase2_prof::c::HBP_SLOTS_SKIP_TABLED, skipped);
        }
        slots
    };
    crate::phase2_prof::inc_by(crate::phase2_prof::c::HBP_SLOTS_SCANNED, slots.len() as u64);
    kept.passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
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
        let handle = heap.handle(index)?;
        let rkey = crate::descriptor::record_key(handle);
        let view = {
            let _p2_m = crate::phase2_prof::span(crate::phase2_prof::t::HBP_MIRROR);
            host.mirror(index, handle, true)?
        };
        crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_MIRRORED);
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = {
            let _p2_bc = crate::phase2_prof::span(crate::phase2_prof::t::HBP_BUF_COPY);
            crate::descriptor::host::buffer_copy(&view)?
        };
        crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_COPIED);
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = picked_on && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), rkey, written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    if !parts.is_empty() {
        let _p2_sl = crate::phase2_prof::span(crate::phase2_prof::t::HBP_SLOTS);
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
    }
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        match shows {
            Some((range, rkey, written)) => {
                if written {
                    unordered.push(range.clone());
                }
                kept.set(index, Some(range), rkey, written);
            }
            None => {
                kept.set(index, None, 0, false);
            }
        }
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover (incrementally maintained
    // per copy without rescanning all slots or rebuilding HashMaps every frame).
    let views = {
        let _p2_sp = crate::phase2_prof::span(crate::phase2_prof::t::HBP_SPANS);
        kept.flush_dirty()
    };
    let active_copies = kept.copies.len();
    crate::phase2_prof::inc_by(crate::phase2_prof::c::HBP_SPANS_BUILT, active_copies as u64);
    // Memory that is not write-watched is copied whole by every refresh.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut refreshes = Vec::with_capacity(active_copies / 4);
    let mut in_place = Vec::with_capacity(active_copies);
    let mut bytes = 0u64;
    let mut next_unwatched = (every > 1).then(std::collections::HashMap::new);
    for entry in kept.copies.values() {
        if entry.slots.is_empty() {
            continue;
        }
        let (from, to) = entry.merged;
        bytes += to.saturating_sub(from);
        let shadow = &entry.shadow;
        if shadow.in_place() {
            in_place.push(shadow.clone());
            continue;
        }
        if let Some(ref mut next) = next_unwatched
            && shadow.unwatched()
        {
            let id = shadow.id();
            if let Some(&(last, low, high)) = kept.unwatched.get(&id)
                && frame >= last
                && frame - last < every
                && low <= from
                && to <= high
            {
                next.insert(id, (last, low, high));
                continue;
            }
            next.insert(id, (frame, from, to));
        }
        refreshes.push((shadow.clone(), from, to.min(from + shadow.left(from))));
    }
    if let Some(next) = next_unwatched {
        kept.unwatched = next;
    } else if !kept.unwatched.is_empty() {
        kept.unwatched.clear();
    }
    let run_holes = kept.passes.is_multiple_of(8);
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    if run_holes {
        let _p2_ho = crate::phase2_prof::span(crate::phase2_prof::t::HBP_HOLES);
        crate::watch::look_at_holes();
    }
    crate::phase2_prof::flush_tls();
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
            copies = active_copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    crate::host::aside::AsideResult { refreshes, in_place }
}

#[inline]
fn map_host_topology(topology: u32) -> i32 {
    match topology {
        RECTANGLES => 4,
        TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
            once!(topology, "console topology drawn as a triangle list");
            4
        }
        t => t as i32,
    }
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.reset_preserving_capacity(pipeline);
    }

    /// Full reset releasing all retained heap capacities (used under
    /// `emergency_pressure()` before parking a list in `thin::BACKS`).
    pub(crate) fn reset_cold(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// Resets all draw state in-place while preserving heap capacities of
    /// `fresh_tables`, `fresh_words`, `fresh_ready_overflow`, `cbv_pages`,
    /// `root_*_slots`, `graphics`, `compute`, `targets`, `direct_srv`, and
    /// `srv_readable`. Drops `window`, `batch`, and `root_*_slots` entries so
    /// zero `ID3D12Resource` or `Arc<Shadow>` refs remain retained.
    pub(crate) fn reset_preserving_capacity(&mut self, pipeline: This) {
        self.dynamic_slab = None;
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
            self.dynamic.clear();
        }
        self.shared_held.clear();
        self.frame_slabs_held.clear();
        self.last_frame_slab = (0, 0);
        let next = self.reset_gen.max(1).wrapping_add(1);
        if next == 0 {
            if let Some(c) = self.direct_srv.as_mut() {
                c.fill(DirectSrvEntry::default());
            }
            if let Some(c) = self.srv_readable.as_mut() {
                c.fill(SrvReadableEntry::default());
            }
            self.reset_gen = 1;
        } else {
            self.reset_gen = next;
        }
        self.pipeline = pipeline as usize;
        self.heaps = [0; 2];
        self.heap_bounds = [(0, 0); 2];
        self.graphics.clear();
        self.compute.clear();
        self.vertex = [VertexView::default(); 32];
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        self.target_handles.clear();
        self.depth_handle = 0;
        self.targets_set = false;
        self.incompatible_depth_target = false;
        self.host_targets = None;
        self.viewports.clear();
        self.scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.ff_dirty = 0;
        self.host_topology = None;
        self.host_viewports.clear();
        self.host_viewports_set = false;
        self.host_scissors.clear();
        self.host_scissors_set = false;
        self.host_blend = None;
        self.host_stencil = None;
        self.host_depth_bounds = None;
        self.window = None;
        self.batch = None;
        self.fenced = false;
        self.list_skipped = false;
        self.stage_dirty = 0;
        self.dirty_uav_tracked = false;
        self.dirty_uav_tex_len = 0;
        self.dirty_uav_buf_len = 0;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        self.host_pipeline = 0;
        self.clear_host_roots(None);
        self.vb_dirty_mask = 0;
        self.ib_dirty = false;
        self.host_vb_mask = 0;
        self.host_vb_epoch = 0;
        self.host_ib_epoch = 0;
        self.host_ib_valid = false;
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.fresh_tables.clear();
        self.fresh_words.clear();
        self.fresh_ready_overflow.clear();
        self.cbv_refresh_epoch = (0, 0);
        self.cbv_pages.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = false;
        self.scratch_base = (0, 0);
        self.heap_buf_cache = None;
        self.recording = 0;
        self.bind_dirty = BIND_DIRTY_ALL;
        self.last_bind_p = 0;
        self.last_bind_compute = false;
        self.last_bind_list_epoch = 0;
        self.last_bind_write_epoch = 0;
        self.last_bind_gpu_wgen = 0;
        self.last_bind_frame = u64::MAX;
        self.last_bind_depth_hit = false;
        self.last_bind_consts_fast_ok = false;
        self.last_bind_const_stage_mask = 0;
    }

    /// Pure topology state update: records the title's topology and sets or
    /// clears `FF_TOPOLOGY` against `host_topology` without touching the list.
    #[inline]
    fn update_topology(&mut self, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = map_host_topology(topology);
        if bind_cache_on() && self.host_topology == Some(host) {
            self.ff_dirty &= !FF_TOPOLOGY;
        } else {
            self.ff_dirty |= FF_TOPOLOGY;
        }
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]). Deferred to `prepare_for` (`flush_fixed_function`)
    /// via `Rec::raw()` so redundant calls are filtered and held barriers are
    /// never flushed prematurely.
    pub(crate) fn set_topology(&mut self, _list: &HostList, topology: u32) {
        self.update_topology(topology);
    }

    #[inline]
    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let next = pipeline as usize;
        if self.pipeline != next {
            self.pipeline = next;
            self.bind_dirty |= BIND_DIRTY_PSO;
        }
    }

    #[inline]
    fn clear_host_roots(&mut self, which: Option<usize>) {
        self.bind_dirty |= BIND_DIRTY_EXTERNAL;
        match which {
            Some(c) => {
                self.host_roots[c] = 0;
                self.host_root_val[c] = [(0, 0); 16];
                for entry in &mut self.host_root_consts[c] {
                    entry.len = 0;
                }
            }
            None => {
                self.host_roots = [0; 2];
                self.host_root_val = [[(0, 0); 16]; 2];
                for side in &mut self.host_root_consts {
                    for entry in side {
                        entry.len = 0;
                    }
                }
            }
        }
    }

    /// Checks whether the interned `root_id` differs from the currently bound
    /// host root signature on the graphics (`compute == false`) or compute
    /// (`compute == true`) side. When equal (and non-zero), elides both
    /// `Set*RootSignature` and `clear_host_roots` so cached root constants and
    /// root descriptors survive across PSOs sharing an interned root layout.
    #[inline(always)]
    fn should_bind_root_sig(&mut self, compute: bool, root_id: u64) -> bool {
        let c = usize::from(compute);
        if root_id != 0 && self.host_roots[c] == root_id {
            return false;
        }
        self.clear_host_roots(Some(c));
        self.host_roots[c] = root_id;
        true
    }

    #[inline(always)]
    fn root_val_hit(&mut self, compute: bool, param: u32, kind: u8, val: u64) -> bool {
        let p = param as usize;
        if p < 16 {
            let slot = &mut self.host_root_val[usize::from(compute)][p];
            if *slot == (kind, val) {
                return true;
            }
            *slot = (kind, val);
            if p < 8 {
                self.host_root_consts[usize::from(compute)][p].len = 0;
            }
        }
        false
    }

    /// Returns `true` when host root constants for `(compute, param)` already
    /// hold `values` verbatim, eliding `Set*Root32BitConstants` completely.
    /// On mismatch, updates the cached prefix and uploads full `(0, dwords)`
    /// (avoiding partial-offset root constant updates on `amdxc64`).
    #[inline(always)]
    fn root_consts_hit(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        let p = param as usize;
        let len = values.len();
        let c = usize::from(compute);
        if p < 8 && len <= 64 {
            let slot = &mut self.host_root_consts[c][p];
            if usize::from(slot.len) >= len && slot.values[..len] == *values {
                return true;
            }
            slot.values[..len].copy_from_slice(values);
            slot.len = slot.len.max(len as u8);
            self.host_root_val[c][p] = (0, 0);
        } else {
            if p < 8 {
                self.host_root_consts[c][p].len = 0;
            }
            if p < 16 {
                self.host_root_val[c][p] = (0, 0);
            }
        }
        false
    }

    /// Coalesces direct-shadow CBV refreshes at 4 KiB page granularity per
    /// `(shadow, list.epoch(), GPU_WRITE_GEN)` so thousands of CBVs in the same
    /// constant ring push only one `Step::Refresh` per touched page run.
    fn refresh_cbv_pages(
        &mut self,
        list: &HostList,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        size: u32,
    ) {
        refresh_cbv_pages_in(
            &mut self.cbv_refresh_epoch,
            &mut self.cbv_pages,
            list,
            shadow,
            address,
            size,
        );
    }

    /// A host compute library bound its own pipeline, root signature and heaps.
    pub(crate) fn external_compute(&mut self) {
        self.host_pipeline = 0;
        self.clear_host_roots(None);
        self.host_heaps = [usize::MAX; 2];
        self.host_heaps_set = false;
        self.heap_buf_cache = None;
        self.bind_dirty = BIND_DIRTY_ALL;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let prev = self.heaps;
        let mut next = [0usize; 2];
        let mut next_bounds = [(0u64, 0u64); 2];
        for &h in heaps {
            if !h.is_null() {
                let heap = crate::descriptor::heap(h);
                let idx = usize::from(heap.samplers());
                next[idx] = h as usize;
                next_bounds[idx] = heap.byte_bounds();
            }
        }
        self.heaps = next;
        self.heap_bounds = next_bounds;
        if prev != next {
            self.heap_buf_cache = None;
            self.bind_dirty |= BIND_DIRTY_HEAPS;
        }
    }

    #[inline(always)]
    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    #[inline]
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
        self.bind_dirty |= BIND_DIRTY_TABLES;
    }

    #[inline]
    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let roots = self.roots(compute);
        if matches!(roots.get(slot as usize), Some(Root::View(prev)) if *prev == address) {
            return;
        }
        set(roots, slot, Root::View(address));
        self.bind_dirty |= BIND_DIRTY_VIEWS;
    }

    #[inline]
    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(RootConstants::new()));
            changed = true;
        }
        if let Root::Constants(c) = &mut roots[s] {
            let start = offset as usize;
            let end = start + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            if changed || &c[start..end] != values {
                c[start..end].copy_from_slice(values);
                changed = true;
            }
        }
        if changed {
            self.bind_dirty |= BIND_DIRTY_CONSTS;
        }
    }

    #[inline]
    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, &v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx)
                && *slot != v
            {
                *slot = v;
                self.vb_dirty_mask |= 1u32 << idx;
            }
        }
    }

    #[inline]
    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let empty = VertexView::default();
        for i in 0..count as usize {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx)
                && *slot != empty
            {
                *slot = empty;
                self.vb_dirty_mask |= 1u32 << idx;
            }
        }
    }

    #[inline]
    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if self.index != next {
            self.index = next;
            self.ib_dirty = true;
        }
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
        let prev_depth_key = (self.depth, self.depth_state, self.incompatible_depth_target);
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut views: Few<(Option<&ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>), 8> =
            Few::default();
        let mut keys: Few<TargetKey, 8> = Few::default();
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
        self.incompatible_depth_target = dsv.as_ref().is_some_and(|(depth, record)| {
            let Some(depth_size) = depth_target_size(depth, record.depth_desc().as_ref()) else {
                return false;
            };
            views.iter().any(|(color, desc)| {
                color
                    .and_then(|color| color_target_size(color, desc.as_ref()))
                    .is_some_and(|size| size.0 > depth_size.0 || size.1 > depth_size.1)
            })
        });
        let dsv = if self.incompatible_depth_target {
            once!("ignoring a depth target smaller than the color target; depth-dependent draws are skipped");
            self.depth = 0;
            None
        } else {
            dsv
        };
        let dsv_key = dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key()));
        if (self.depth, self.depth_state, self.incompatible_depth_target) != prev_depth_key {
            self.bind_dirty |= BIND_DIRTY_TARGETS;
        }
        self.ff_dirty &= !FF_TARGETS;
        if bind_cache_on()
            && self
                .host_targets
                .as_ref()
                .is_some_and(|(prev_keys, prev_dsv)| &**prev_keys == &*keys && *prev_dsv == dsv_key)
        {
            return;
        }
        self.bind_dirty |= BIND_DIRTY_TARGETS;
        self.host_targets = Some((keys, dsv_key));
        const MAX_TARGETS: usize = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize;
        let mut rtv_views = [const { None }; MAX_TARGETS];
        let mut rtvs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); MAX_TARGETS];
        let mut count = 0;
        for &(texture, ref desc) in views.iter().take(MAX_TARGETS) {
            let Some(view) = host.rtv(texture, desc.as_ref()) else {
                continue;
            };
            rtvs[count] = view.handle;
            rtv_views[count] = Some(view);
            count += 1;
        }
        let dsv = dsv.and_then(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made and stay held across the call.
        unsafe {
            list.list.raw().OMSetRenderTargets(
                count as u32,
                (count != 0).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(|view| &raw const view.handle),
            )
        };
        drop(rtv_views);
        drop(dsv);
    }

    #[inline]
    fn update_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        if !viewports_eq(&self.viewports, viewports) {
            self.viewports.clear();
            self.viewports.extend_from_slice(viewports);
        }
        if bind_cache_on()
            && self.host_viewports_set
            && viewports_eq(&self.host_viewports, &self.viewports)
        {
            self.ff_dirty &= !FF_VIEWPORTS;
        } else {
            self.ff_dirty |= FF_VIEWPORTS;
        }
    }

    #[inline]
    fn update_scissors(&mut self, rects: &[RECT]) {
        if !rects_eq(&self.scissors, rects) {
            self.scissors.clear();
            self.scissors.extend_from_slice(rects);
        }
        if bind_cache_on()
            && self.host_scissors_set
            && rects_eq(&self.host_scissors, &self.scissors)
        {
            self.ff_dirty &= !FF_SCISSORS;
        } else {
            self.ff_dirty |= FF_SCISSORS;
        }
    }

    #[inline]
    fn update_blend_factor(&mut self, factor: Option<&[f32; 4]>) {
        let effective = factor.copied().unwrap_or([0.0; 4]);
        self.blend = Some(effective);
        if bind_cache_on() && self.host_blend.is_some_and(|h| f32_arr4_eq(h, effective)) {
            self.ff_dirty &= !FF_BLEND;
        } else {
            self.ff_dirty |= FF_BLEND;
        }
    }

    #[inline]
    fn update_stencil_ref(&mut self, reference: u32) {
        self.stencil = Some(reference);
        if bind_cache_on() && self.host_stencil == Some(reference) {
            self.ff_dirty &= !FF_STENCIL;
        } else {
            self.ff_dirty |= FF_STENCIL;
        }
    }

    #[inline]
    fn update_depth_bounds(&mut self, min: f32, max: f32) {
        let bounds = [min, max];
        self.depth_bounds = Some(bounds);
        if bind_cache_on() && self.host_depth_bounds.is_some_and(|h| f32_arr2_eq(h, bounds)) {
            self.ff_dirty &= !FF_DEPTH_BOUNDS;
        } else {
            self.ff_dirty |= FF_DEPTH_BOUNDS;
        }
    }

    /// Viewports, scissors, the blend factor, stencil reference and depth bounds:
    /// filtered and deferred via `ff_dirty` until `prepare_for` (`flush_fixed_function`),
    /// and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, _list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.update_viewports(viewports);
    }

    pub(crate) fn set_scissors(&mut self, _list: &HostList, rects: &[RECT]) {
        self.update_scissors(rects);
    }

    pub(crate) fn set_blend_factor(&mut self, _list: &HostList, factor: Option<&[f32; 4]>) {
        self.update_blend_factor(factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, _list: &HostList, reference: u32) {
        self.update_stencil_ref(reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, _list: &HostList, min: f32, max: f32) {
        self.update_depth_bounds(min, max);
    }

    /// Flushes any dirty graphics fixed-function state (`ff_dirty`) onto `list`
    /// via `Rec::raw()` / `Rec::raw1()` without flushing held barriers.
    #[inline]
    fn flush_fixed_function(&mut self, list: &HostList) {
        let dirty = self.ff_dirty;
        if dirty == 0 {
            return;
        }
        self.ff_dirty = 0;
        let cache = bind_cache_on();
        if (dirty & FF_TOPOLOGY) != 0 && self.topology_set {
            let host = map_host_topology(self.topology);
            if !cache || self.host_topology != Some(host) {
                // SAFETY: an open list; pure state-setter without flushing held barriers.
                unsafe {
                    list.list
                        .raw()
                        .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host));
                }
                self.host_topology = Some(host);
            }
        }
        if (dirty & FF_TARGETS) != 0 && self.targets_set {
            let mut handles: Few<u64, 8> = Few::default();
            for &h in &self.target_handles {
                handles.push(h);
            }
            self.set_targets(list, &handles, self.depth_handle);
        }
        if (dirty & FF_VIEWPORTS) != 0
            && (!cache
                || !self.host_viewports_set
                || !viewports_eq(&self.host_viewports, &self.viewports))
        {
            crate::draw::viewports(list, &self.viewports);
            self.host_viewports.clear();
            self.host_viewports.extend_from_slice(&self.viewports);
            self.host_viewports_set = true;
        }
        if (dirty & FF_SCISSORS) != 0
            && (!cache
                || !self.host_scissors_set
                || !rects_eq(&self.host_scissors, &self.scissors))
        {
            emit_scissors(list, &self.scissors);
            self.host_scissors.clear();
            self.host_scissors.extend_from_slice(&self.scissors);
            self.host_scissors_set = true;
        }
        if (dirty & FF_BLEND) != 0
            && let Some(factor) = self.blend
            && (!cache || self.host_blend.is_none_or(|h| !f32_arr4_eq(h, factor)))
        {
            crate::draw::blend_factor(list, Some(&factor));
            self.host_blend = Some(factor);
        }
        if (dirty & FF_STENCIL) != 0
            && let Some(reference) = self.stencil
            && (!cache || self.host_stencil != Some(reference))
        {
            crate::draw::stencil_ref(list, reference);
            self.host_stencil = Some(reference);
        }
        if (dirty & FF_DEPTH_BOUNDS) != 0
            && let Some([min, max]) = self.depth_bounds
            && (!cache || self.host_depth_bounds.is_none_or(|h| !f32_arr2_eq(h, [min, max])))
        {
            crate::draw::depth_bounds(list, min, max);
            self.host_depth_bounds = Some([min, max]);
        }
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
        self.clear_host_roots(None);
        self.vb_dirty_mask = u32::MAX;
        self.ib_dirty = true;
        self.host_vb_mask = 0;
        self.host_ib_valid = false;
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.heap_buf_cache = None;
        self.ff_dirty = 0;
        self.host_topology = None;
        self.host_targets = None;
        self.host_viewports.clear();
        self.host_viewports_set = false;
        self.host_scissors.clear();
        self.host_scissors_set = false;
        self.host_blend = None;
        self.host_stencil = None;
        self.host_depth_bounds = None;
        if self.topology_set {
            let host = map_host_topology(self.topology);
            // SAFETY: an open list; pure state-setter without flushing held barriers.
            unsafe {
                list.list
                    .raw()
                    .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host));
            }
            self.host_topology = Some(host);
        }
        if self.targets_set {
            let mut handles: Few<u64, 8> = Few::default();
            for &h in &self.target_handles {
                handles.push(h);
            }
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
            self.host_viewports.extend_from_slice(&self.viewports);
            self.host_viewports_set = true;
        }
        if !self.scissors.is_empty() {
            emit_scissors(list, &self.scissors);
            self.host_scissors.extend_from_slice(&self.scissors);
            self.host_scissors_set = true;
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
            self.host_blend = Some(factor);
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
            self.host_stencil = Some(reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
            self.host_depth_bounds = Some([min, max]);
        }
    }

    /// Invalidates ONLY the command-list state that a mid-list `pass_plane`
    /// (`record_plane_pass`) clobbers: descriptor heaps, root signatures,
    /// pipeline, topology, render targets, viewports and scissors. Vertex/index
    /// buffers, blend factor, stencil ref and depth bounds are untouched.
    /// Graphics fixed-function state is marked dirty and re-emitted lazily in
    /// `prepare_for` (`flush_fixed_function`) before the next graphics draw.
    fn invalidate_plane_pass_state(&mut self) {
        self.host_pipeline = 0;
        self.clear_host_roots(None);
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.heap_buf_cache = None;
        self.host_topology = None;
        if self.topology_set {
            self.ff_dirty |= FF_TOPOLOGY;
        }
        self.host_targets = None;
        if self.targets_set {
            self.ff_dirty |= FF_TARGETS;
        }
        self.host_viewports.clear();
        self.host_viewports_set = false;
        if !self.viewports.is_empty() {
            self.ff_dirty |= FF_VIEWPORTS;
        }
        self.host_scissors.clear();
        self.host_scissors_set = false;
        if !self.scissors.is_empty() {
            self.ff_dirty |= FF_SCISSORS;
        }
    }

    /// Restores only the command-list state that a mid-list `pass_plane`
    /// (`record_plane_pass`) clobbers.
    fn restore_after_plane_pass(&mut self, _list: &HostList) {
        self.invalidate_plane_pass_state();
    }

    /// Resolves a `RootType::Table` user-data byte offset in its bound heap,
    /// returning `(offset_bytes, is_sampler_heap)`.
    /// `self.heaps[0]` is always the view heap (`samplers() == false`) and
    /// `self.heaps[1]` is always the sampler heap (`samplers() == true`),
    /// avoiding per-draw `Heap` pointer dereferences.
    #[inline(always)]
    fn table_user_value_from(
        roots: &[Root],
        heap_bounds: [(u64, u64); 2],
        slot: u8,
    ) -> (Option<u32>, bool) {
        match roots.get(usize::from(slot)) {
            Some(&Root::Table(h)) => {
                let (s0, e0) = heap_bounds[0];
                if h >= s0 && h < e0 {
                    (u32::try_from(h - s0).ok(), false)
                } else {
                    let (s1, e1) = heap_bounds[1];
                    if h >= s1 && h < e1 {
                        (u32::try_from(h - s1).ok(), true)
                    } else {
                        once!(
                            handle = format_args!("{h:#x}"),
                            "descriptor table outside the bound heaps"
                        );
                        (None, false)
                    }
                }
            }
            _ => {
                once!(
                    slot,
                    root = ?RootType::Table,
                    "a shader reads a root argument the title did not set"
                );
                (None, false)
            }
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => {
                let h = *handle;
                let (s0, e0) = self.heap_bounds[0];
                if h >= s0 && h < e0 {
                    (h - s0) as u32
                } else {
                    let (s1, e1) = self.heap_bounds[1];
                    if h >= s1 && h < e1 {
                        (h - s1) as u32
                    } else {
                        once!(
                            handle = format_args!("{handle:#x}"),
                            "descriptor table outside the bound heaps"
                        );
                        0
                    }
                }
            }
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
            // (`root_uav`, `root_srv_table`). Reuse cached bias from `RootSlot`
            // when already bound in this list to avoid re-running `shadow::with_found`.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => {
                    if self.heaps[0] != 0 {
                        let heap_ptr =
                            std::ptr::from_ref(crate::descriptor::heap(self.heaps[0] as This)) as usize;
                        if let Some(cached) = self
                            .root_srv_slots
                            .get(&(heap_ptr, address | (1u64 << 63)))
                            .or_else(|| self.root_uav_slots.get(&(heap_ptr, address)))
                            .or_else(|| self.root_srv_slots.get(&(heap_ptr, address)))
                        {
                            return u32::from(cached.bias);
                        }
                    }
                    crate::shadow::with_found(address, 1, false, |s| (s.offset(address) & 15) as u32)
                        .unwrap_or(0)
                }
                _ => 0,
            };
        }
        if kind == victory_shader::emit::USER_RTAS_SLOT {
            let title_va = self.view_address(compute, slot, dword);
            return resolve_rtas_slot_for_bind(
                title_va,
                crate::rtas::rt_mode().uses_dxr(),
                || {
                    if self.heaps[0] == 0 {
                        return None;
                    }
                    let h = crate::descriptor::heap(self.heaps[0] as This).host()?;
                    (h.rtas_bank_len() > 0).then_some((h.rtas_bank_base(), h.rtas_bank_len()))
                },
                crate::rtas::lookup_tlas_slot,
            );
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
        let mut addresses: Few<u64, 16> = Few::default();
        let mut written: Few<u64, 8> = Few::default();
        let mut constants: Few<u32, 64> = Few::default();
        // (What it may write: its root views of unordered access.)
        for u in t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
        {
            if let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(u.slot)) {
                written.push(address);
            }
        }
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => {
                    for &v in values.as_slice() {
                        constants.push(v);
                    }
                }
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
    #[inline]
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        let (s0, e0) = self.heap_bounds[0];
        if handle >= s0 && handle < e0 {
            return Some(crate::descriptor::heap(self.heaps[0] as This));
        }
        let (s1, e1) = self.heap_bounds[1];
        if handle >= s1 && handle < e1 {
            return Some(crate::descriptor::heap(self.heaps[1] as This));
        }
        None
    }

    /// Brings the host list up to date for a draw; `None` if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> Option<&'static HostPipeline> {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> Option<&'static HostPipeline> {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            self.list_skipped = true;
            crate::indirect::batch::note_pipeline_skipped();
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return None;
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
            return None;
        }
        self.flush_fixed_function(list);
        let l = list.list.raw();
        let epoch = list.epoch();
        let cache = bind_cache_on();
        // Vertex buffers the input layout reads (mesh/fullscreen draws have `p.slots == 0`).
        if p.slots != 0 {
            if self.host_vb_epoch != epoch {
                self.host_vb_mask = 0;
                self.host_vb_epoch = epoch;
            }
            let to_update = if !cache {
                p.slots
            } else {
                p.slots & (self.vb_dirty_mask | !self.host_vb_mask)
            };
            if to_update != 0 {
                let mut mask = to_update;
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let v = self.vertex[slot];
                    self.host_vb_views[slot] = if v.address == 0 || v.size == 0 {
                        D3D12_VERTEX_BUFFER_VIEW::default()
                    } else if let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) {
                        shadow.refresh(list, v.address, u64::from(v.size));
                        D3D12_VERTEX_BUFFER_VIEW {
                            BufferLocation: shadow.gpu(v.address),
                            SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                            StrideInBytes: v.stride,
                        }
                    } else {
                        D3D12_VERTEX_BUFFER_VIEW::default()
                    };
                }
                let mut emit_mask = to_update;
                while emit_mask != 0 {
                    let run_start = emit_mask.trailing_zeros() as usize;
                    let shifted = emit_mask >> run_start;
                    let run_len = (!shifted).trailing_zeros() as usize;
                    let run_end = run_start + run_len;
                    // SAFETY: an open list; the views name live host buffers.
                    unsafe {
                        l.IASetVertexBuffers(
                            run_start as u32,
                            Some(&self.host_vb_views[run_start..run_end]),
                        );
                    }
                    emit_mask &= !(((1u64 << run_len) - 1) << run_start) as u32;
                }
                self.vb_dirty_mask &= !to_update;
                self.host_vb_mask |= to_update;
            }
        }
        if indexed {
            let need_ib = !cache || self.ib_dirty || self.host_ib_epoch != epoch || !self.host_ib_valid;
            if need_ib {
                let v = self.index;
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    self.host_ib_valid = false;
                    return None;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                let view = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                    Format: DXGI_FORMAT(v.format as i32),
                };
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&view)) };
                self.ib_dirty = false;
                self.host_ib_epoch = epoch;
                self.host_ib_valid = true;
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: only mark written when the bound
            // DSV actually writes depth or stencil (read-only DSVs skip twin writeback).
            list.twin_use(self.depth as This, false, self.depth_state != DEPTH_READ);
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
            crate::list::ensure_state(list, self.depth as This, state);
        }
        Some(p)
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _p2_bind = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_BIND_TOTAL);
        clear_pending_writes();
        clear_pending_uav();
        let p_ptr = std::ptr::from_ref(p) as usize;
        let dirty = self.bind_dirty;
        if (dirty == 0 || (dirty == BIND_DIRTY_CONSTS && self.last_bind_consts_fast_ok))
            && self.last_bind_p == p_ptr
            && self.last_bind_compute == compute
            && bind_cache_on()
            && bind_dirty_fast_on()
        {
            if list.take_plane_clobbered() {
                self.restore_after_plane_pass(list);
            } else if self.last_bind_list_epoch == list.epoch()
                && self.last_bind_write_epoch == list.write_epoch()
                && self.last_bind_gpu_wgen == GPU_WRITE_GEN.get()
                && self.last_bind_frame == crate::frame::current()
            {
                let tested = if !compute && self.depth_state == DEPTH_READ {
                    self.depth
                } else {
                    0
                };
                if dirty == 0 {
                    TESTED_DEPTH.set((tested, tested != 0 && self.last_bind_depth_hit));
                    return true;
                }
                // Only `BIND_DIRTY_CONSTS` changed on a pure read-only pipeline with no
                // constant-indexed descriptor tables: re-emit ONLY stages whose `user_data`
                // reads `RootType::Constants`, skipping `tables`, hashing, and state checks.
                let const_stages = self.last_bind_const_stage_mask;
                if const_stages != 0 {
                    let l = list.list.raw();
                    let view_limit = victory_shader::emit::view_heap_limit();
                    for (idx, stage) in p.stages.iter().enumerate() {
                        if idx >= 8 || (const_stages & (1u8 << idx)) == 0 {
                            continue;
                        }
                        let Some((param, dwords)) = stage.user_data else {
                            continue;
                        };
                        let made_start = if idx == 0 { 0 } else { usize::from(self.last_stage_ends[idx - 1]) };
                        let made_end = usize::from(self.last_stage_ends[idx]);
                        let made = &self.last_stage_tables[made_start..made_end];
                        let t = stage.translated();
                        let mut room = [const { std::mem::MaybeUninit::<u32>::uninit() }; 64];
                        let mut more = Vec::new();
                        let values: &mut [u32] = if (dwords as usize) <= room.len() {
                            // SAFETY: `0..dwords` lies inside `room` and is zero-initialized before slice creation.
                            unsafe {
                                std::ptr::write_bytes(room.as_mut_ptr(), 0, dwords as usize);
                                std::slice::from_raw_parts_mut(room.as_mut_ptr().cast(), dwords as usize)
                            }
                        } else {
                            more.resize(dwords as usize, 0);
                            &mut more
                        };
                        {
                            let roots = self.roots_ref(compute);
                            let heap_bounds = self.heap_bounds;
                            let mut cached_const_slot: u8 = u8::MAX;
                            let mut cached_const_slice: &[u32] = &[];
                            for u in &t.host.user_data {
                                match u.root {
                                    RootType::Constants => {
                                        if u.slot != cached_const_slot {
                                            cached_const_slot = u.slot;
                                            cached_const_slice = match roots.get(usize::from(u.slot)) {
                                                Some(Root::Constants(c)) => c.as_slice(),
                                                _ => &[],
                                            };
                                        }
                                        values[u.index as usize] =
                                            cached_const_slice.get(u.dword as usize).copied().unwrap_or(0);
                                    }
                                    RootType::Table => {
                                        let fresh = if !made.is_empty() {
                                            made.iter().find(|m| m.0 == u.slot).map(|m| m.1)
                                        } else {
                                            None
                                        };
                                        let view_max = t.tables.static_view_table_max_slot(u.slot);
                                        values[u.index as usize] = if let Some(offset) = fresh {
                                            if let Some(max_slot) = view_max {
                                                let Some(clamped) = clamp_static_view_table_offset(
                                                    Some(offset),
                                                    max_slot,
                                                    view_limit,
                                                ) else {
                                                    return false;
                                                };
                                                clamped
                                            } else {
                                                offset
                                            }
                                        } else {
                                            let (raw_off, is_sampler_heap) =
                                                Self::table_user_value_from(roots, heap_bounds, u.slot);
                                            if is_sampler_heap || view_max.is_none() {
                                                raw_off.unwrap_or(0)
                                            } else {
                                                let max_slot = view_max.unwrap_or(0);
                                                let Some(clamped) = clamp_static_view_table_offset(
                                                    raw_off,
                                                    max_slot,
                                                    view_limit,
                                                ) else {
                                                    return false;
                                                };
                                                clamped
                                            }
                                        };
                                    }
                                    RootType::Other(kind) => {
                                        values[u.index as usize] =
                                            self.host_word(compute, kind, u.slot, u.dword, None);
                                    }
                                    _ => {
                                        values[u.index as usize] =
                                            self.user_value(compute, u.slot, u.root, u.dword);
                                    }
                                }
                            }
                        }
                        #[cfg(feature = "diagnostics")]
                        {
                            self.user.clear();
                            self.user.extend_from_slice(values);
                        }
                        if !self.root_consts_hit(compute, param, values) {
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
                }
                TESTED_DEPTH.set((tested, tested != 0 && self.last_bind_depth_hit));
                self.bind_dirty = 0;
                return true;
            }
        }
        if !compute && self.incompatible_depth_target && p.requires_depth_target {
            return false;
        }
        // Pure state-setters only in `bind`: use `Rec::raw()` so held SRV/UAV
        // barriers join with RTV/DSV `ensure_state` barriers before execution.
        let l = list.list.raw();
        // Textures picked by index, before anything asks for them.
        {
            let _p2_et = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_EARLY_TEX);
            self.early_textures(list, p, compute);
        }
        let walls_on = crate::host::walls_trace();
        if walls_on {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages
                .iter()
                .any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty() || s.uses_heap_buffers)
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
            self.heap_bounds[0] = crate::descriptor::heap(heap as This).byte_bounds();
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
        let mut stage_unions = [const { std::mem::MaybeUninit::<StageTableUnion>::uninit() }; 8];
        let mut union_words = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
        let mut union_words_valid = false;
        let union_len = if table_cache_on() && p.stages.len() >= 2 {
            self.compute_stage_unions(p, compute, &mut stage_unions)
        } else {
            0
        };
        // SAFETY: `compute_stage_unions` initialized `stage_unions[..union_len]`.
        let active_unions: &mut [StageTableUnion] = unsafe {
            std::slice::from_raw_parts_mut(stage_unions.as_mut_ptr().cast(), union_len)
        };
        let mut stage_tables = FlatTables::new();
        let mut stage_ends = [0usize; 8];
        debug_assert!(p.stages.len() <= stage_ends.len());
        let mut can_cache_bind = !walls_on && !p.is_bake && p.stages.len() <= stage_ends.len();
        let mut consts_fast_ok = can_cache_bind;
        let mut const_stage_mask = 0u8;
        for (idx, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            if can_cache_bind
                && (t.stores
                    || t.stores_by_address
                    || stage.has_memory_srv
                    || stage.has_ambient_or_probe
                    || !stage.root_uavs.is_empty()
                    || t.picks.load(Ordering::Relaxed) != 0
                    || t.tables.groups.iter().any(|g| g.has_uav))
            {
                can_cache_bind = false;
                consts_fast_ok = false;
            } else if consts_fast_ok && t.tables.groups.iter().any(|g| !g.indexed.is_empty()) {
                consts_fast_ok = false;
            }
            STORES.set(t.stores);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let start = stage_tables.len();
            if !self.tables(
                list,
                &stage.shader,
                &t.tables,
                compute,
                active_unions,
                &mut union_words,
                &mut union_words_valid,
                &mut stage_tables,
            ) {
                STORES.set(true);
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            STORES.set(true);
            let end = stage_tables.len();
            if stage.has_ambient_or_probe {
                self.ambient_tables.clear();
                self.ambient_tables
                    .extend_from_slice(stage_tables.slice(start, end));
            }
            if idx < stage_ends.len() {
                stage_ends[idx] = end;
            }
        }
        if list.take_plane_clobbered() {
            self.restore_after_plane_pass(list);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // (`VICTORY_FALLBACK_HEAPS=1`, codec-d/cool_fox 641835a4: a host
        // heap of one slot for one the title did not set; else only those it
        // set, as before.)
        if self.host_heaps != self.heaps || (!self.host_heaps_set && crate::host::fallback_heaps()) {
            let fallback = crate::host::fallback_heaps();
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
            let mut n_heaps = 0;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if n_heaps > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..n_heaps]) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.clear_host_roots(None);
        }
        if self.should_bind_root_sig(compute, p.root_id) {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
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
        let view_limit = victory_shader::emit::view_heap_limit();
        for (idx, stage) in p.stages.iter().enumerate() {
            let made_start = if idx == 0 { 0 } else { stage_ends[idx - 1] };
            let made_end = stage_ends[idx];
            let made = stage_tables.slice(made_start, made_end);
            let t = stage.translated();
            // Fail-closed UAV tracking whenever a stage can write through raw
            // addresses, heap-picked UAVs, or the memory SRV directory.
            if t.stores_by_address
                || t.picks.load(Ordering::Relaxed) != 0
                || stage.has_memory_srv
            {
                self.uav_mark_opaque();
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards. Only query `write_skip` /
            // `builder_quarantined` when this stage actually binds a memory SRV or root UAV.
            let writes = if stage.has_memory_srv || !stage.root_uavs.is_empty() {
                (t.stores || !write_skip())
                    && !crate::pipeline::builder_quarantined(self.pipeline as This)
            } else {
                false
            };
            // Title memory by address: what the shader finds it by.
            let memory = if stage.has_memory_srv {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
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
                // (A root signature holds 64 dwords.) Zero only the active prefix.
                let mut room = [const { std::mem::MaybeUninit::<u32>::uninit() }; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = if (dwords as usize) <= room.len() {
                    // SAFETY: `0..dwords` lies inside `room` and is zero-initialized before slice creation.
                    unsafe {
                        std::ptr::write_bytes(room.as_mut_ptr(), 0, dwords as usize);
                        std::slice::from_raw_parts_mut(room.as_mut_ptr().cast(), dwords as usize)
                    }
                } else {
                    more.resize(dwords as usize, 0);
                    &mut more
                };
                {
                    let roots = self.roots_ref(compute);
                    let heap_bounds = self.heap_bounds;
                    let mut cached_const_slot: u8 = u8::MAX;
                    let mut cached_const_slice: &[u32] = &[];
                    for u in &t.host.user_data {
                        match u.root {
                            RootType::Constants => {
                                if idx < 8 {
                                    const_stage_mask |= 1u8 << idx;
                                }
                                if u.slot != cached_const_slot {
                                    cached_const_slot = u.slot;
                                    cached_const_slice = match roots.get(usize::from(u.slot)) {
                                        Some(Root::Constants(c)) => c.as_slice(),
                                        _ => {
                                            once!(
                                                slot = u.slot,
                                                root = ?RootType::Constants,
                                                "a shader reads a root argument the title did not set"
                                            );
                                            &[]
                                        }
                                    };
                                }
                                values[u.index as usize] =
                                    cached_const_slice.get(u.dword as usize).copied().unwrap_or(0);
                            }
                            RootType::Table => {
                                let fresh = if !made.is_empty() {
                                    made.iter().find(|m| m.0 == u.slot).map(|m| m.1)
                                } else {
                                    None
                                };
                                let view_max = t.tables.static_view_table_max_slot(u.slot);
                                values[u.index as usize] = if let Some(offset) = fresh {
                                    if let Some(max_slot) = view_max {
                                        let Some(clamped) =
                                            clamp_static_view_table_offset(Some(offset), max_slot, view_limit)
                                        else {
                                            once!(
                                                slot = u.slot,
                                                max_slot,
                                                "fresh descriptor table exceeds view heap limit and null tail: dropped"
                                            );
                                            return false;
                                        };
                                        clamped
                                    } else {
                                        offset
                                    }
                                } else {
                                    let (raw_off, is_sampler_heap) =
                                        Self::table_user_value_from(roots, heap_bounds, u.slot);
                                    if is_sampler_heap || view_max.is_none() {
                                        raw_off.unwrap_or(0)
                                    } else {
                                        let max_slot = view_max.unwrap_or(0);
                                        let Some(clamped) =
                                            clamp_static_view_table_offset(raw_off, max_slot, view_limit)
                                        else {
                                            once!(
                                                slot = u.slot,
                                                max_slot,
                                                "static descriptor table out of view heap bounds and exceeds null tail: dropped"
                                            );
                                            return false;
                                        };
                                        clamped
                                    }
                                };
                            }
                            RootType::Other(kind) => {
                                if kind == victory_shader::emit::USER_RTAS_SLOT {
                                    can_cache_bind = false;
                                    consts_fast_ok = false;
                                }
                                values[u.index as usize] =
                                    self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                            }
                            _ => {
                                values[u.index as usize] =
                                    self.user_value(compute, u.slot, u.root, u.dword);
                            }
                        }
                    }
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                // SAFETY: an open list; `values` covers the parameter.
                if !self.root_consts_hit(compute, param, values) {
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                }
            }
            let mut heap_buffers_readied = false;
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            if !self.root_val_hit(compute, param, 2, m.directory) {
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
                    if srv && slot == victory_shader::emit::SLOT_RT_GEOM_TABLE {
                        // Resident DXR 1.1 BLAS geometry descriptor table (`t252`) for
                        // `CS_RaytraceVBuffer_*` post-hit vertex/index fetch in `RtMode::Hw`.
                        let gpu = if crate::rtas::rt_mode() == crate::rtas::RtMode::Hw {
                            crate::rtas::geom_table_gpuva()
                        } else {
                            0
                        };
                        if gpu != 0 && !self.root_val_hit(compute, param, 2, gpu) {
                            // SAFETY: an open list; resident RT geometry table stays alive while bound.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        heap_buffers_readied = true;
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if !self.root_val_hit(compute, param, 2, gpu) {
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
                    let biased = srv && stage.is_biased(slot);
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
                    // SAFETY: an open list; the address is in live memory.
                    let kind = if srv { 2 } else { 1 };
                    if !self.root_val_hit(compute, param, kind, gpu) {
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
            if stage.uses_heap_buffers && !heap_buffers_readied {
                // Shader accesses ResourceHeap buffers with `t255` (`SLOT_STRIDES`)
                // elided: keep heap buffers/textures readied without binding `t255`.
                if self.heap_buffers(list).is_none() {
                    once!("a shader picks buffers from a view heap that is not set");
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        if !self.root_val_hit(compute, param, 3, m.faults) {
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
        self.commit_pending_uav();
        if can_cache_bind {
            self.last_bind_p = p_ptr;
            self.last_bind_compute = compute;
            self.last_bind_list_epoch = list.epoch();
            self.last_bind_write_epoch = list.write_epoch();
            self.last_bind_gpu_wgen = GPU_WRITE_GEN.get();
            self.last_bind_frame = crate::frame::current();
            self.last_bind_depth_hit = TESTED_DEPTH.get().1;
            self.last_bind_const_stage_mask = const_stage_mask;
            let total_tables = stage_tables.len();
            if consts_fast_ok && total_tables <= self.last_stage_tables.len() {
                let slice = stage_tables.slice(0, total_tables);
                self.last_stage_tables[..total_tables].copy_from_slice(slice);
                for i in 0..p.stages.len() {
                    self.last_stage_ends[i] = stage_ends[i] as u8;
                }
                self.last_bind_consts_fast_ok = true;
            } else {
                self.last_bind_consts_fast_ok = false;
            }
            self.bind_dirty = 0;
        } else {
            self.last_bind_consts_fast_ok = false;
            self.bind_dirty = BIND_DIRTY_ALL;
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
            if !s.uav_capable() {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        // Copied out so the closure does not borrow `self` across `alloc_dynamic`
        // (the diagnostics build otherwise rejects that pair of borrows).
        #[cfg(feature = "diagnostics")]
        let pipeline_id = self.pipeline;
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, pipeline_id);
                s.gpu_writes(list, a, len);
                note_write(a, len);
                crate::port_cbv::mark_gpu_written(s.id());
                GPU_WRITE_GEN.set(GPU_WRITE_GEN.get().wrapping_add(1));
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            let gpu = s.gpu(a) - (s.offset(a) & 15);
            // SAFETY: an open list; the address is in a live buffer.
            if !self.root_val_hit(compute, param, 3, gpu) {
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
        let index = if let Some(slot) = self.root_uav_slots.get_mut(&key) {
            if let (Some(a), Some(s)) = (address, slot.shadow.as_ref()) {
                let len = s.left(a).min(limit);
                let we = list.write_epoch();
                if slot.refresh_epoch != we {
                    s.refresh(list, a, len);
                    slot.refresh_epoch = list.write_epoch();
                }
                if writes {
                    #[cfg(feature = "diagnostics")]
                    crate::host::wide_write(a, len, pipeline_id);
                    s.gpu_writes(list, a, len);
                    note_write(a, len);
                    crate::port_cbv::mark_gpu_written(s.id());
                    GPU_WRITE_GEN.set(GPU_WRITE_GEN.get().wrapping_add(1));
                }
            }
            slot.index
        } else {
            let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
            let Some(index) = self.alloc_dynamic(key.0, host, 1) else {
                return false;
            };
            let bias = if let Some((a, s)) = &shadow {
                let offset = s.offset(*a);
                // Raw views start on 16 bytes: from the 16 bytes
                // below, and the shader adds the rest to its offsets
                // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                // not on 16 bytes got a null view at first: the
                // builder's counters are at such addresses.)
                let b = (offset & 15) as u8;
                let bias64 = u64::from(b);
                host.raw_uav_at(index, &s.buffer, offset - bias64, s.left(*a).min(limit) + bias64);
                b
            } else {
                host.null_raw_uav_at(index);
                0
            };
            let refresh_epoch = if let Some((a, s)) = &shadow {
                let len = s.left(*a).min(limit);
                s.refresh(list, *a, len);
                let epoch = list.write_epoch();
                if writes {
                    #[cfg(feature = "diagnostics")]
                    crate::host::wide_write(*a, len, pipeline_id);
                    s.gpu_writes(list, *a, len);
                    note_write(*a, len);
                    crate::port_cbv::mark_gpu_written(s.id());
                    GPU_WRITE_GEN.set(GPU_WRITE_GEN.get().wrapping_add(1));
                }
                epoch
            } else {
                u64::MAX
            };
            self.root_uav_slots.insert(
                key,
                RootSlot {
                    index,
                    shadow: shadow.map(|(_, s)| s),
                    refresh_epoch,
                    bias,
                },
            );
            index
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        if !self.root_val_hit(compute, param, 4, handle.ptr) {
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
        let index = if let Some(slot) = self.root_srv_slots.get_mut(&key) {
            if let (Some(a), Some(s)) = (address, slot.shadow.as_ref()) {
                let we = list.write_epoch();
                if slot.refresh_epoch != we {
                    // As for root descriptors (`root_view`): all that is left of the
                    // buffer is brought up to date. The first 1 MiB only left what lay
                    // past it stale (most mesh vertex streams reach further).
                    s.refresh(list, a, s.left(a));
                    slot.refresh_epoch = list.write_epoch();
                }
            }
            slot.index
        } else {
            let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
            let Some(index) = self.alloc_dynamic(key.0, host, 1) else {
                return false;
            };
            let bias = match &shadow {
                Some((a, s)) => {
                    let offset = s.offset(*a);
                    let b = (offset & 15) as u8;
                    if biased {
                        // From the 16 bytes below; the shader adds the
                        // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                        let bias64 = u64::from(b);
                        host.raw_at_gpu(index, &s.buffer, s.gpu(*a) - bias64, offset - bias64, s.left(*a) + bias64);
                    } else if offset.is_multiple_of(16) {
                        host.raw_at_gpu(index, &s.buffer, s.gpu(*a), offset, s.left(*a));
                    } else {
                        // Raw views start on 16 bytes; one from the
                        // aligned start would shift every read.
                        once!(
                            address = format_args!("{a:#x}"),
                            "a root SRV not on 16 bytes reads zeros"
                        );
                        host.null_raw_at(index);
                    }
                    b
                }
                None => {
                    host.null_raw_at(index);
                    0
                }
            };
            let refresh_epoch = if let Some((a, s)) = &shadow {
                s.refresh(list, *a, s.left(*a));
                list.write_epoch()
            } else {
                u64::MAX
            };
            self.root_srv_slots.insert(
                key,
                RootSlot {
                    index,
                    shadow: shadow.map(|(_, s)| s),
                    refresh_epoch,
                    bias,
                },
            );
            index
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        if !self.root_val_hit(compute, param, 4, handle.ptr) {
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
        if let Some((cached_heap, cached_rec, gpu)) = self.heap_buf_cache
            && cached_rec != 0
            && cached_rec == self.recording
            && (self.heaps[0] == cached_heap || self.heaps[1] == cached_heap)
        {
            crate::phase2_prof::inc(crate::phase2_prof::c::HB_EARLY_RET);
            return Some(gpu);
        }
        let _p2_hb = crate::phase2_prof::span(crate::phase2_prof::t::HB_STATE_TOTAL);
        let view_h = self
            .heaps
            .iter()
            .copied()
            .find(|&h| h != 0 && !crate::descriptor::heap(h as This).samplers())?;
        let heap = crate::descriptor::heap(view_h as This);
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        // (`VICTORY_SWEEP_PER_HEAP=1`, codec-d/cool_fox c64fc9b4: one per
        // heap's table of strides, whose GPU address is aligned; tagged so it
        // is not a title resource's.)
        const ONCE: usize = usize::MAX - 0x5e;
        let per_heap = sweep_per_heap();
        if !list.first_use(if per_heap { gpu as usize | 1 } else { ONCE }) {
            if self.recording != 0 {
                self.heap_buf_cache = Some((view_h, self.recording, gpu));
            }
            crate::phase2_prof::inc(crate::phase2_prof::c::HB_EARLY_RET);
            return Some(gpu);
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
            if self.recording != 0 {
                self.heap_buf_cache = Some((view_h, self.recording, gpu));
            }
            crate::phase2_prof::inc(crate::phase2_prof::c::HB_EARLY_RET);
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let _p2_ab = crate::phase2_prof::span(crate::phase2_prof::t::HB_ASIDE_BEGIN);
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
            let res = heap_buffer_pass(heap, host, frame);
            for shadow in res.in_place {
                list.keep_in_place(&shadow);
            }
            for (shadow, from, to) in res.refreshes {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        {
            let _p2_ht = crate::phase2_prof::span(crate::phase2_prof::t::HB_TEXTURES);
            self.heap_textures(list, heap, host);
        }
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        if self.recording != 0 {
            self.heap_buf_cache = Some((view_h, self.recording, gpu));
        }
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
        if !bake && FRAME.load(Ordering::Relaxed) == frame {
            return;
        }
        // Looked at before it is swapped: every draw asks, on many threads,
        // and only the first of a frame needs to write the shared line.
        let first =
            FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame;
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
        self.heap_textures(list, heap, host);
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
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        let _p2_ht_bk = crate::phase2_prof::span(crate::phase2_prof::t::HT_BOOKKEEP);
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
        use crate::descriptor::host::TextureQueueOp;
        let baking = crate::texture::BAKING.get();
        let (mut due, census) = host.texture_slots_due_with_meta(frame, if baking { 1 << 16 } else { 4096 });
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|&(index, ..)| index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due_with_meta(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|(index, ..)| !known.contains(index)));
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
        // (`took` is since the last pass, of any heap and list: several a
        // frame, so this was often 256 frames, 13-18 s at 14-20 frames a
        // second; `VICTORY_TEXTURE_LOOK_MS` counts by the frame's time.)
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
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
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
        drop(_p2_ht_bk);
        crate::phase2_prof::inc_by(crate::phase2_prof::c::HT_SLOTS_SCANNED, due.len() as u64);
        let _p2_ht_up = crate::phase2_prof::span(crate::phase2_prof::t::HT_LOOP_UPLOAD);
        let began = std::time::Instant::now();
        BAKE_SERVED.store(0, Ordering::Relaxed);
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        const MAX_REPEAT_RECHECKS: u32 = 64;
        const MAX_UNMAPPED_PROBES: u32 = 256;
        let mut repeat_rechecks = 0u32;
        let mut unmapped_probes = 0u32;
        let mut deferred_skips = 0u32;
        let mut checked_uploads = 0u32;
        let mut served = true;
        let mut queue_ops: Vec<TextureQueueOp> = Vec::new();
        for (index, write, checked_opt, prev_mapped) in due {
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                served = false;
                break;
            }
            let mut again_in = RECHECK_FRAMES[0];
            let mut changed_in_place = false;
            if let Some(mut checked) = checked_opt {
                if checked.unchanged_looks > 0 && !checked.changed_in_place {
                    repeat_rechecks += 1;
                    if repeat_rechecks > MAX_REPEAT_RECHECKS {
                        queue_ops.push(TextureQueueOp::Recheck {
                            index,
                            write,
                            due: frame + 16,
                            checked,
                        });
                        continue;
                    }
                }
                let TextureRecheck { address: at, bytes: len, fingerprint, unchanged_looks, uploaded, .. } =
                    checked;
                // Check whether the texture is still mapped BEFORE fingerprinting so
                // streamed-out textures are evicted cleanly instead of counting as
                // false in-place changes (`recheck_chg`).
                if crate::texture::mapped_bytes(at as *const u8, len as usize) == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    host.texture_slot_gone(index);
                    queue_ops.push(TextureQueueOp::Later { index, write, frame, most });
                    unmapped_probes += 1;
                    if !baking && unmapped_probes >= MAX_UNMAPPED_PROBES {
                        served = false;
                        break;
                    }
                    continue;
                }
                if crate::texture::fingerprint(at, len) == fingerprint {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match next_texture_recheck(unchanged_looks, checked.changed_in_place) {
                        Some((looks, wait)) => {
                            checked.unchanged_looks = looks;
                            queue_ops.push(TextureQueueOp::Recheck {
                                index,
                                write,
                                due: frame + wait,
                                checked,
                            });
                        }
                        None => queue_ops.push(TextureQueueOp::Done { index, write, again: None }),
                    }
                    continue;
                }
                changed_in_place = true;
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
                        looks = unchanged_looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let push_recheck = |ops: &mut Vec<TextureQueueOp>, address: u64, bytes: u64| {
                // Aliased textures (physical pages mapped at another virtual address where
                // the title writes/streams in place) are marked `changed_in_place` up front
                // so they recheck within 4 frames instead of staying black for 192-968 frames.
                let aliased = !changed_in_place
                    && !crate::inplace::shown_elsewhere(address as usize & !0xffff, (address + bytes) as usize)
                        .is_empty();
                let wait = if aliased { RECHECK_FRAMES[0].min(4) } else { again_in };
                ops.push(TextureQueueOp::Recheck {
                    index,
                    write,
                    due: frame + wait,
                    checked: TextureRecheck {
                        address,
                        bytes,
                        fingerprint: crate::texture::fingerprint(address, bytes),
                        unchanged_looks: 0,
                        uploaded: frame,
                        changed_in_place: changed_in_place || aliased,
                    },
                });
            };
            let mut partly = None;
            let mut there = None;
            let handle = heap.handle(index);
            let mut decoded: Option<View> = None;
            let placed_meta = handle.and_then(crate::descriptor::inline_placed_texture_meta);
            let tex_probe = if let Some((address, _, len)) = placed_meta {
                Some((address, len))
            } else {
                decoded = handle.and_then(crate::descriptor::view);
                match &decoded {
                    Some(View::Placed(false, resource, desc)) => {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        let first = crate::resource::first_mip(desc);
                        let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                        Some((address, len))
                    }
                    _ => None,
                }
            };
            if let Some((address, len)) = tex_probe {
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    queue_ops.push(TextureQueueOp::Later { index, write, frame, most });
                    unmapped_probes += 1;
                    if !baking && unmapped_probes >= MAX_UNMAPPED_PROBES {
                        served = false;
                        break;
                    }
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    if mapped <= prev_mapped {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        queue_ops.push(TextureQueueOp::Later { index, write, frame, most });
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = &decoded
                && crate::resource::buffer_bytes(*object as This).is_none()
                && !crate::resource::title_fills(*object as This)
            {
                queue_ops.push(TextureQueueOp::Done { index, write, again: None });
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room {
                let has_its_texture = reupload_when_full()
                    && handle.is_some_and(|handle| host.texture_slot_made_from(index, handle));
                // Or takes the place of what the slot shows, no bigger
                // (`HostHeap::texture_slot_swaps`), 32 MiB a frame at most.
                let swaps = !has_its_texture && swap_when_full() && {
                    static SWAPPED: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((u64::MAX, 0));
                    let bytes = there.map_or(0, |b| b as u64).max(1);
                    let mut s = SWAPPED.lock().unwrap_or_else(|e| e.into_inner());
                    if s.0 != frame {
                        *s = (frame, 0);
                    }
                    let ok = s.1 + bytes <= 32 << 20 && host.texture_slot_swaps(index, bytes);
                    if ok {
                        s.1 += bytes;
                    }
                    ok
                };
                // Or, a first upload, made without its largest level or two:
                // a quarter or a sixteenth of the bytes, blurry instead of
                // black until the card has room (`VICTORY_PRESSURE_LEVELS`;
                // `resource::want_level` gives the levels back). 48 MiB of
                // such copies a frame at most. (VIctory-NVIDIA 873d00c.)
                let reduced = !has_its_texture && !swaps && {
                    const TEXTURE_2D_VIEW: u32 = 4;
                    let levels = crate::resource::pressure_levels();
                    if levels > 0 && placed_meta.is_some() && decoded.is_none() {
                        decoded = handle.and_then(crate::descriptor::view);
                    }
                    match &decoded {
                        Some(View::Placed(false, resource, desc))
                            if levels > 0 && resource[0] != 1 && desc[1] == TEXTURE_2D_VIEW && crate::resource::held_only() =>
                        {
                            static REDUCED: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((u64::MAX, 0));
                            let bytes = (there.map_or(0, |b| b as u64) >> (2 * levels)).max(1);
                            let mut s = REDUCED.lock().unwrap_or_else(|e| e.into_inner());
                            if s.0 != frame {
                                *s = (frame, 0);
                            }
                            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            let ok = s.1 + bytes <= 48 << 20
                                && crate::resource::texture_at(address, resource)
                                    .is_some_and(|t| crate::resource::made_copy(t).is_none());
                            if ok {
                                s.1 += bytes;
                                crate::resource::reduce_levels(address, resource, levels);
                            }
                            ok
                        }
                        _ => false,
                    }
                };
                if !has_its_texture && !swaps && !reduced {
                    refused += 1;
                    crate::descriptor::host::TEX_HEALTH[4].fetch_add(1, Ordering::Relaxed);
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        queue_ops.push(TextureQueueOp::Held { index, write, due: frame + most });
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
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
            let shows_other = !baking
                && crate::resource::held_only()
                && handle.is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !shows_other
                && !baking
                && crate::descriptor::host::show_after()
                && handle.is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let view = if shows_other || late {
                decoded.or_else(|| handle.and_then(crate::descriptor::view))
            } else {
                handle.and_then(|handle| host.mirror(index, handle, true))
            };
            let at_once = || {
                if late && let Some(handle) = handle {
                    host.mirror_ensure(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    queue_ops.push(TextureQueueOp::Done { index, write, again: None });
                    continue;
                }
            };
            let texture = crate::resource::host_resource(resource);
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                queue_ops.push(TextureQueueOp::Done { index, write, again: None });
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
                if shows_other && let Some(handle) = handle {
                    host.mirror_ensure(index, handle, true);
                }
                // Its bytes are in, or on the way there in a list before.
                if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                    if let Some(handle) = handle {
                        host.texture_slot_show_after(list, index, handle);
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => push_recheck(&mut queue_ops, at, len),
                    None => queue_ops.push(TextureQueueOp::Done { index, write, again }),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let Some(handle) = handle {
                    host.texture_slot_show_ahead(job, index, handle);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            let late = late && ahead.is_none();
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                let _ = crate::residency::take_staging_deferred();
                readable(list, sampled.kind, view);
                crate::texture::PICKING.set(None);
            }
            // A staging buffer refused or put off (`crate::residency`) leaves
            // the slot due: marking it served would lose its only retry.
            if ahead.is_none() {
                let refused = crate::residency::upload_refused();
                let deferred = crate::residency::take_staging_deferred();
                if refused {
                    served = false;
                    break;
                }
                if deferred {
                    served = false;
                    deferred_skips += 1;
                    if deferred_skips >= 8 {
                        break;
                    }
                    continue;
                }
            }
            if let Some((since, waited, away)) = host.texture_slot_since(index) {
                use crate::texlate::{Kind, note};
                note(if waited { Kind::Waited } else { Kind::Ready }, since);
                note(Kind::Noticed, away);
            }
            if shows_other && let Some(handle) = handle {
                host.texture_slot_flip(list, index, handle);
            }
            if late && let Some(handle) = handle {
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
            // A texture view the host refuses removes the device: periodically check.
            checked_uploads = checked_uploads.wrapping_add(1);
            if (checked_uploads & 31) == 1
                && !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                host.apply_texture_ops(&queue_ops);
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
                queue_ops.push(TextureQueueOp::Done { index, write, again });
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
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            crate::phase2_prof::inc(crate::phase2_prof::c::HT_UPLOADED);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => push_recheck(&mut queue_ops, at, len),
                None => queue_ops.push(TextureQueueOp::Done { index, write, again }),
            }
        }
        host.apply_texture_ops(&queue_ops);
        if checked_uploads > 0
            && !GONE.load(Ordering::Relaxed)
            && let Some(why) = crate::descriptor::host::device_removed()
        {
            GONE.store(true, Ordering::Relaxed);
            tracing::error!(why, "the host device went while textures picked by index were made ready");
            crate::host::log_removal_context();
            return;
        }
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
        if crate::pipeline::is_skipped(self.pipeline as This) {
            self.list_skipped = true;
            crate::indirect::batch::note_pipeline_skipped();
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            if crate::pipeline::drop_log_on() {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
            }
            #[cfg(feature = "diagnostics")]
            self.list_dropped_roots([x, y, z]);
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            self.list_skipped = true;
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            #[cfg(feature = "diagnostics")]
            self.list_dropped_roots([x, y, z]);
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
                if (param as usize) < 8 {
                    self.host_root_consts[1][param as usize].len = 0;
                }
                self.bind_dirty |= BIND_DIRTY_EXTERNAL;
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.raw().SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        // SAFETY: an open list with everything set.
        crate::phase2_prof::inc(crate::phase2_prof::c::COM_DISPATCH);
        unsafe { list.list.Dispatch(x, y, z) };
        self.mark_compute_write();
        self.buffers_written();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.clear_host_roots(Some(1));
        }
        if p.stages.first().is_some_and(|s| s.shader.probe.is_some()) {
            self.light_probe(list, p, true);
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, RADIANCE, REFLECT, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let entry = |kind: ResourceType, at: (u8, u32)| self.table_view(t, true, kind, at);
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Reflect => REFLECT,
        };
        let Some((of, image)) = entry(ResourceType::Uav, at) else {
            once!(?role, "no stand-in for the indirect light: no output UAV");
            return false;
        };
        let depth = if role == Role::Resolve {
            let Some((seen, depth)) = entry(ResourceType::Srv, DEPTH) else {
                once!("no stand-in for the indirect light: no depth SRV");
                return false;
            };
            if (seen.Width, seen.Height) != (of.Width, of.Height) {
                once!("no stand-in for the indirect light: depth and output sizes differ");
                return false;
            }
            Some(depth)
        } else {
            // Radiance, Air and Reflect use only the output UAV. Binding it in
            // the unused depth parameter violates the root signature's SRV type.
            None
        };
        if role == Role::Reflect {
            // (Float RGB: R32G32B32A32, R16G16B16A16, R11G11B10.)
            let float = matches!(of.Format.0, 2 | 10 | 26);
            once!(format = of.Format.0, width = of.Width, height = of.Height, float, "missed reflection rays' image");
            if !float || of.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
                return false;
            }
            return crate::ambient::after(list, role, &Views {
                image,
                depth,
                size: [of.Width as u32, of.Height],
                slices: 1,
            });
        }
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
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

    /// The view a shader of the bound pipeline reads through a table, at
    /// (root parameter, dwords into the table): its texture's or buffer's
    /// description and its place in the bound view heap. Tables made afresh
    /// for the draw are found where they were made (`ambient_tables`).
    fn table_view(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
            View::Shader(r, _) if kind == ResourceType::Srv => r,
            View::Unordered(r, ..) if kind == ResourceType::Uav => r,
            _ => return None,
        };
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        let host = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        let desc = unsafe { host.GetDesc() };
        Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
    }

    /// The place in the bound view heap of the view a shader of the bound
    /// pipeline reads through a table at (root parameter, dwords into the
    /// table), whatever it views (buffers too).
    fn table_handle(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        Some(heap.gpu_handle((start + offset * 4) / 32))
    }

    /// The light probe after a draw or dispatch (`crate::lightprobe`).
    fn light_probe(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        use crate::lightprobe::{AVERAGE, BEFORE, LUX_IN, LUX_OUT, Role};
        let Some(stage) = p.stages.iter().find(|s| s.shader.probe.is_some()) else {
            return;
        };
        let t = stage.translated();
        let done = match (stage.shader.probe, compute) {
            (Some(Role::Exposure), false) => match (
                self.table_handle(t, false, ResourceType::Srv, AVERAGE),
                self.table_handle(t, false, ResourceType::Srv, BEFORE),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_exposure(list, a, b),
                _ => {
                    once!("light probe: the exposure program's inputs are not where they were");
                    false
                }
            },
            (Some(Role::Lux), true) => match (
                self.table_handle(t, true, ResourceType::Srv, LUX_IN),
                self.table_handle(t, true, ResourceType::Uav, LUX_OUT),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_lux(list, a, b),
                _ => {
                    once!("light probe: the lux program's views are not where they were");
                    false
                }
            },
            _ => false,
        };
        if done {
            self.host_pipeline = 0;
            self.clear_host_roots(Some(1));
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
        let prepared = if mesh_test() != 1 && mesh_kept(self.pipeline) {
            self.prepare_for(list, false, true)
        } else {
            None
        };
        let ran = if let Some(p) = prepared {
            match list.list.list6() {
                Some(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    self.drew(list, Some(p));
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                None => false,
            }
        } else {
            false
        };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            #[cfg(not(feature = "diagnostics"))]
            crate::pipeline::note_drop(self.pipeline as This);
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

    #[inline(always)]
    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn srv_readable_hit(
        &self,
        words: [u32; 3],
        tested_depth: usize,
        epoch: u64,
        cur_fg: u64,
        cur_te: u64,
        compute: bool,
    ) -> Option<bool> {
        srv_readable_hit_in(
            &self.srv_readable,
            words,
            self.cur_reset_gen(),
            tested_depth,
            epoch,
            cur_fg,
            cur_te,
            compute,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn note_srv_readable(
        &mut self,
        words: [u32; 3],
        tested_depth: usize,
        epoch: u64,
        cur_fg: u64,
        cur_te: u64,
        compute: bool,
        depth_hit: bool,
    ) {
        let reset_gen = self.cur_reset_gen();
        note_srv_readable_in(
            &mut self.srv_readable,
            words,
            reset_gen,
            tested_depth,
            epoch,
            cur_fg,
            cur_te,
            compute,
            depth_hit,
        );
    }

    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if u.kind == ResourceType::Srv {
            // SAFETY: `handle` lies inside the title's live descriptor heap.
            let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let tested = TESTED_DEPTH.get();
            let epoch = list.write_epoch();
            if words[0] == crate::descriptor::VIEW_TAG {
                let reset_gen = self.cur_reset_gen();
                let cur_te = crate::descriptor::host::texture_view_epoch();
                let slot = (((handle >> 5) ^ u64::from(words[1]) ^ (u64::from(words[2]) << 1)) as usize) & 255;
                if let Some(cache) = self.direct_srv.as_ref() {
                    let e = &cache[slot];
                    if e.handle == handle
                        && e.words == words
                        && e.reset_gen == reset_gen
                        && e.tested_depth == tested.0
                        && e.epoch == epoch
                        && e.tex_epoch == cur_te
                        && host.is_quick_made(index, words)
                        && crate::descriptor::is_view_live(words[1], words[2])
                    {
                        if e.depth_hit {
                            TESTED_DEPTH.set((tested.0, true));
                        }
                        return;
                    }
                }
                let cur_fg = crate::descriptor::forget_gen();
                if let Some(view) = host.mirror(index, handle, true) {
                    let mut post_te = cur_te;
                    let depth = if let Some(hit) =
                        self.srv_readable_hit(words, tested.0, epoch, cur_fg, cur_te, compute)
                    {
                        if hit {
                            TESTED_DEPTH.set((tested.0, true));
                        }
                        hit
                    } else {
                        TESTED_DEPTH.set((tested.0, false));
                        readable(list, u.kind, &view);
                        let depth = TESTED_DEPTH.get().1;
                        TESTED_DEPTH.set((tested.0, tested.1 || depth));
                        post_te = crate::descriptor::host::texture_view_epoch();
                        self.note_srv_readable(words, tested.0, list.write_epoch(), cur_fg, post_te, compute, depth);
                        depth
                    };
                    // Up to date by this draw: not the texture pass's to make.
                    if crate::descriptor::host::is_texture_view(&view) {
                        host.texture_slot_tabled(index, true);
                    } else {
                        host.slot_tabled(index);
                    }
                    let cache = self
                        .direct_srv
                        .get_or_insert_with(|| Box::new([DirectSrvEntry::default(); 256]));
                    cache[slot] = DirectSrvEntry {
                        handle,
                        words,
                        reset_gen,
                        tested_depth: tested.0,
                        epoch: list.write_epoch(),
                        tex_epoch: post_te,
                        depth_hit: depth,
                    };
                }
                return;
            }
        }
        if let Some(view) = host.mirror(index, handle, true) {
            readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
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
    /// Precomputes stage-unioned `(n, active_mask, read_mask)` spans across
    /// all stages of `p` that share the same title descriptor table VA and
    /// require a dynamic snapshot, so VS/MS + PS build/cache ONE unioned table
    /// range instead of duplicating overlapping slots per stage.
    fn compute_stage_unions(
        &self,
        p: &HostPipeline,
        compute: bool,
        out: &mut [std::mem::MaybeUninit<StageTableUnion>; 8],
    ) -> usize {
        let roots = self.roots_ref(compute);
        if p.stages.len() == 2 {
            let g0 = &p.stages[0].translated().tables.groups;
            let g1 = &p.stages[1].translated().tables.groups;
            if g0.is_empty() || g1.is_empty() {
                return 0;
            }
            let mut any_shared = false;
            'outer: for a in g0 {
                let Some(&Root::Table(ta)) = roots.get(usize::from(a.slot)) else {
                    continue;
                };
                for b in g1 {
                    if let Some(&Root::Table(tb)) = roots.get(usize::from(b.slot))
                        && ta == tb
                    {
                        any_shared = true;
                        break 'outer;
                    }
                }
            }
            if !any_shared {
                return 0;
            }
        }
        let share_on = share_tables();
        let sparse_on = sparse_tables();
        let mut len = 0usize;
        for stage in &p.stages {
            let plan = &stage.translated().tables;
            for (gi, group) in plan.groups.iter().enumerate() {
                let Some(&Root::Table(table)) = roots.get(usize::from(group.slot)) else {
                    continue;
                };
                let Some(heap) = self.heap_of(table) else {
                    continue;
                };
                if heap.samplers() || (table - heap.start) % 32 != 0 {
                    continue;
                }
                let Some(host) = heap.host() else {
                    continue;
                };
                if !(group.has_cbv || group.needs_snapshot(heap, host.count(), table)) {
                    continue;
                }
                let mut max_sel = 0u32;
                for index in &group.indexed {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    let slot_idx = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                    max_sel = max_sel.max(slot_idx);
                }
                let n = (group.max_dword / 8).max(max_sel) + 1;
                let last_ok = n <= 64
                    && n <= crate::descriptor::host::DYNAMIC
                    && table
                        .checked_add(u64::from(n - 1) * 32)
                        .and_then(|handle| heap.index(handle))
                        .is_some();
                let share = share_on && group.indexed.is_empty() && !group.has_uav && n <= 64;
                let eligible = last_ok && !share;
                let active_mask = if !eligible {
                    0
                } else if group.indexed.is_empty() && sparse_on {
                    let m = plan.static_mask(&stage.shader, gi) & mask_for_n(n);
                    if m != 0 && m.count_ones() < n {
                        m
                    } else {
                        mask_for_n(n)
                    }
                } else {
                    mask_for_n(n)
                };
                let read_mask = if eligible { group.read_mask } else { 0 };
                let heap_ptr = std::ptr::from_ref(heap) as usize;
                merge_stage_table_union_uninit(
                    out,
                    &mut len,
                    heap_ptr,
                    table,
                    n,
                    active_mask,
                    read_mask,
                    eligible,
                );
            }
        }
        len
    }
}

#[derive(Clone, Copy)]
struct TablesConfig {
    share_on: bool,
    sparse_on: bool,
    table_cache: bool,
    bypass_on: bool,
    stage_srv_fast_toggle: bool,
    slice4_union: bool,
    list_views: bool,
    port_cbv_on: bool,
    native_cbv_256: bool,
    port_cbv_in_place: bool,
    port_cbv_mode: u8,
    cbv_direct_ok: bool,
}

#[inline(always)]
fn tables_config() -> TablesConfig {
    static CFG: std::sync::OnceLock<TablesConfig> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let table_cache = table_cache_on();
        let port_cbv_on = crate::port_cbv::on();
        let native_cbv_256 = !port_cbv_on && crate::port_cbv::native_256_on();
        let port_cbv_in_place = port_cbv_on && crate::port_cbv::in_place_on();
        TablesConfig {
            share_on: share_tables(),
            sparse_on: sparse_tables(),
            table_cache,
            bypass_on: table_cache && table_cache_bypass_on(),
            stage_srv_fast_toggle: w33_stage_srv_fast_on(),
            slice4_union: slice4_union_on(),
            list_views: crate::descriptor::host::list_views(),
            port_cbv_on,
            native_cbv_256,
            port_cbv_in_place,
            port_cbv_mode: port_cbv_mode_tag(port_cbv_on, native_cbv_256),
            cbv_direct_ok: port_cbv_in_place || native_cbv_256,
        }
    })
}

struct ColdSlotOut<'a> {
    shareable: &'a mut bool,
    has_deferred_cbv: &'a mut bool,
    has_rtas: &'a mut bool,
    in_place_cbv_mask: &'a mut u64,
    shadow_cbv_mask: &'a mut u64,
    share_tex_mask: &'a mut u64,
    built_srv_ready_mask: &'a mut u64,
    built_srv_depth_mask: &'a mut u64,
    write_epoch: &'a mut u64,
    wgen: &'a mut u64,
    cbv_ip_cnt: &'a mut u64,
    cbv_ip_bytes: &'a mut u64,
    cbv_sh_cnt: &'a mut u64,
    cbv_sh_bytes: &'a mut u64,
    cbv_n256_fb: &'a mut u64,
    table_shadows: &'a mut crate::descriptor::host::TableShadowCollector,
}

impl State {
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn populate_table_slot_cold(
        &mut self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        copy_batch: &mut crate::descriptor::host::CopyBatch,
        words: [u32; 3],
        k: u32,
        index: u32,
        slot: u8,
        table: u64,
        title_first: Option<u32>,
        used_kind: Option<ResourceType>,
        is_selected: bool,
        share: bool,
        table_twins_dirty: bool,
        tested_depth: usize,
        gpu_reloc_active: bool,
        cfg: TablesConfig,
        out: &mut ColdSlotOut<'_>,
    ) {
        match crate::descriptor::view_from_words(words) {
            Some(View::Constant(address, size)) => {
                if gpu_reloc_active {
                    crate::descriptor::host::note_gpu_reloc_cpu_fallback();
                }
                if address == 0 || size == 0 {
                    host.make_null(index);
                    return;
                }
                *out.shareable = false;
                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_FALLBACK);
                if !cfg.port_cbv_on {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PORT_OFF);
                } else if !cfg.port_cbv_in_place {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PLACE_OFF);
                }
                if cfg.port_cbv_in_place {
                    let smode = crate::port_cbv::shadow_mode();
                    let matched = match crate::shadow::find(address, u64::from(size)) {
                        None => {
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_FIND_NONE);
                            None
                        }
                        Some(s) => {
                            let ok = if s.in_place() || s.cbv_shadow_ok(smode, address, u64::from(size)) {
                                true
                            } else if smode == 0 {
                                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NOT_INPLACE_SM0);
                                false
                            } else if s.is_gpu_written_in(address, u64::from(size)) {
                                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_GPU_WRITTEN);
                                false
                            } else {
                                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NOT_CARDED);
                                false
                            };
                            ok.then_some(s)
                        }
                    };
                    match matched {
                        Some(shadow) => {
                            let gpu = shadow.gpu(address);
                            let offset = shadow.offset(address);
                            let width = shadow.width();
                            if host.constant_raw_at_known(index, &shadow.buffer, gpu, offset, width, size) {
                                out.table_shadows.note(&shadow);
                                if shadow.in_place() {
                                    if k < 64 {
                                        *out.in_place_cbv_mask |= 1u64 << k;
                                    }
                                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_PLACE);
                                    *out.cbv_ip_cnt += 1;
                                    *out.cbv_ip_bytes += u64::from(size);
                                } else {
                                    if k < 64 {
                                        *out.shadow_cbv_mask |= 1u64 << k;
                                    }
                                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_SHADOW);
                                    crate::phase2_prof::inc_by(
                                        crate::phase2_prof::c::CBV_OK_SHADOW_BYTES,
                                        u64::from(size),
                                    );
                                    self.refresh_cbv_pages(list, &shadow, address, size);
                                    *out.write_epoch = list.write_epoch();
                                    *out.cbv_sh_cnt += 1;
                                    *out.cbv_sh_bytes += u64::from(size);
                                }
                                return;
                            }
                            crate::port_cbv::note_fallback_cause(offset, width, size);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_UNALIGNED);
                            crate::port_cbv::copied(false);
                        }
                        None => crate::port_cbv::copied(true),
                    }
                }
                if cfg.native_cbv_256 {
                    *out.cbv_n256_fb += 1;
                }
                *out.has_deferred_cbv = true;
                let _p2_cbv = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_CBV_DEFER);
                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_COPY);
                crate::phase2_prof::inc_by(crate::phase2_prof::c::CBV_OK_COPY_BYTES, u64::from(size));
                let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                    host.make_null(index);
                    return;
                };
                let slot_key = (std::ptr::from_ref(heap) as usize, index);
                list.defer_constants(to, address as *const u8, size as usize, slot_key);
                let raw_ptr = buffer.as_raw() as usize;
                let base = if self.scratch_base.0 == raw_ptr {
                    self.scratch_base.1
                } else {
                    // SAFETY: live scratch upload buffer.
                    let b = unsafe { buffer.GetGPUVirtualAddress() };
                    self.scratch_base = (raw_ptr, b);
                    b
                };
                host.constant_at_known(index, &buffer, gpu, gpu.saturating_sub(base), size);
            }
            Some(view) => {
                *out.shareable = false;
                let is_rtas = crate::descriptor::host::is_rtas_view(&view);
                if is_rtas {
                    *out.has_rtas = true;
                }
                {
                    let _p2_mk = crate::phase2_prof::span(crate::phase2_prof::t::TBL_MAKE_AT);
                    host.make_at(index, &view);
                }
                let kind = used_kind.or_else(|| is_selected.then(|| view_kind(&view)).flatten());
                if let Some(kind) = kind {
                    if kind == ResourceType::Srv && k < 64 {
                        let tested = TESTED_DEPTH.get();
                        TESTED_DEPTH.set((tested_depth, false));
                        readable(list, kind, &view);
                        let depth = TESTED_DEPTH.get().1;
                        TESTED_DEPTH.set((tested_depth, tested.1 || depth));
                        if !is_rtas {
                            *out.built_srv_ready_mask |= 1u64 << k;
                            if depth {
                                *out.built_srv_depth_mask |= 1u64 << k;
                            }
                        }
                    } else {
                        readable(list, kind, &view);
                    }
                    *out.write_epoch = list.write_epoch();
                    *out.wgen = GPU_WRITE_GEN.get();
                }
                let is_tex = crate::descriptor::host::is_texture_view(&view);
                if !is_tex && out.table_shadows.is_enabled() {
                    if let Some((shadow, _, _)) = crate::descriptor::host::buffer_copy(&view) {
                        out.table_shadows.note(&shadow);
                    } else {
                        out.table_shadows.mark_strict();
                    }
                }
                if is_tex && k < 64 {
                    *out.share_tex_mask |= 1u64 << k;
                }
                if let Some(title) = title_first
                    && is_tex
                {
                    host.texture_slot_tabled(title + k, kind.is_some());
                    if kind.is_some() {
                        host.mirror_after(list, title + k, table + u64::from(k) * 32);
                    }
                }
            }
            None => {
                {
                    let _p2_mk = crate::phase2_prof::span(crate::phase2_prof::t::TBL_MAKE_AT);
                    host.make_null_into(index, copy_batch, share, table_twins_dirty);
                }
                if used_kind.is_some() {
                    once!(slot, "a table entry without a view");
                }
            }
        }
    }
}

impl State {
    #[allow(clippy::too_many_arguments)]
    fn tables(
        &mut self,
        list: &HostList,
        shader: &std::sync::Arc<crate::pipeline::Shader>,
        plan: &TablePlan,
        compute: bool,
        stage_unions: &mut [StageTableUnion],
        union_words: &mut [std::mem::MaybeUninit<[u32; 3]>; 64],
        union_words_valid: &mut bool,
        out: &mut FlatTables,
    ) -> bool {
        let _p2_tbl = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_TABLES_TOTAL);
        let cfg = tables_config();
        let share_on = cfg.share_on;
        let sparse_on = cfg.sparse_on;
        let table_cache = cfg.table_cache;
        let bypass_on = cfg.bypass_on;
        let stores_on = STORES.get();
        let tested_depth = TESTED_DEPTH.get().0;
        let ready_once_on = ready_once();
        let stage_srv_fast = ready_once_on && cfg.stage_srv_fast_toggle;
        let list_views = cfg.list_views;
        let port_cbv_on = cfg.port_cbv_on;
        let native_cbv_256 = cfg.native_cbv_256;
        let port_cbv_mode = cfg.port_cbv_mode;
        let cbv_direct_ok = cfg.cbv_direct_ok;
        let reset_gen = self.cur_reset_gen();
        let any_non_cbv = plan.any_non_cbv;
        let mut fresh = [0u64; 4];
        let mut group_heaps_mask = 0u16;
        let mut group_heaps: [std::mem::MaybeUninit<(u64, &'static crate::descriptor::Heap, &'static crate::descriptor::host::HostHeap)>; 16] =
            [const { std::mem::MaybeUninit::uninit() }; 16];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        if any_non_cbv {
            for (gi, group) in plan.groups.iter().enumerate() {
                let slot = group.slot;
                let needs_snapshot = group.has_cbv
                    || match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(&Root::Table(table)) => {
                            if let Some(heap) = self.heap_of(table)
                                && let Some(host) = heap.host()
                            {
                                if gi < group_heaps.len() {
                                    group_heaps[gi].write((table, heap, host));
                                    group_heaps_mask |= 1u16 << gi;
                                }
                                group.needs_snapshot(heap, host.count(), table)
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                if needs_snapshot {
                    fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                }
            }
            if !plan.direct.is_empty() {
                let _p2_tdir = crate::phase2_prof::span(crate::phase2_prof::t::TBL_DIRECT);
                for &(g, e) in &plan.direct {
                    let group = &plan.groups[g];
                    if !selected_slot(&fresh, group.slot) {
                        self.table_entry(list, &group.entries[e], compute);
                    }
                }
            }
        }
        let plan_ptr = std::ptr::from_ref(plan) as usize;
        for (gi, group) in plan.groups.iter().enumerate() {
            let slot = group.slot;
            if any_non_cbv && !selected_slot(&fresh, slot) {
                continue;
            }
            let (table, heap, host) = if any_non_cbv
                && gi < group_heaps.len()
                && (group_heaps_mask & (1u16 << gi)) != 0
            {
                // SAFETY: bit `gi` in `group_heaps_mask` was set right after `write(...)`.
                unsafe { group_heaps[gi].assume_init() }
            } else {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                    continue;
                };
                let Some(heap) = self.heap_of(table) else {
                    continue;
                };
                let Some(host) = heap.host() else {
                    continue;
                };
                (table, heap, host)
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let mut selected: Few<u32, 4> = Few::default();
            if !group.indexed.is_empty() {
                for index in &group.indexed {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    let slot_idx = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                    if !selected.contains(&slot_idx) {
                        selected.push(slot_idx);
                    }
                }
                if selected.len() > 1 {
                    selected.sort_unstable();
                }
            }
            let mut n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let mut union_read_mask = 0u64;
            let mut is_stage_unioned = false;
            let mut su_idx: Option<usize> = None;
            let mut su_cached: Option<(u64, u8)> = None;
            let mut share = false;
            let mut sparse_mask = 0u64;
            if !stage_unions.is_empty()
                && let Some((idx, su)) = stage_unions
                    .iter()
                    .enumerate()
                    .find(|(_, u)| u.eligible && u.stage_count >= 2 && u.table == table && u.heap_ptr == heap_ptr)
            {
                // Stage 1 (PS) direct handoff: when Stage 0 (VS/MS) already built/verified
                // this exact `(table, heap_ptr, n, active_mask)` at the same `(list.epoch(),
                // GPU_WRITE_GEN)` and Stage 1 has no non-CBV/selected readers (so `ready_once`
                // and `sync_hit_readers` are not needed), skip `fresh_tables` HashMap lookup.
                // Stages with SRV/UAV/selected slots fall through with `su_cached` (zero
                // re-hash) into `fresh_tables` so `known.find_ready` (`ready_once`) and
                // `sync_cached_table_cbvs` run identically to W30.
                if cfg.slice4_union
                    && su.built_valid
                    && !group.has_non_cbv
                    && selected.is_empty()
                    && su.built_list_epoch == list.epoch()
                    && su.built_wgen == GPU_WRITE_GEN.get()
                {
                    let _p2_fhit = crate::phase2_prof::span(crate::phase2_prof::t::TBL_FRESH_HIT);
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FRESH_HIT);
                    note_fresh_dedup(0);
                    note_frame_table_cache(4);
                    let built_first = su.built_first;
                    let built_tex_mask = su.built_tex_mask;
                    if built_tex_mask != 0
                        && let Some(title) = heap
                            .index(table)
                            .filter(|first| first + su.n <= host.count().min(heap.mirrored_limit()))
                    {
                        let mut m = built_tex_mask;
                        while m != 0 {
                            let k = m.trailing_zeros();
                            m &= m - 1;
                            if group.slot_kind[k as usize] != SLOT_KIND_UNUSED {
                                host.texture_slot_tabled(title + k, true);
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    out.push((slot, built_first * 32));
                    continue;
                }
                n = su.n;
                sparse_mask = if su.active_mask.count_ones() < su.n {
                    su.active_mask
                } else {
                    0
                };
                union_read_mask = su.read_mask;
                is_stage_unioned = true;
                su_idx = Some(idx);
                if su.has_cached {
                    su_cached = Some((su.cached_hash, su.cached_flags));
                }
            } else {
                share = share_on && group.indexed.is_empty() && !group.has_uav && n <= 64;
                // Static-only sparse mask (`VICTORY_SPARSE_TABLES=1`): when `resource::track`
                // proves this shader reads only a strict subset of `0..n`, hash & populate
                // ONLY those slots instead of wasting CPU & GPU-BAR writes on unused slots.
                if !share && selected.is_empty() && n <= 64 && sparse_on {
                    let m = plan.static_mask(shader, gi) & mask_for_n(n);
                    if m != 0 && m.count_ones() < n {
                        sparse_mask = m;
                    }
                }
            }
            let content_keyed = n <= 64;
            let active_mask = if sparse_mask != 0 {
                sparse_mask
            } else if content_keyed {
                mask_for_n(n)
            } else {
                u64::MAX
            };
            let slot_mask = if sparse_mask != 0 { sparse_mask } else { u64::MAX };
            // The table and what its entries hold (record words). Cache up to
            // 64 records on the stack without zero-initializing unused slots.
            // Stage-unioned slot 0 shares `union_words` directly between Stage 0
            // (VS/MS) and Stage 1 (PS) so Stage 1 avoids re-reading title memory.
            let mut local_words = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
            let use_union_buf = su_idx == Some(0);
            let cached_words: &mut [std::mem::MaybeUninit<[u32; 3]>; 64] = if use_union_buf {
                union_words
            } else {
                &mut local_words
            };
            let cached_len = (n as usize).min(64);
            let mut words_populated = use_union_buf && su_cached.is_some() && *union_words_valid;
            let (key, mut tbl_flags) = if let Some((h, flags)) = su_cached {
                // Stage 1 (PS) of a stage-unioned draw reuses Stage 0 (VS/MS)'s exact
                // hash over the identical live table VA without re-reading or re-hashing
                // all `n` records (~6,100 full table scans saved/frame).
                (
                    (if content_keyed { heap_ptr as u64 } else { table }, n, active_mask, h),
                    flags,
                )
            } else {
                let _p2_thash = crate::phase2_prof::span(crate::phase2_prof::t::TBL_HASH);
                let (h, flags) = if sparse_mask != 0 {
                    hash_table_records_masked_with_flags(table, sparse_mask, cached_words)
                } else {
                    hash_table_records_with_flags(table, n, cached_words)
                };
                words_populated = true;
                if use_union_buf {
                    *union_words_valid = true;
                }
                if let Some(idx) = su_idx {
                    stage_unions[idx].cached_hash = h;
                    stage_unions[idx].cached_flags = flags;
                    stage_unions[idx].has_cached = true;
                }
                // Content-key `n <= 64` tables by `heap_ptr` instead of descending Zone-2
                // `table` VA so repeated identical tables inside one command list deduplicate
                // (guarded by exact masked `[u32; 3]` word equality below).
                (
                    (if content_keyed { heap_ptr as u64 } else { table }, n, active_mask, h),
                    flags,
                )
            };
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (plan_ptr, plan.direct.len(), stores_on, tested_depth);
            let mut title_first_cache: Option<Option<u32>> = None;
            let mut get_title_first = || -> Option<u32> {
                *title_first_cache.get_or_insert_with(|| {
                    heap.index(table)
                        .filter(|first| first + n <= host.count().min(heap.mirrored_limit()))
                })
            };
            let group_tag = ((plan_ptr as u64) << 4) ^ (gi as u64);
            let mut share_gens = (0u64, 0u64, 0u64);
            let mut fresh_collision = false;
            let mut checked_share = !share;
            let mut hit_done = false;
            let mut cur_frame = 0u64;
            let mut cur_host_id = 0u64;
            let mut cur_low_free = false;
            let mut cur_heap_slab_gen = 0u64;
            let mut cur_fg = 0u64;
            let mut cur_sg = 0u64;
            let mut cur_lv_epochs = (0u64, 0u64, 0u64);
            let mut ft_key = FrameTableKey::default();
            let mut use_tls_cache = false;
            let mut cache_bypassed = false;
            let mut cache_checked = false;
            loop {
                let mut drop_l1 = false;
                if let Some(known) = self.fresh_tables.get_mut(&key) {
                    let tex_ok = (known.tex_mask == 0 && content_keyed)
                        || known.tex_epoch == crate::descriptor::host::texture_view_epoch();
                    let tlas_ok = !known.has_rtas
                        || known.tlas_epoch == crate::rtas::tlas_view_epoch();
                    if !tex_ok || !tlas_ok {
                        drop_l1 = true;
                    }
                    let words_ok = if !tex_ok || !tlas_ok {
                        false
                    } else if !content_keyed {
                        true
                    } else if su_cached.is_some() {
                        // Same-draw Stage-1 union hit: Stage 0 just built/verified this
                        // exact `(table, n, active_mask, hash)` entry in `fresh_tables`.
                        known.table_va == table
                    } else {
                        (known.table_va == table || !known.has_deferred_cbv)
                            && known.words_match(&self.fresh_words, cached_words, cached_len, sparse_mask)
                    };
                    if words_ok {
                        let cached_at = |k: u32| -> [u32; 3] {
                            if words_populated
                                && (k as usize) < cached_len
                                && (sparse_mask == 0 || (sparse_mask & (1u64 << k)) != 0)
                            {
                                // SAFETY: index `k` was initialized by `hash_table_records*`.
                                unsafe { cached_words[k as usize].assume_init() }
                            } else {
                                // SAFETY: a descriptor slot in title memory.
                                unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() }
                            }
                        };
                        let cur_write_epoch = list.write_epoch();
                        let cur_wgen = GPU_WRITE_GEN.get();
                        let mut cbv_ok = true;
                        if known.uses_primary_in_place
                            || known.in_place_cbv_mask != 0
                            || known.shadow_cbv_mask != 0
                        {
                            let write_cut = known.cbv_epoch != cur_write_epoch;
                            let wgen_changed =
                                known.shadow_cbv_mask != 0 && known.shadow_cbv_wgen != cur_wgen;
                            if write_cut || wgen_changed {
                                let cbv_refresh_epoch = &mut self.cbv_refresh_epoch;
                                let cbv_pages = &mut self.cbv_pages;
                                cbv_ok = crate::descriptor::host::sync_cached_table_cbvs(
                                    list,
                                    recording,
                                    cur_write_epoch,
                                    crate::shadow::buffers_removed() as u32,
                                    cur_wgen,
                                    write_cut,
                                    known.uses_primary_in_place,
                                    known.primary_cbv_slot,
                                    known.in_place_cbv_mask,
                                    known.shadow_cbv_mask,
                                    &cached_at,
                                    |shadow, addr, sz| {
                                        refresh_cbv_pages_in(
                                            cbv_refresh_epoch,
                                            cbv_pages,
                                            list,
                                            shadow,
                                            addr,
                                            sz,
                                        );
                                    },
                                );
                                if cbv_ok {
                                    known.cbv_epoch = cur_write_epoch;
                                    known.shadow_cbv_wgen = GPU_WRITE_GEN.get();
                                }
                            }
                        }
                        if cbv_ok {
                            let _p2_fhit = crate::phase2_prof::span(crate::phase2_prof::t::TBL_FRESH_HIT);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FRESH_HIT);
                            note_fresh_dedup(usize::from(known.table_va != table));
                            if is_stage_unioned && known.table_va == table {
                                note_frame_table_cache(4);
                            }
                            if known.table_va != table
                                || (known.tex_mask != 0 && is_stage_unioned)
                            {
                                if let Some(title) = get_title_first() {
                                    if known.table_va != table {
                                        let frame = crate::frame::current();
                                        if sparse_mask != 0 {
                                            host.slots_tabled_mask(title, sparse_mask, frame);
                                        } else if n <= 64 {
                                            host.slots_tabled(title, n, frame);
                                        }
                                    }
                                    if known.tex_mask != 0 {
                                        let mut m = known.tex_mask;
                                        while m != 0 {
                                            let k = m.trailing_zeros();
                                            m &= m - 1;
                                            let read = group.slot_kind[k as usize] != SLOT_KIND_UNUSED;
                                            if read || known.table_va != table {
                                                host.texture_slot_tabled(title + k, read);
                                                if read {
                                                    host.mirror_after(list, title + k, table + u64::from(k) * 32);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            let first = known.first;
                            if let Some(idx) = su_idx {
                                stage_unions[idx].built_first = first;
                                stage_unions[idx].built_tex_mask = known.tex_mask;
                                stage_unions[idx].built_list_epoch = list.epoch();
                                stage_unions[idx].built_wgen = GPU_WRITE_GEN.get();
                                stage_unions[idx].built_valid = true;
                            }
                            // This reader had it brought up to date, and no writes/state-changes
                            // happened in the list since: nothing to do again.
                            // Note: `sync_cached_table_cbvs` has ALREADY executed above (never skipped!).
                            let once = ready_once_on && selected.is_empty() && !group.has_uav;
                            let srv_skip_ok = stage_srv_fast && once && group.srv_only_fast && !known.has_rtas;
                            let start_we = list.write_epoch();
                            let start_list_epoch = list.epoch();
                            if srv_skip_ok {
                                if group.srv_only_mask == 0 {
                                    out.push((slot, first * 32));
                                    hit_done = true;
                                    break;
                                }
                                if let Some(depth) = known.srv_ready_fast(
                                    start_list_epoch,
                                    start_we,
                                    tested_depth,
                                    compute,
                                    group.srv_only_mask,
                                ) {
                                    if depth {
                                        TESTED_DEPTH.set((tested_depth, true));
                                    }
                                    out.push((slot, first * 32));
                                    hit_done = true;
                                    break;
                                }
                            }
                            if once
                                && known.epoch == start_we
                                && let Some(depth) = known.find_ready(&self.fresh_ready_overflow, reader)
                            {
                                if depth {
                                    TESTED_DEPTH.set((tested_depth, true));
                                }
                                out.push((slot, first * 32));
                                hit_done = true;
                                break;
                            }
                            let mut we = start_we;
                            let skip_srv_mask = if srv_skip_ok {
                                known.srv_skip_mask(start_list_epoch, start_we, tested_depth, compute)
                            } else {
                                0
                            };
                            let skipped_depth = if !compute
                                && skip_srv_mask != 0
                                && (group.srv_only_mask & skip_srv_mask & known.srv_ready_gfx_depth_mask) != 0
                            {
                                TESTED_DEPTH.set((tested_depth, true));
                                true
                            } else {
                                false
                            };
                            let (synced_depth, synced_depth_mask) = if group.has_non_cbv || !selected.is_empty() {
                                sync_hit_readers(
                                    &mut self.srv_readable,
                                    list,
                                    group,
                                    &selected,
                                    table,
                                    &cached_at,
                                    reset_gen,
                                    tested_depth,
                                    compute,
                                    skip_srv_mask,
                                    &mut we,
                                )
                            } else {
                                (false, 0)
                            };
                            let depth = skipped_depth || synced_depth;
                            if once {
                                let end_list_epoch = list.epoch();
                                if srv_skip_ok
                                    && group.srv_only_mask != 0
                                    && end_list_epoch == start_list_epoch
                                {
                                    let newly_ready = if we == start_we {
                                        group.srv_only_mask
                                    } else {
                                        group.srv_only_mask & !skip_srv_mask
                                    };
                                    known.note_srv_ready(
                                        end_list_epoch,
                                        we,
                                        tested_depth,
                                        compute,
                                        newly_ready,
                                        synced_depth_mask,
                                    );
                                }
                                // (The write epoch as it is now: what this changed itself it
                                // need not do again.)
                                let epoch = we;
                                if known.epoch != epoch {
                                    known.epoch = epoch;
                                    known.clear_ready();
                                }
                                known.push_ready(&mut self.fresh_ready_overflow, reader, depth);
                            }
                            out.push((slot, first * 32));
                            hit_done = true;
                            break;
                        } else {
                            drop_l1 = true;
                            fresh_collision = true;
                        }
                    } else {
                        fresh_collision = true;
                    }
                }
                if drop_l1 {
                    self.fresh_tables.remove(&key);
                }
                // Populate `cached_words` lazily if Stage 1 skipped hashing and somehow missed L1.
                if !words_populated {
                    let (_, flags) = if sparse_mask != 0 {
                        hash_table_records_masked_with_flags(table, sparse_mask, cached_words)
                    } else {
                        hash_table_records_with_flags(table, n, cached_words)
                    };
                    tbl_flags = flags;
                    words_populated = true;
                    if use_union_buf {
                        *union_words_valid = true;
                    }
                }
                if !cache_checked {
                    cache_checked = true;
                    let eligible = table_cache
                        && content_keyed
                        && !share
                        && !(group.has_cbv && !port_cbv_on && !native_cbv_256);
                    if eligible {
                        if bypass_on
                            && TABLE_CACHEABILITY.with(|cell| {
                                cell.borrow_mut().should_bypass(
                                    group_tag,
                                    tbl_flags,
                                    port_cbv_on || native_cbv_256,
                                    cbv_direct_ok,
                                )
                            })
                        {
                            cache_bypassed = true;
                            note_frame_table_cache(10);
                        } else {
                            use_tls_cache = true;
                        }
                    }
                }
                if use_tls_cache {
                    let cached_at = |k: u32| -> [u32; 3] {
                        if (k as usize) < cached_len
                            && (sparse_mask == 0 || (sparse_mask & (1u64 << k)) != 0)
                        {
                            // SAFETY: index `k` was initialized by `hash_table_records*`.
                            unsafe { cached_words[k as usize].assume_init() }
                        } else {
                            // SAFETY: a descriptor slot in title memory.
                            unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() }
                        }
                    };
                    cur_frame = crate::frame::current();
                    cur_host_id = host.id();
                    let dyn_cap = host.dynamic_cap();
                    let huge_heap = dyn_cap >= 1_500_000;
                    let big_heap = dyn_cap >= 512 * 1024;
                    let frame_window = if huge_heap {
                        24u64
                    } else if big_heap {
                        16u64
                    } else {
                        2u64
                    };
                    cur_low_free = host.dynamic_free()
                        < if huge_heap {
                            131_072
                        } else if big_heap {
                            65_536
                        } else {
                            32_768
                        };
                    cur_heap_slab_gen = host.slab_invalidation_gen();
                    cur_fg = crate::descriptor::forget_gen();
                    cur_sg = crate::shadow::buffers_removed();
                    cur_lv_epochs = crate::descriptor::host::list_views_epochs();
                    ft_key = FrameTableKey::new(
                        cur_host_id,
                        host.raw_twins_base(),
                        n,
                        port_cbv_mode,
                        host.has_amd_direct(),
                        active_mask,
                        key.3,
                    );
                    let mut hit_from_shared = false;
                    let mut hit_shadows = PinnedTableShadows::new();
                    let mut tls_hit = FRAME_TABLE_CACHE.with(|cell| {
                        let mut cache = cell.borrow_mut();
                        let (retired, reason) = cache.sync_epochs(
                            cur_frame,
                            frame_window,
                            cur_host_id,
                            cur_heap_slab_gen,
                            cur_sg,
                            cur_lv_epochs,
                            cur_low_free,
                            || crate::host::submissions().0,
                        );
                        if retired > 0 {
                            note_frame_table_cache_by(3, retired as u64);
                            if (1..=4).contains(&reason) {
                                note_frame_table_cache_by(4 + usize::from(reason), retired as u64);
                            }
                        }
                        let mut sg_evicted = false;
                        let hit = cache.lookup_with_pins(
                            &ft_key,
                            cached_words,
                            cached_len,
                            sparse_mask,
                            cur_fg,
                            cur_sg,
                            crate::descriptor::host::texture_view_epoch,
                            crate::descriptor::is_view_live,
                            &mut sg_evicted,
                            &mut hit_shadows,
                        );
                        if sg_evicted {
                            note_frame_table_cache(6);
                        }
                        hit
                    });
                    if tls_hit.is_none() && !cur_low_free {
                        let cur_lv_any_clear = crate::descriptor::host::list_views_any_clear_gen();
                        tls_hit = shared_hit_mirror_lookup(
                            &ft_key,
                            cached_words,
                            cached_len,
                            sparse_mask,
                            cur_frame,
                            cur_host_id,
                            cur_heap_slab_gen,
                            (cur_lv_epochs.0, cur_lv_epochs.1),
                            cur_lv_any_clear,
                            cur_fg,
                            cur_sg,
                            crate::descriptor::host::texture_view_epoch,
                            &mut hit_shadows,
                        );
                        if tls_hit.is_some() {
                            hit_from_shared = true;
                        } else {
                            let mut sh_sg_evicted = false;
                            tls_hit = shared_frame_table_lookup(
                                &ft_key,
                                cached_words,
                                cached_len,
                                sparse_mask,
                                cur_frame,
                                cur_host_id,
                                cur_heap_slab_gen,
                                (cur_lv_epochs.0, cur_lv_epochs.1),
                                cur_lv_any_clear,
                                cur_fg,
                                cur_sg,
                                cur_low_free,
                                crate::descriptor::host::texture_view_epoch,
                                crate::descriptor::is_view_live,
                                &mut sh_sg_evicted,
                                &mut hit_shadows,
                            );
                            if sh_sg_evicted {
                                note_frame_table_cache(6);
                            }
                            if let Some((ref entry, ref slab)) = tls_hit {
                                hit_from_shared = true;
                                shared_hit_mirror_store(
                                    ft_key,
                                    *entry,
                                    slab,
                                    cached_words,
                                    cached_len,
                                    sparse_mask,
                                    &hit_shadows,
                                    cur_frame,
                                    cur_host_id,
                                    cur_heap_slab_gen,
                                    (cur_lv_epochs.0, cur_lv_epochs.1),
                                    cur_lv_any_clear,
                                );
                            }
                        }
                    } else if cur_low_free {
                        clear_shared_hit_mirror();
                    }
                    if let Some((entry, slab)) = tls_hit {
                        // Pin every backing `Shadow.buffer` onto `list` BEFORE any draw/sync so
                        // `shadow::let_go_idle` can never free a buffer referenced by a cached
                        // Zone-2 descriptor table (`keep_in_heap = false`) while `list` is in flight!
                        for s in hit_shadows.iter() {
                            s.touch();
                            list.keep(&s.buffer);
                        }
                        let cur_write_epoch = list.write_epoch();
                        let cur_wgen = GPU_WRITE_GEN.get();
                        let cbv_ok = if entry.uses_primary_in_place
                            || entry.in_place_cbv_mask != 0
                            || entry.shadow_cbv_mask != 0
                        {
                            let cbv_refresh_epoch = &mut self.cbv_refresh_epoch;
                            let cbv_pages = &mut self.cbv_pages;
                            crate::descriptor::host::sync_cached_table_cbvs(
                                list,
                                recording,
                                cur_write_epoch,
                                cur_sg as u32,
                                cur_wgen,
                                false,
                                entry.uses_primary_in_place,
                                entry.primary_cbv_slot,
                                entry.in_place_cbv_mask,
                                entry.shadow_cbv_mask,
                                &cached_at,
                                |shadow, addr, sz| {
                                    refresh_cbv_pages_in(
                                        cbv_refresh_epoch,
                                        cbv_pages,
                                        list,
                                        shadow,
                                        addr,
                                        sz,
                                    );
                                },
                            )
                        } else {
                            true
                        };
                        if cbv_ok {
                            let _p2_fhit = crate::phase2_prof::span(crate::phase2_prof::t::TBL_FRESH_HIT);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FRESH_HIT);
                            note_frame_table_cache(0);
                            if hit_from_shared {
                                note_frame_table_cache(9);
                            }
                            if bypass_on && (tbl_flags & TBL_FLAG_HAS_RING_CBV) != 0 {
                                TABLE_CACHEABILITY.with(|cell| cell.borrow_mut().note_hit(group_tag));
                            }
                            note_fresh_dedup(usize::from(entry.table_va != table));
                            self.pin_frame_slab(&slab);
                            if let Some(title) = get_title_first() {
                                if sparse_mask != 0 {
                                    host.slots_tabled_mask(title, sparse_mask, cur_frame);
                                } else if n <= 64 {
                                    host.slots_tabled(title, n, cur_frame);
                                }
                                if entry.tex_mask != 0 {
                                    let mut m = entry.tex_mask;
                                    while m != 0 {
                                        let k = m.trailing_zeros();
                                        m &= m - 1;
                                        let read = group.slot_kind[k as usize] != SLOT_KIND_UNUSED;
                                        host.texture_slot_tabled(title + k, read);
                                        if read {
                                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                                        }
                                    }
                                }
                            }
                            let start_we = list.write_epoch();
                            let mut we = start_we;
                            let (depth, depth_mask) = if group.has_non_cbv || !selected.is_empty() {
                                sync_hit_readers(
                                    &mut self.srv_readable,
                                    list,
                                    group,
                                    &selected,
                                    table,
                                    &cached_at,
                                    reset_gen,
                                    tested_depth,
                                    compute,
                                    0,
                                    &mut we,
                                )
                            } else {
                                (false, 0)
                            };
                            let once = ready_once_on && selected.is_empty() && !group.has_uav;
                            let (words_off, words_len) = push_active_words_into(
                                &mut self.fresh_words,
                                cached_words,
                                cached_len,
                                sparse_mask,
                            );
                            let (initial_epoch, initial_ready_len, initial_ready0) = if once {
                                (we, 1u8, FreshReader { key: reader, depth })
                            } else {
                                (0, 0u8, FreshReader::default())
                            };
                            let (
                                srv_ready_list_epoch,
                                srv_ready_write_epoch,
                                srv_ready_tested_depth,
                                srv_ready_gfx_mask,
                                srv_ready_gfx_depth_mask,
                                srv_ready_cs_mask,
                            ) = if stage_srv_fast
                                && once
                                && group.srv_only_fast
                                && !entry.has_rtas
                                && group.srv_only_mask != 0
                                && we == start_we
                            {
                                let le = list.epoch();
                                if compute {
                                    (le, we, tested_depth, 0, 0, group.srv_only_mask)
                                } else {
                                    (le, we, tested_depth, group.srv_only_mask, depth_mask, 0)
                                }
                            } else {
                                (0, 0, 0, 0, 0, 0)
                            };
                            self.fresh_tables.insert(
                                key,
                                FreshTable {
                                    first: entry.first,
                                    words_off,
                                    words_len,
                                    has_deferred_cbv: false,
                                    has_rtas: entry.has_rtas,
                                    uses_primary_in_place: entry.uses_primary_in_place,
                                    primary_cbv_slot: entry.primary_cbv_slot,
                                    in_place_cbv_mask: entry.in_place_cbv_mask,
                                    shadow_cbv_mask: entry.shadow_cbv_mask,
                                    tex_epoch: entry.tex_epoch,
                                    tlas_epoch: 0,
                                    tex_mask: entry.tex_mask,
                                    cbv_epoch: cur_write_epoch,
                                    shadow_cbv_wgen: GPU_WRITE_GEN.get(),
                                    ready_len: initial_ready_len,
                                    ready_overflow_head: u32::MAX,
                                    table_va: table,
                                    epoch: initial_epoch,
                                    ready0: initial_ready0,
                                    srv_ready_list_epoch,
                                    srv_ready_write_epoch,
                                    srv_ready_tested_depth,
                                    srv_ready_gfx_mask,
                                    srv_ready_gfx_depth_mask,
                                    srv_ready_cs_mask,
                                },
                            );
                            if let Some(idx) = su_idx {
                                stage_unions[idx].built_first = entry.first;
                                stage_unions[idx].built_tex_mask = entry.tex_mask;
                                stage_unions[idx].built_list_epoch = list.epoch();
                                stage_unions[idx].built_wgen = GPU_WRITE_GEN.get();
                                stage_unions[idx].built_valid = true;
                            }
                            out.push((slot, entry.first * 32));
                            hit_done = true;
                            break;
                        } else if hit_from_shared {
                            shared_hit_mirror_remove(&ft_key);
                            shared_frame_table_remove(&ft_key);
                        } else {
                            FRAME_TABLE_CACHE.with(|cell| {
                                cell.borrow_mut().remove(&ft_key);
                            });
                        }
                    }
                }
                if checked_share {
                    break;
                }
                checked_share = true;
                let (off, len) =
                    push_active_words_into(&mut self.fresh_words, cached_words, cached_len, sparse_mask);
                let packed_slice = &self.fresh_words[off as usize..off as usize + usize::from(len)];
                share_gens = (
                    crate::descriptor::forget_gen(),
                    crate::shadow::buffers_removed(),
                    crate::descriptor::host::texture_view_epoch(),
                );
                let cache_key = (host.heap.as_raw() as usize, (key.1, key.3));
                if let Some(shared) = shared_tables(cache_key, |tables| {
                    tables.get(&cache_key).and_then(std::sync::Weak::upgrade)
                })
                .filter(|s| s.matches(slot_mask, packed_slice, share_gens.0, share_gens.1, share_gens.2))
                {
                    SHARE_TABLE_STATS[0].fetch_add(1, Ordering::Relaxed);
                    if let Some(title) = get_title_first() {
                        let frame = if cur_frame != 0 { cur_frame } else { crate::frame::current() };
                        host.slots_tabled(title, n, frame);
                        let mut m = shared.tex_mask;
                        while m != 0 {
                            let k = m.trailing_zeros();
                            m &= m - 1;
                            let read = group.slot_kind[k as usize] != SLOT_KIND_UNUSED;
                            host.texture_slot_tabled(title + k, read);
                            if read {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    self.fresh_tables.insert(
                        key,
                        FreshTable {
                            first: shared.first,
                            words_off: off,
                            words_len: len,
                            has_deferred_cbv: false,
                            has_rtas: shared.has_rtas,
                            uses_primary_in_place: false,
                            primary_cbv_slot: u8::MAX,
                            in_place_cbv_mask: 0,
                            shadow_cbv_mask: 0,
                            tex_epoch: share_gens.2,
                            tlas_epoch: 0,
                            tex_mask: shared.tex_mask,
                            cbv_epoch: list.write_epoch(),
                            shadow_cbv_wgen: GPU_WRITE_GEN.get(),
                            ready_len: 0,
                            ready_overflow_head: u32::MAX,
                            table_va: table,
                            epoch: 0,
                            ready0: FreshReader::default(),
                            srv_ready_list_epoch: 0,
                            srv_ready_write_epoch: 0,
                            srv_ready_tested_depth: 0,
                            srv_ready_gfx_mask: 0,
                            srv_ready_gfx_depth_mask: 0,
                            srv_ready_cs_mask: 0,
                        },
                    );
                    self.shared_held.push(shared);
                    continue;
                } else {
                    self.fresh_words.truncate(off as usize);
                    SHARE_TABLE_STATS[1].fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
            if hit_done {
                continue;
            }
            if fresh_collision {
                note_fresh_dedup(3);
            } else {
                note_fresh_dedup(2);
            }
            if use_tls_cache {
                note_frame_table_cache(1);
            }
            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FRESH_MISS);
            let mut tls_alloc: Option<(u8, u64, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> = None;
            let first = {
                let _p2_dyn = crate::phase2_prof::span(crate::phase2_prof::t::TBL_DYN);
                if use_tls_cache {
                    let dyn_cap = host.dynamic_cap();
                    let max_slabs = if dyn_cap >= 1_500_000 {
                        FrameTableCache::MAX_SLABS
                    } else if dyn_cap >= 512 * 1024 {
                        FrameTableCache::MAX_SLABS_MEDIUM
                    } else {
                        FrameTableCache::MAX_SLABS_SMALL
                    };
                    let (allocated, rotated) = FRAME_TABLE_CACHE.with(|cell| {
                        cell.borrow_mut().alloc_slots_with_evict(
                            n,
                            max_slabs,
                            || crate::host::submissions().0,
                            |min| host.alloc_zone2_slab(heap_ptr, min),
                        )
                    });
                    if rotated > 0 {
                        note_frame_table_cache_by(3, rotated as u64);
                        note_frame_table_cache_by(5, rotated as u64);
                    }
                    if let Some((slot_first, slab_idx, slab_gen, slab)) = allocated {
                        self.pin_frame_slab(&slab);
                        tls_alloc = Some((slab_idx, slab_gen, slab));
                        slot_first
                    } else {
                        let Some(first) = self.alloc_dynamic(heap_ptr, host, n) else {
                            return false;
                        };
                        first
                    }
                } else {
                    let Some(first) = (if share {
                        host.dynamic(n)
                    } else {
                        self.alloc_dynamic(heap_ptr, host, n)
                    }) else {
                        // No room: the draw must not run with the title's own
                        // offsets (slots never made for it); `bind` drops it.
                        return false;
                    };
                    first
                }
            };
            let title_first = get_title_first();
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                let _p2_dyn = crate::phase2_prof::span(crate::phase2_prof::t::TBL_DYN);
                let frame = if cur_frame != 0 { cur_frame } else { crate::frame::current() };
                if sparse_mask != 0 {
                    // Only mark slots actually populated by this sparse table so
                    // `sync_heaps` still mirrors and uploads bindless textures
                    // residing in skipped holes of `title..title+n`.
                    host.slots_tabled_mask(title, sparse_mask, frame);
                } else if n <= 64 {
                    host.slots_tabled(title, n, frame);
                } else {
                    for k in (0..n).filter(|&k| group.entry(k).is_some()) {
                        host.slots_tabled(title + k, 1, frame);
                    }
                }
            }
            let mut copy_batch = crate::descriptor::host::CopyBatch::new();
            let mut shareable = share;
            let mut has_deferred_cbv = false;
            let mut has_rtas = false;
            let mut uses_primary_in_place = false;
            let mut primary_cbv_slot = u8::MAX;
            let mut primary_cbv_ptr = 0usize;
            let mut in_place_cbv_mask = 0u64;
            let mut shadow_cbv_mask = 0u64;
            let mut share_tex_mask = 0u64;
            let mut uses_list_views = false;
            let mut table_shadows = crate::descriptor::host::TableShadowCollector::new(tls_alloc.is_some());
            let once_new = ready_once_on && selected.is_empty() && !group.has_uav;
            let list_epoch_before_new = list.epoch();
            let write_epoch_before_new = list.write_epoch();
            let mut built_srv_ready_mask = 0u64;
            let mut built_srv_depth_mask = 0u64;
            let depth_before_new = TESTED_DEPTH.get();
            if once_new {
                TESTED_DEPTH.set((tested_depth, false));
            }
            // Ascending O(1) cursors for `k >= 64` and `selected`; `k < 64` uses
            // direct O(1) `group.slot_kind[k]` lookup (0 pointer chases).
            let mut entry_pos = 0usize;
            let mut sel_pos = 0usize;
            let selected_empty = selected.is_empty();
            let effective_read_mask = group.read_mask | union_read_mask;
            let has_amd_direct = host.has_amd_direct();
            let gpu_reloc_active = host.gpu_reloc_active();
            let has_twins_table = host.has_raw_twins_for(first, n);
            let cbv_ephemeral_ok = port_cbv_mode >= 2 && (port_cbv_mode == 5 || has_twins_table);
            let table_sec_dirty = has_amd_direct && host.any_sec_dirty(first, n);
            let table_twins_dirty = host.any_twin_set(first, n);
            let mut write_epoch = list.write_epoch();
            let mut wgen = GPU_WRITE_GEN.get();
            let mut cbv_ip_cnt = 0u64;
            let mut cbv_ip_bytes = 0u64;
            let mut cbv_sh_cnt = 0u64;
            let mut cbv_sh_bytes = 0u64;
            let mut cbv_n256_cnt = 0u64;
            let mut cbv_n256_bytes = 0u64;
            let mut cbv_n256_fb = 0u64;
            let mut run_slot = |mut lv: Option<&mut crate::descriptor::host::ListViewsSession<'_>>,
                                copy_batch: &mut crate::descriptor::host::CopyBatch,
                                k: u32| {
                let used_kind = if k < 64 {
                    let code = group.slot_kind[k as usize];
                    if code != SLOT_KIND_FALLBACK {
                        slot_kind_to_resource_type(code)
                    } else {
                        group.entry(k).map(|u| u.kind)
                    }
                } else {
                    while let Some(&(desc, _)) = group.by_descriptor.get(entry_pos)
                        && desc < k
                    {
                        entry_pos += 1;
                    }
                    group
                        .by_descriptor
                        .get(entry_pos)
                        .filter(|&&(desc, _)| desc == k)
                        .map(|&(_, idx)| group.entries[idx].kind)
                };
                let is_selected = if selected_empty {
                    false
                } else {
                    while let Some(&sel_k) = selected.get(sel_pos)
                        && sel_k < k
                    {
                        sel_pos += 1;
                    }
                    used_kind.is_none() && selected.get(sel_pos) == Some(&k)
                };
                let index = first + k;
                let words = if (k as usize) < cached_len {
                    // SAFETY: `run_slot` is only called for active indices initialized by `hash_table_records*`.
                    unsafe { cached_words[k as usize].assume_init() }
                } else {
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() }
                };
                if words[0] != crate::descriptor::VIEW_TAG {
                    host.make_null_into(index, copy_batch, share, table_twins_dirty);
                    if used_kind.is_some() {
                        once!(slot, "a table entry without a view");
                    }
                    return;
                }
                let kind_bits = words[2] >> crate::descriptor::KIND_SHIFT;
                // Fast path when `PORT_CBV=0` and `VICTORY_NATIVE_CBV_256=0`: inline constant
                // views never live in `ListViews`, so skip TLS HashMap miss + double `view_at`.
                if !port_cbv_on
                    && !native_cbv_256
                    && kind_bits == crate::descriptor::CONSTANT
                    && let Some((address, size)) = crate::descriptor::inline_constant(words)
                {
                    shareable = false;
                    has_deferred_cbv = true;
                    let _p2_cbv = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_CBV_DEFER);
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_FALLBACK);
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PORT_OFF);
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_COPY);
                    crate::phase2_prof::inc_by(crate::phase2_prof::c::CBV_OK_COPY_BYTES, u64::from(size));
                    let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                        host.make_null(index);
                        return;
                    };
                    let slot = (std::ptr::from_ref(heap) as usize, index);
                    list.defer_constants(to, address as *const u8, size as usize, slot);
                    let raw_ptr = buffer.as_raw() as usize;
                    let base = if self.scratch_base.0 == raw_ptr {
                        self.scratch_base.1
                    } else {
                        // SAFETY: live scratch upload buffer.
                        let b = unsafe { buffer.GetGPUVirtualAddress() };
                        self.scratch_base = (raw_ptr, b);
                        b
                    };
                    host.constant_at_known(index, &buffer, gpu, gpu.saturating_sub(base), size);
                    return;
                }
                // Zero-COM, zero-`ListViews`-HashMap AMD direct GPU-BAR path for
                // ephemeral `View::Constant` (~12.5k/frame) and `View::Placed` raw /
                // structured-as-raw buffer SRVs (~42k/frame), backed by isolated 2-way
                // L2 MRUs inside `ListViews`. Probes `placed_mru` FIRST (skipping
                // `is_placed_buffer_srv_words` on all ~30k/f MRU hits), then guards
                // `placed_mru` misses with the lock-free `PLACED_BUFFER_SHAPES` bitset
                // BEFORE `inline_placed_buffer_meta` so placed textures never touch
                // `TLS_VIEWS` or `VIEWS` `RwLock`.
                let allow_placed_srv = used_kind != Some(ResourceType::Uav);
                let needs_read = if k < 64 {
                    ((effective_read_mask >> k) & 1) != 0 || is_selected
                } else {
                    used_kind.is_some() || is_selected
                };
                if !share
                    && has_amd_direct
                    && ((kind_bits == crate::descriptor::CONSTANT && cbv_ephemeral_ok)
                        || (kind_bits == crate::descriptor::PLACED
                            && allow_placed_srv
                            && needs_read
                            && has_twins_table))
                    && let Some(session) = lv.as_deref_mut()
                {
                    match host.write_ephemeral_direct(
                        session,
                        list,
                        words,
                        kind_bits,
                        index,
                        port_cbv_mode,
                        has_twins_table,
                        recording,
                        write_epoch,
                        wgen,
                        table_sec_dirty,
                        table_twins_dirty,
                        copy_batch,
                        &mut table_shadows,
                    ) {
                        crate::descriptor::host::EphemeralDirect::CbvInPlacePrimary(sz) => {
                            let p_ptr = session.primary_in_place_ptr();
                            if !uses_primary_in_place {
                                uses_primary_in_place = true;
                                primary_cbv_slot = if k < 64 { k as u8 } else { u8::MAX };
                                primary_cbv_ptr = p_ptr;
                            } else if p_ptr != primary_cbv_ptr && k < 64 {
                                in_place_cbv_mask |= 1u64 << k;
                            }
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_IN_PLACE);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_PLACE);
                            cbv_ip_cnt += 1;
                            cbv_ip_bytes += u64::from(sz);
                            return;
                        }
                        crate::descriptor::host::EphemeralDirect::CbvInPlace(sz) => {
                            if k < 64 {
                                in_place_cbv_mask |= 1u64 << k;
                            }
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_IN_PLACE);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_PLACE);
                            cbv_ip_cnt += 1;
                            cbv_ip_bytes += u64::from(sz);
                            return;
                        }
                        crate::descriptor::host::EphemeralDirect::CbvNative256Primary(sz) => {
                            let p_ptr = session.primary_in_place_ptr();
                            if !uses_primary_in_place {
                                uses_primary_in_place = true;
                                primary_cbv_slot = if k < 64 { k as u8 } else { u8::MAX };
                                primary_cbv_ptr = p_ptr;
                            } else if p_ptr != primary_cbv_ptr && k < 64 {
                                in_place_cbv_mask |= 1u64 << k;
                            }
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_IN_PLACE);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_PLACE);
                            cbv_n256_cnt += 1;
                            cbv_n256_bytes += u64::from(sz);
                            return;
                        }
                        crate::descriptor::host::EphemeralDirect::CbvNative256(sz) => {
                            if k < 64 {
                                in_place_cbv_mask |= 1u64 << k;
                            }
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_IN_PLACE);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_PLACE);
                            cbv_n256_cnt += 1;
                            cbv_n256_bytes += u64::from(sz);
                            return;
                        }
                        crate::descriptor::host::EphemeralDirect::CbvShadowReady(sz) => {
                            shareable = false;
                            if k < 64 {
                                shadow_cbv_mask |= 1u64 << k;
                            }
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_SHADOW_DIRECT);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_SHADOW);
                            crate::phase2_prof::inc_by(
                                crate::phase2_prof::c::CBV_OK_SHADOW_BYTES,
                                u64::from(sz),
                            );
                            cbv_sh_cnt += 1;
                            cbv_sh_bytes += u64::from(sz);
                            return;
                        }
                        crate::descriptor::host::EphemeralDirect::CbvShadow(shadow, address, sz) => {
                            shareable = false;
                            if k < 64 {
                                shadow_cbv_mask |= 1u64 << k;
                            }
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_SHADOW_DIRECT);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_SHADOW);
                            crate::phase2_prof::inc_by(
                                crate::phase2_prof::c::CBV_OK_SHADOW_BYTES,
                                u64::from(sz),
                            );
                            self.refresh_cbv_pages(list, &shadow, address, sz);
                            write_epoch = list.write_epoch();
                            cbv_sh_cnt += 1;
                            cbv_sh_bytes += u64::from(sz);
                            return;
                        }
                        crate::descriptor::host::EphemeralDirect::NullCbv => {
                            return;
                        }
                        crate::descriptor::host::EphemeralDirect::PlacedSrv => {
                            if k < 64 {
                                built_srv_ready_mask |= 1u64 << k;
                            }
                            return;
                        }
                        crate::descriptor::host::EphemeralDirect::Fallback => {}
                    }
                }
                // A view this list has made before: its descriptor copied in a
                // coalesced batch, and nothing more if nothing changed since.
                if (port_cbv_on || kind_bits != crate::descriptor::CONSTANT)
                    && let Some(session) = lv.as_deref_mut()
                    && let Some((made_idx, mut listed, read_target_opt)) = {
                        let _p2_li = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_LISTED);
                        session.make_listed_into(
                            host,
                            list,
                            words,
                            index,
                            write_epoch,
                            tested_depth,
                            compute,
                            used_kind,
                            is_selected,
                            share,
                            table_sec_dirty,
                            table_twins_dirty,
                            copy_batch,
                        )
                    }
                {
                    uses_list_views = true;
                    if listed.rtas {
                        has_rtas = true;
                    }
                    if table_shadows.is_enabled() && !listed.texture {
                        let any_shadow = session.collect_entry_shadows(made_idx, &mut table_shadows);
                        if !any_shadow && (listed.cbv_direct != 0 || listed.kind.is_some()) {
                            table_shadows.mark_strict();
                        }
                    }
                    if listed.cbv_direct != 0 {
                        if listed.cbv_direct == 1 {
                            if k < 64 {
                                in_place_cbv_mask |= 1u64 << k;
                            }
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_IN_PLACE);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_PLACE);
                            cbv_ip_cnt += 1;
                            cbv_ip_bytes += u64::from(listed.cbv_size);
                        } else {
                            shareable = false;
                            if k < 64 {
                                shadow_cbv_mask |= 1u64 << k;
                            }
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_SHADOW_DIRECT);
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_SHADOW);
                            crate::phase2_prof::inc_by(crate::phase2_prof::c::CBV_OK_SHADOW_BYTES, u64::from(listed.cbv_size));
                            let wgen_usize = wgen as usize;
                            if listed.ready.0 != write_epoch || listed.ready.1 != wgen_usize {
                                if let Some((shadow, address, size)) = session.cbv_shadow_at(made_idx) {
                                    self.refresh_cbv_pages(list, &shadow, address, size);
                                    write_epoch = list.write_epoch();
                                }
                                listed.ready = (write_epoch, wgen_usize, false);
                                session.note_listed_at(made_idx, listed);
                            }
                            cbv_sh_cnt += 1;
                            cbv_sh_bytes += u64::from(listed.cbv_size);
                        }
                        return;
                    }
                    if listed.kind == Some(victory_shader::native::ResourceType::Cbv) {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_LISTED_COPY);
                    }
                    let kind = used_kind.or_else(|| is_selected.then_some(()).and(listed.kind));
                    let was = (listed.ready, listed.ready_compute, listed.tabled);
                    if let Some(kind) = kind {
                        if kind == ResourceType::Srv
                            && listed.ready.0 == write_epoch
                            && listed.ready.1 == tested_depth
                            && listed.ready_compute == compute
                        {
                            if listed.ready.2 {
                                TESTED_DEPTH.set((tested_depth, true));
                                if k < 64 {
                                    built_srv_depth_mask |= 1u64 << k;
                                }
                            }
                            if k < 64 && !listed.rtas {
                                built_srv_ready_mask |= 1u64 << k;
                            }
                        } else if let Some(ref target) = read_target_opt {
                            let tested = TESTED_DEPTH.get();
                            TESTED_DEPTH.set((tested_depth, false));
                            readable_target(list, kind, target.as_ref());
                            let depth = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((tested_depth, tested.1 || depth));
                            write_epoch = list.write_epoch();
                            wgen = GPU_WRITE_GEN.get();
                            if kind == ResourceType::Srv {
                                listed.ready = (write_epoch, tested_depth, depth);
                                listed.ready_compute = compute;
                                if k < 64 && !listed.rtas {
                                    built_srv_ready_mask |= 1u64 << k;
                                    if depth {
                                        built_srv_depth_mask |= 1u64 << k;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(title) = title_first
                        && listed.texture
                        && listed.tabled != Some((title + k, kind.is_some()))
                    {
                        let _p2_ma = crate::phase2_prof::span(crate::phase2_prof::t::TBL_MIR_AFTER);
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if listed.texture && k < 64 {
                        share_tex_mask |= 1u64 << k;
                    }
                    if was != (listed.ready, listed.ready_compute, listed.tabled) {
                        session.note_listed_at(made_idx, listed);
                    }
                    return;
                }
                let mut cold_out = ColdSlotOut {
                    shareable: &mut shareable,
                    has_deferred_cbv: &mut has_deferred_cbv,
                    has_rtas: &mut has_rtas,
                    in_place_cbv_mask: &mut in_place_cbv_mask,
                    shadow_cbv_mask: &mut shadow_cbv_mask,
                    share_tex_mask: &mut share_tex_mask,
                    built_srv_ready_mask: &mut built_srv_ready_mask,
                    built_srv_depth_mask: &mut built_srv_depth_mask,
                    write_epoch: &mut write_epoch,
                    wgen: &mut wgen,
                    cbv_ip_cnt: &mut cbv_ip_cnt,
                    cbv_ip_bytes: &mut cbv_ip_bytes,
                    cbv_sh_cnt: &mut cbv_sh_cnt,
                    cbv_sh_bytes: &mut cbv_sh_bytes,
                    cbv_n256_fb: &mut cbv_n256_fb,
                    table_shadows: &mut table_shadows,
                };
                self.populate_table_slot_cold(
                    list,
                    heap,
                    host,
                    copy_batch,
                    words,
                    k,
                    index,
                    slot,
                    table,
                    title_first,
                    used_kind,
                    is_selected,
                    share,
                    table_twins_dirty,
                    tested_depth,
                    gpu_reloc_active,
                    cfg,
                    &mut cold_out,
                );
            };
            // Populate only statically reachable slots when `sparse_mask != 0`,
            // else the whole range `0..n` (descriptor arrays / dynamic indexing).
            if sparse_mask != 0 {
                let done = u64::from(sparse_mask.count_ones());
                note_sparse_table(true, done, u64::from(n) - done);
            } else {
                note_sparse_table(false, u64::from(n), 0);
            }
            let mut run_all = |mut lv: Option<&mut crate::descriptor::host::ListViewsSession<'_>>,
                               copy_batch: &mut crate::descriptor::host::CopyBatch| {
                if sparse_mask != 0 {
                    let mut m = sparse_mask;
                    while m != 0 {
                        let k = m.trailing_zeros();
                        m &= m - 1;
                        if m != 0
                            && has_amd_direct
                            && let Some(session) = lv.as_deref()
                        {
                            let next_k = m.trailing_zeros() as usize;
                            if next_k < cached_len {
                                // SAFETY: `next_k` bit is set in `sparse_mask` so initialized by `hash_table_records_masked*`.
                                session.prefetch_slot_words(unsafe { cached_words[next_k].assume_init() });
                            }
                        }
                        run_slot(lv.as_deref_mut(), copy_batch, k);
                    }
                } else {
                    for k in 0..n {
                        let next_k = (k as usize) + 1;
                        if next_k < cached_len
                            && has_amd_direct
                            && let Some(session) = lv.as_deref()
                        {
                            // SAFETY: `0..cached_len` were initialized by `hash_table_records*`.
                            session.prefetch_slot_words(unsafe { cached_words[next_k].assume_init() });
                        }
                        run_slot(lv.as_deref_mut(), copy_batch, k);
                    }
                }
            };
            let build_tex_epoch = crate::descriptor::host::texture_view_epoch();
            let build_tlas_epoch = if crate::rtas::rt_mode().uses_dxr() {
                crate::rtas::tlas_view_epoch()
            } else {
                0
            };
            if !list_views
                || host
                    .with_list_views(recording, &mut copy_batch, |session, copy_batch| {
                        run_all(Some(session), copy_batch);
                    })
                    .is_none()
            {
                run_all(None, &mut copy_batch);
            }
            {
                let _p2_fl = crate::phase2_prof::span(crate::phase2_prof::t::TBL_FLUSH);
                host.flush_copy_batch(&mut copy_batch);
            }
            if cbv_ip_cnt != 0 || cbv_sh_cnt != 0 {
                crate::port_cbv::add_table_stats(cbv_ip_cnt, cbv_ip_bytes, cbv_sh_cnt, cbv_sh_bytes);
            }
            if cbv_n256_cnt != 0 || cbv_n256_fb != 0 {
                crate::port_cbv::add_native_256_stats(cbv_n256_cnt, cbv_n256_bytes, cbv_n256_fb);
            }
            if let Some(idx) = su_idx {
                stage_unions[idx].built_first = first;
                stage_unions[idx].built_tex_mask = share_tex_mask;
                stage_unions[idx].built_list_epoch = list.epoch();
                stage_unions[idx].built_wgen = GPU_WRITE_GEN.get();
                stage_unions[idx].built_valid = true;
            }
            let (initial_epoch, initial_ready_len, initial_ready0) = if once_new {
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before_new.0, depth_before_new.1 || depth));
                (list.write_epoch(), 1u8, FreshReader { key: reader, depth })
            } else {
                (0, 0u8, FreshReader::default())
            };
            let (words_off, words_len) = if content_keyed {
                push_active_words_into(&mut self.fresh_words, cached_words, cached_len, sparse_mask)
            } else {
                (0, 0)
            };
            let end_list_epoch_new = list.epoch();
            let (
                srv_ready_list_epoch,
                srv_ready_write_epoch,
                srv_ready_tested_depth,
                srv_ready_gfx_mask,
                srv_ready_gfx_depth_mask,
                srv_ready_cs_mask,
            ) = if stage_srv_fast
                && once_new
                && group.srv_only_fast
                && !has_rtas
                && end_list_epoch_new == list_epoch_before_new
                && initial_epoch == write_epoch_before_new
                && built_srv_ready_mask != 0
            {
                if compute {
                    (end_list_epoch_new, initial_epoch, tested_depth, 0, 0, built_srv_ready_mask)
                } else {
                    (
                        end_list_epoch_new,
                        initial_epoch,
                        tested_depth,
                        built_srv_ready_mask,
                        built_srv_depth_mask,
                        0,
                    )
                }
            } else {
                (0, 0, 0, 0, 0, 0)
            };
            self.fresh_tables.insert(
                key,
                FreshTable {
                    first,
                    words_off,
                    words_len,
                    has_deferred_cbv,
                    has_rtas,
                    uses_primary_in_place,
                    primary_cbv_slot,
                    in_place_cbv_mask,
                    shadow_cbv_mask,
                    tex_epoch: if share_tex_mask != 0 || !content_keyed {
                        build_tex_epoch
                    } else {
                        0
                    },
                    tlas_epoch: if has_rtas { build_tlas_epoch } else { 0 },
                    tex_mask: share_tex_mask,
                    cbv_epoch: list.write_epoch(),
                    shadow_cbv_wgen: GPU_WRITE_GEN.get(),
                    ready_len: initial_ready_len,
                    ready_overflow_head: u32::MAX,
                    table_va: table,
                    epoch: initial_epoch,
                    ready0: initial_ready0,
                    srv_ready_list_epoch,
                    srv_ready_write_epoch,
                    srv_ready_tested_depth,
                    srv_ready_gfx_mask,
                    srv_ready_gfx_depth_mask,
                    srv_ready_cs_mask,
                },
            );
            if bypass_on && !cache_bypassed && (has_deferred_cbv || (tbl_flags & TBL_FLAG_HAS_RING_CBV) != 0) {
                TABLE_CACHEABILITY.with(|cell| {
                    cell.borrow_mut().note_miss(
                        group_tag,
                        (tbl_flags & TBL_FLAG_HAS_RING_CBV) != 0,
                        has_deferred_cbv,
                    );
                });
            }
            if let Some((slab_idx, slab_gen, slab)) = tls_alloc
                && !has_deferred_cbv
                && !has_rtas
                && !table_shadows.is_strict()
                && !slab.is_retired()
                && crate::descriptor::host::list_views_epochs() == cur_lv_epochs
                && crate::shadow::buffers_removed() == cur_sg
                && host.slab_invalidation_gen() == cur_heap_slab_gen
            {
                let tex_epoch = if share_tex_mask != 0 { build_tex_epoch } else { 0 };
                let known_non_inline = Some((tbl_flags & TBL_FLAG_HAS_NON_INLINE) != 0);
                let ft_entry = FrameTableEntry {
                    first,
                    words_off: 0,
                    words_len: 0,
                    slab_idx,
                    slot_gen: 0,
                    slab_gen,
                    checked_fg: cur_fg,
                    checked_sg: cur_sg,
                    shadows_off: 0,
                    shadows_len: 0,
                    tex_epoch,
                    tex_mask: share_tex_mask,
                    in_place_cbv_mask,
                    shadow_cbv_mask,
                    table_va: table,
                    uses_primary_in_place,
                    primary_cbv_slot,
                    has_non_inline_view: (tbl_flags & TBL_FLAG_HAS_NON_INLINE) != 0,
                    strict_sg: table_shadows.is_strict(),
                    uses_list_views,
                    has_rtas,
                };
                if !cur_low_free {
                    shared_frame_table_insert(
                        ft_key,
                        ft_entry,
                        &slab,
                        cached_words,
                        cached_len,
                        sparse_mask,
                        table_shadows.weaks(),
                        cur_frame,
                        cur_host_id,
                        cur_heap_slab_gen,
                        (cur_lv_epochs.0, cur_lv_epochs.1),
                        crate::descriptor::host::list_views_any_clear_gen(),
                        known_non_inline,
                    );
                }
                let inserted = FRAME_TABLE_CACHE.with(|cell| {
                    cell.borrow_mut().insert_with_shadows_flag(
                        ft_key,
                        ft_entry,
                        cached_words,
                        cached_len,
                        sparse_mask,
                        table_shadows.weaks_mut(),
                        known_non_inline,
                    )
                });
                if inserted {
                    note_frame_table_cache(2);
                }
            }
            if share {
                if shareable
                    && !has_rtas
                    && share_gens
                        == (
                            crate::descriptor::forget_gen(),
                            crate::shadow::buffers_removed(),
                            crate::descriptor::host::texture_view_epoch(),
                        )
                {
                    let shared_words: Box<[[u32; 3]]> = if content_keyed {
                        self.fresh_words[words_off as usize..words_off as usize + usize::from(words_len)]
                            .to_vec()
                            .into_boxed_slice()
                    } else {
                        let (off, len) =
                            push_active_words_into(&mut self.fresh_words, cached_words, cached_len, sparse_mask);
                        let boxed = self.fresh_words[off as usize..off as usize + usize::from(len)]
                            .to_vec()
                            .into_boxed_slice();
                        self.fresh_words.truncate(off as usize);
                        boxed
                    };
                    let shared = std::sync::Arc::new(SharedTable {
                        heap_ptr,
                        first,
                        n,
                        slot_mask,
                        forget_gen: share_gens.0,
                        shadow_gen: share_gens.1,
                        tex_epoch: share_gens.2,
                        tex_mask: share_tex_mask,
                        has_rtas,
                        words: shared_words,
                    });
                    let cache_key = (host.heap.as_raw() as usize, (key.1, key.3));
                    shared_tables(cache_key, |tables| {
                        if tables.len() < 512 {
                            tables.insert(cache_key, std::sync::Arc::downgrade(&shared));
                        }
                    });
                    SHARE_TABLE_STATS[2].fetch_add(1, Ordering::Relaxed);
                    self.shared_held.push(shared);
                } else {
                    self.dynamic.push((heap_ptr, first, n));
                }
            }
            out.push((slot, first * 32));
        }
        true
    }
}

impl State {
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

    fn record_framegen_camera(&self, list: &HostList, pipeline: &HostPipeline) {
        if !crate::framegen::ml_enabled() {
            return;
        }
        // The confirmed 1.0.2.1 velocity pass, identified by both shaders.
        if !pipeline.stages.iter().any(|s| s.shader.hash == "4adcfeaa24ae6450")
            || !pipeline.stages.iter().any(|s| s.shader.hash == "9ab96b7a002d6ac8")
        {
            return;
        }
        let Some(Root::Table(table)) = self.roots_ref(false).get(1) else { return };
        let Some(handle) = table.checked_add(8 * 4) else { return };
        let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else { return };
        let Some(viewport) = self.viewports.first() else { return };
        crate::framegen::camera::record(list, address, size, [viewport.Width, viewport.Height]);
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
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && ready.is_some_and(|p| !p.rects);
        let ran = ready.is_some() && (!rects || self.rectangles(list, ready.unwrap(), vertices, first));
        if ran {
            let p = ready.unwrap();
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            if count == 3 && instances == 1 {
                self.record_framegen_camera(list, p);
            }
            // SAFETY: an open list with everything set.
            crate::phase2_prof::inc(crate::phase2_prof::c::COM_DRAW);
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            self.drew(list, Some(p));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            #[cfg(not(feature = "diagnostics"))]
            crate::pipeline::note_drop(self.pipeline as This);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, p: &HostPipeline, count: u32, first: u32) -> bool {
        self.vb_dirty_mask = u32::MAX;
        self.host_vb_mask = 0;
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
        let prepared = if lost { None } else { self.prepare(list, true) };
        if let Some(p) = prepared {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            self.drew(list, Some(p));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        self.fenced = false;
        let trust_on = trust();
        let exact_on = exact();
        let batch_mode = batches();
        drain_writes(|writes| {
            // A command that declared no buffer writes ends no batch ([`trust`]).
            if trust_on && exact_on && writes.is_some_and(<[(u64, u64)]>::is_empty) {
                return;
            }
            match &mut self.batch {
                Some(batch) if batch_mode == 2 => batch.wrote = true,
                Some(batch)
                    if exact_on
                        && writes.is_some_and(|w| {
                            !w.is_empty() && batch.written.len() + w.len() <= EXACT_MOST
                        }) =>
                {
                    if let Some(w) = writes {
                        batch.written.extend_from_slice(w);
                    }
                }
                batch => *batch = None,
            }
        });
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        self.ensure_stage_inited();
        self.stage_dirty |= STAGE_READ_GFX;
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.stage_dirty |= STAGE_DIRTY_GFX;
            if exact() && batches() == 1 {
                self.buffers_written();
            } else {
                clear_pending_writes();
                self.fenced = false;
                self.batch = None;
            }
        } else {
            clear_pending_writes();
        }
        if let Some(p) = p
            && p.stages.iter().any(|s| s.shader.probe.is_some())
        {
            self.light_probe(list, p, false);
        }
    }

    #[inline]
    fn ensure_stage_inited(&mut self) {
        if (self.stage_dirty & STAGE_INITED) == 0 {
            self.stage_dirty = STAGE_ALL_DIRTY;
        }
    }

    #[inline]
    pub(crate) fn mark_compute_write(&mut self) {
        self.ensure_stage_inited();
        self.stage_dirty |= STAGE_DIRTY_CS | STAGE_READ_CS;
    }

    #[inline]
    pub(crate) fn mark_copy(&mut self) {
        self.ensure_stage_inited();
        self.stage_dirty |= STAGE_DIRTY_COPY;
    }

    /// Returns the current dirty/read stage bits (initializing to all-dirty on
    /// a fresh/reset list).
    #[inline]
    pub(crate) fn stage_dirty_bits(&mut self) -> u8 {
        self.ensure_stage_inited();
        self.stage_dirty
    }

    /// Clears stage dirty/read bits covered by a barrier that just flushed.
    #[inline]
    pub(crate) fn clear_stage_dirty(&mut self, mask: u8) {
        self.ensure_stage_inited();
        self.stage_dirty &= !mask;
    }

    /// Marks the per-list UAV tracker opaque (fail-closed) so the next UAV barrier
    /// cannot be elided.
    #[inline]
    pub(crate) fn uav_mark_opaque(&mut self) {
        self.dirty_uav_tracked = false;
    }

    /// Records a host `ID3D12Resource*` raw pointer written via UAV in this list.
    #[inline]
    pub(crate) fn record_uav_tex(&mut self, ptr: usize) {
        if !self.dirty_uav_tracked {
            return;
        }
        if ptr == 0 {
            self.dirty_uav_tracked = false;
            return;
        }
        let len = usize::from(self.dirty_uav_tex_len);
        if self.dirty_uav_tex[..len].contains(&ptr) {
            return;
        }
        if len >= UAV_TRACK_CAP {
            self.dirty_uav_tracked = false;
            return;
        }
        self.dirty_uav_tex[len] = ptr;
        self.dirty_uav_tex_len = (len + 1) as u8;
    }

    /// Records a half-open guest VA interval `[start, end)` written via buffer UAV
    /// in this list.
    #[inline]
    pub(crate) fn record_uav_buf(&mut self, start: u64, end: u64) {
        if !self.dirty_uav_tracked {
            return;
        }
        if end <= start {
            self.dirty_uav_tracked = false;
            return;
        }
        let len = usize::from(self.dirty_uav_buf_len);
        for &(s, e) in &self.dirty_uav_buf[..len] {
            if s <= start && end <= e {
                return;
            }
        }
        if len >= UAV_TRACK_CAP {
            self.dirty_uav_tracked = false;
            return;
        }
        self.dirty_uav_buf[len] = (start, end);
        self.dirty_uav_buf_len = (len + 1) as u8;
    }

    /// Drains TLS UAV writes captured during `State::bind` into this list's tracker
    /// in-place without freeing or reallocating the TLS scratch `Vec`s.
    fn commit_pending_uav(&mut self) {
        if !PENDING_UAV_DIRTY.replace(false) {
            return;
        }
        PENDING_UAV_BUFS.with_borrow_mut(|b| match b {
            Some(v) => {
                for &(s, e) in v.iter() {
                    self.record_uav_buf(s, e);
                }
                v.clear();
            }
            None => {
                *b = Some(Vec::new());
                self.uav_mark_opaque();
            }
        });
        PENDING_UAV_TEXS.with_borrow_mut(|t| match t {
            Some(v) => {
                for &ptr in v.iter() {
                    self.record_uav_tex(ptr);
                }
                v.clear();
            }
            None => {
                *t = Some(Vec::new());
                self.uav_mark_opaque();
            }
        });
    }

    /// Returns `true` iff every dirty UAV write recorded since the last matching flush
    /// is provably disjoint from `tex_ptrs` (host `ID3D12Resource*` raw pointers) and
    /// `buf_va` (half-open `[start, end)` guest VA intervals).
    /// Strictly fail-closed: returns `false` whenever the tracker is opaque (fresh/reset
    /// list, `stores_by_address`, `picks != 0`, `has_memory_srv`, copies, depth-twin UAV,
    /// or `>32` overflow), on null/empty target entries, or on empty target slices while
    /// any UAV write is dirty.
    pub(crate) fn uav_disjoint_check(&self, tex_ptrs: &[usize], buf_va: &[(u64, u64)]) -> bool {
        if !self.dirty_uav_tracked {
            return false;
        }
        let tex_len = usize::from(self.dirty_uav_tex_len);
        let buf_len = usize::from(self.dirty_uav_buf_len);
        if tex_len == 0 && buf_len == 0 {
            return true;
        }
        if tex_ptrs.is_empty() && buf_va.is_empty() {
            return false;
        }
        if !tex_ptrs.is_empty() {
            let dirty_tex = &self.dirty_uav_tex[..tex_len];
            for &ptr in tex_ptrs {
                if ptr == 0 || dirty_tex.contains(&ptr) {
                    return false;
                }
            }
        }
        if !buf_va.is_empty() {
            let dirty_buf = &self.dirty_uav_buf[..buf_len];
            for &(s, e) in buf_va {
                if e <= s {
                    return false;
                }
                for &(ds, de) in dirty_buf {
                    if s < de && ds < e {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Removes matched host texture pointers in `tex_ptrs` and fully-covered buffer
    /// VA intervals in `buf_va` (`s <= ds && de <= e`) after a scoped UAV barrier.
    pub(crate) fn uav_clear_matched(&mut self, tex_ptrs: &[usize], buf_va: &[(u64, u64)]) {
        if !tex_ptrs.is_empty() && self.dirty_uav_tex_len > 0 {
            let len = usize::from(self.dirty_uav_tex_len);
            let mut w = 0usize;
            for i in 0..len {
                let ptr = self.dirty_uav_tex[i];
                if !tex_ptrs.contains(&ptr) {
                    self.dirty_uav_tex[w] = ptr;
                    w += 1;
                }
            }
            self.dirty_uav_tex_len = w as u8;
        }
        if !buf_va.is_empty() && self.dirty_uav_buf_len > 0 {
            let len = usize::from(self.dirty_uav_buf_len);
            let mut w = 0usize;
            for i in 0..len {
                let (ds, de) = self.dirty_uav_buf[i];
                let covered = buf_va.iter().any(|&(s, e)| s <= ds && de <= e);
                if !covered {
                    self.dirty_uav_buf[w] = (ds, de);
                    w += 1;
                }
            }
            self.dirty_uav_buf_len = w as u8;
        }
    }

    /// Clears all dirty UAV state (exiting the initial opaque state) after a
    /// full/global UAV barrier has flushed all prior UAV writes on this list.
    #[inline]
    pub(crate) fn uav_clear_all(&mut self) {
        self.dirty_uav_tracked = true;
        self.dirty_uav_tex_len = 0;
        self.dirty_uav_buf_len = 0;
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.mark_copy();
        self.uav_mark_opaque();
        self.bind_dirty |= BIND_DIRTY_EXTERNAL;
        self.window = None;
        self.fenced = false;
        self.batch = None;
    }

    /// The title waited for every earlier shader write (a barrier group).
    pub(crate) fn fence(&mut self) {
        self.synced();
        self.fenced = true;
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
            self.fenced = false;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if self.batch.as_ref().is_some_and(|b| b.written.iter().any(|&(at, len)| at < arguments + 64 && arguments < at + len)) {
            self.batch = None;
        }
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let stage_dirty = self.stage_dirty_bits();
        let (mut table, scratch) = crate::indirect::batch::open_batch_staged(
            list,
            (id, &args.buffer),
            &argument_copies(args),
            !(self.fenced && clamp_fenced()),
            stage_dirty,
        )?;
        self.fenced = false;
        self.host_pipeline = 0;
        self.clear_host_roots(Some(1));
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false, written: Vec::new() });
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
        if crate::pipeline::is_skipped(self.pipeline as This) {
            self.list_skipped = true;
            crate::indirect::batch::note_pipeline_skipped();
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let why = |what: &str| {
            if crate::pipeline::drop_log_on() {
                crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
            }
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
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
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // One record without a count: passthrough when safe, else clamped in a batch (`batches`).
        let batch = if batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            let off = args.offset(arguments);
            if crate::indirect::batch::passthrough_allowed(kind, self.list_skipped, off) {
                let stage_dirty = self.stage_dirty_bits();
                crate::indirect::batch::record_passthrough_barrier(
                    &list.list,
                    &args.buffer,
                    !(self.fenced && clamp_fenced()),
                    stage_dirty,
                );
                Some((args.buffer.clone(), off))
            } else {
                self.batched(list, &args, arguments, kind)
            }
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
                let wait_clamp = !(self.fenced && clamp_fenced());
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead_wait(list, (&args.buffer, offset), (kind, step, records), wait_clamp)
                } else {
                    crate::indirect::bound_wait(list, (&args.buffer, offset), count_arg, (kind, step, records), wait_clamp)
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                // Our clamp itself wrote to `budget`; the next clamp needs a wait.
                self.fenced = false;
                self.host_pipeline = 0;
                self.clear_host_roots(Some(1));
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
            DRAW | INDEXED => self.prepare(list, kind == INDEXED).is_some(),
            MESH => self.prepare_for(list, false, true).is_some(),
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
            self.mesh_scissor(list, true);
        }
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
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            self.mark_compute_write();
            self.buffers_written();
        } else {
            self.drew(list, Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            // The missed reflection rays' program runs only indirectly (its
            // count comes from the ray binning), so its stand-in follows here;
            // the other roles keep to the direct dispatches they were made at.
            if let Some(role @ crate::ambient::Role::Reflect) = p.stages.first().and_then(|s| s.shader.ambient)
                && crate::ambient::on()
                && self.ambient(list, p, role)
            {
                self.host_pipeline = 0;
                self.clear_host_roots(Some(1));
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
fn make_command_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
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
    signature
}

fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static CANONICAL: [std::sync::OnceLock<Option<ID3D12CommandSignature>>; 4] = [
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
    ];
    let slot = match (kind, stride) {
        (0, 16) => Some(0),
        (1, 20) => Some(1),
        (2, 12) => Some(2),
        (10, 12) => Some(3),
        _ => None,
    };
    if let Some(i) = slot {
        return CANONICAL[i].get_or_init(|| make_command_signature(kind, stride)).clone();
    }
    static MADE: std::sync::RwLock<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::RwLock::new(Vec::new());
    if let Some((_, s)) = MADE.read().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let signature = make_command_signature(kind, stride)?;
    let mut made = MADE.write().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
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

/// Effective dimensions of the plain 2D color views used by the main pass.
fn color_target_size(
    texture: &ID3D12Resource,
    view: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
) -> Option<(u64, u32)> {
    let mip = match view {
        None => 0,
        // SAFETY: the view dimension selects the active union member.
        Some(view) if view.ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D => unsafe {
            view.Anonymous.Texture2D.MipSlice
        },
        _ => return None,
    };
    target_size(texture, mip)
}

/// Effective dimensions of the plain 2D depth views used by the main pass.
fn depth_target_size(
    texture: &ID3D12Resource,
    view: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> Option<(u64, u32)> {
    let mip = match view {
        None => 0,
        // SAFETY: the view dimension selects the active union member.
        Some(view) if view.ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2D => unsafe {
            view.Anonymous.Texture2D.MipSlice
        },
        _ => return None,
    };
    target_size(texture, mip)
}

fn target_size(texture: &ID3D12Resource, mip: u32) -> Option<(u64, u32)> {
    // SAFETY: the caller holds a live resource.
    let resource = unsafe { texture.GetDesc() };
    if resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || resource.DepthOrArraySize != 1
        || resource.SampleDesc.Count != 1
    {
        return None;
    }
    Some((resource.Width.checked_shr(mip).unwrap_or(0).max(1), resource.Height.checked_shr(mip).unwrap_or(0).max(1)))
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
    pub(crate) fn new_with(fill: T) -> Self {
        Few { few: [fill; N], len: 0, many: Vec::new() }
    }
    pub(crate) fn push(&mut self, what: T) {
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
    #[allow(dead_code)]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.many.clear();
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

/// Flat stack storage for all stages' fresh descriptor table offsets within one
/// `State::bind` call (avoids `[Option<Few<(u8, u32), 4>>; 4]` + per-stage `Vec`
/// drop checks).
struct FlatTables {
    buf: [std::mem::MaybeUninit<(u8, u32)>; 16],
    len: usize,
    overflow: Vec<(u8, u32)>,
}

impl FlatTables {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [const { std::mem::MaybeUninit::uninit() }; 16],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        if self.overflow.is_empty() {
            self.len
        } else {
            self.overflow.len()
        }
    }

    #[inline]
    fn push(&mut self, item: (u8, u32)) {
        if self.overflow.is_empty() && self.len < self.buf.len() {
            self.buf[self.len].write(item);
            self.len += 1;
        } else {
            if self.overflow.is_empty() {
                // SAFETY: `buf[..self.len]` was initialized via `.write(...)`.
                let init: &[(u8, u32)] =
                    unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast(), self.len) };
                self.overflow.extend_from_slice(init);
            }
            self.overflow.push(item);
        }
    }

    #[inline]
    fn slice(&self, start: usize, end: usize) -> &[(u8, u32)] {
        if self.overflow.is_empty() {
            debug_assert!(start <= end && end <= self.len);
            // SAFETY: `buf[..self.len]` was initialized via `.write(...)`.
            let init: &[(u8, u32)] =
                unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast(), self.len) };
            &init[start..end]
        } else {
            &self.overflow[start..end]
        }
    }
}

const SRV_READABLE_SLOTS: usize = 1024;

#[inline(always)]
fn srv_readable_slot(words: [u32; 3], compute: bool) -> usize {
    let k = (u64::from(words[1]) | (u64::from(words[2]) << 32)) ^ u64::from(compute);
    ((k ^ (k >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 10)) as usize
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn srv_readable_hit_in(
    srv_readable: &Option<Box<[SrvReadableEntry; SRV_READABLE_SLOTS]>>,
    words: [u32; 3],
    reset_gen: u32,
    tested_depth: usize,
    epoch: u64,
    cur_fg: u64,
    cur_te: u64,
    compute: bool,
) -> Option<bool> {
    let cache = srv_readable.as_ref()?;
    let slot = srv_readable_slot(words, compute);
    let e = &cache[slot];
    if e.words == words
        && e.reset_gen == reset_gen
        && e.tested_depth == tested_depth
        && e.epoch == epoch
        && e.forget_gen == cur_fg
        && e.tex_epoch == cur_te
        && e.compute == compute
    {
        Some(e.depth_hit)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn note_srv_readable_in(
    srv_readable: &mut Option<Box<[SrvReadableEntry; SRV_READABLE_SLOTS]>>,
    words: [u32; 3],
    reset_gen: u32,
    tested_depth: usize,
    epoch: u64,
    cur_fg: u64,
    cur_te: u64,
    compute: bool,
    depth_hit: bool,
) {
    let cache = srv_readable.get_or_insert_with(|| Box::new([SrvReadableEntry::default(); SRV_READABLE_SLOTS]));
    let slot = srv_readable_slot(words, compute);
    cache[slot] = SrvReadableEntry {
        words,
        reset_gen,
        tested_depth,
        epoch,
        forget_gen: cur_fg,
        tex_epoch: cur_te,
        depth_hit,
        compute,
    };
}

/// Coalesces direct-shadow CBV refreshes at 4 KiB page granularity per
/// `(shadow, list.epoch(), GPU_WRITE_GEN)` so thousands of CBVs in the same
/// constant ring push only one `Step::Refresh` per touched page run.
fn refresh_cbv_pages_in(
    cbv_refresh_epoch: &mut (u64, u64),
    cbv_pages: &mut std::collections::HashSet<
        (usize, u64),
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    list: &HostList,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    size: u32,
) {
    let (s_start, s_len) = shadow.span();
    let s_end = s_start + s_len;
    let req_end = address.saturating_add(u64::from(size).min(64 << 10)).min(s_end);
    if req_end <= address {
        return;
    }
    let key_epoch = (list.epoch(), GPU_WRITE_GEN.get());
    if *cbv_refresh_epoch != key_epoch {
        *cbv_refresh_epoch = key_epoch;
        cbv_pages.clear();
    }
    let shadow_key = std::sync::Arc::as_ptr(shadow) as usize;
    let p0 = address >> 12;
    let p1 = (req_end - 1) >> 12;
    let mut run_start: Option<u64> = None;
    for p in p0..=p1 {
        if cbv_pages.insert((shadow_key, p)) {
            if run_start.is_none() {
                run_start = Some(p);
            }
        } else if let Some(rs) = run_start.take() {
            let lo = (rs << 12).max(s_start);
            let hi = (p << 12).min(s_end);
            if hi > lo {
                shadow.refresh(list, lo, hi - lo);
            }
        }
    }
    if let Some(rs) = run_start {
        let lo = (rs << 12).max(s_start);
        let hi = ((p1 + 1) << 12).min(s_end);
        if hi > lo {
            shadow.refresh(list, lo, hi - lo);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn srv_readable_hit_slice(
    cache: &[SrvReadableEntry; SRV_READABLE_SLOTS],
    words: [u32; 3],
    reset_gen: u32,
    tested_depth: usize,
    epoch: u64,
    cur_fg: u64,
    cur_te: u64,
    compute: bool,
) -> Option<bool> {
    let slot = srv_readable_slot(words, compute);
    let e = &cache[slot];
    if e.words == words
        && e.reset_gen == reset_gen
        && e.tested_depth == tested_depth
        && e.epoch == epoch
        && e.forget_gen == cur_fg
        && e.tex_epoch == cur_te
        && e.compute == compute
    {
        Some(e.depth_hit)
    } else {
        None
    }
}

/// Syncs per-list `readable` / `readable_target` / `TESTED_DEPTH` state for all
/// non-CBV `group.entries` and `selected` slots on a descriptor table cache hit
/// (both L1 `State::fresh_tables` and L2 per-worker TLS `FrameTableCache`).
/// Skips aligned SRV slots `< 64` already marked in `skip_srv_mask` and returns
/// `(depth_hit_any, depth_hit_mask)`.
#[allow(clippy::too_many_arguments)]
fn sync_hit_readers(
    srv_readable: &mut Option<Box<[SrvReadableEntry; SRV_READABLE_SLOTS]>>,
    list: &HostList,
    group: &TableGroup,
    selected: &[u32],
    table: u64,
    cached_at: impl Fn(u32) -> [u32; 3],
    reset_gen: u32,
    tested_depth: usize,
    compute: bool,
    skip_srv_mask: u64,
    we: &mut u64,
) -> (bool, u64) {
    // Fast bitmask path for `srv_only_fast` groups (aligned SRVs `< 64`, no UAVs):
    // avoids scanning `group.entries`, skipping CBVs, and dividing `table_offset_dwords`.
    if group.srv_only_fast {
        let mut rem = group.srv_only_mask & !skip_srv_mask;
        if rem == 0 && selected.is_empty() {
            return (false, 0);
        }
        let cur_fg = crate::descriptor::forget_gen();
        let mut cur_te = crate::descriptor::host::texture_view_epoch();
        let mut depth_hit_any = false;
        let mut depth_hit_mask = 0u64;
        let mut miss_mask = 0u64;
        if let Some(cache) = srv_readable.as_deref() {
            let epoch = *we;
            while rem != 0 {
                let k = rem.trailing_zeros();
                let bit = 1u64 << k;
                rem &= rem - 1;
                let w = cached_at(k);
                if w[0] == crate::descriptor::VIEW_TAG
                    && let Some(hit) =
                        srv_readable_hit_slice(cache, w, reset_gen, tested_depth, epoch, cur_fg, cur_te, compute)
                {
                    depth_hit_any |= hit;
                    if hit {
                        depth_hit_mask |= bit;
                    }
                } else {
                    miss_mask |= bit;
                }
            }
        } else {
            miss_mask = rem;
        }
        let mut miss_sel: Option<usize> = None;
        if miss_mask == 0 && !selected.is_empty() {
            if let Some(cache) = srv_readable.as_deref() {
                let epoch = *we;
                for (si, &k) in selected.iter().enumerate() {
                    if k < 64 && (group.read_mask & (1u64 << k)) != 0 {
                        continue;
                    }
                    if k >= 64 && group.entry(k).is_some() {
                        continue;
                    }
                    let w = cached_at(k);
                    if w[0] == crate::descriptor::VIEW_TAG
                        && let Some(hit) =
                            srv_readable_hit_slice(cache, w, reset_gen, tested_depth, epoch, cur_fg, cur_te, compute)
                    {
                        depth_hit_any |= hit;
                        continue;
                    }
                    miss_sel = Some(si);
                    break;
                }
            } else {
                miss_sel = Some(0);
            }
        }
        if miss_mask != 0 || miss_sel.is_some() {
            let depth_before_hit = TESTED_DEPTH.get().1;
            crate::descriptor::host::with_cached_read_targets(|mut rt_cache| {
                let mut m = miss_mask;
                while m != 0 {
                    let k = m.trailing_zeros();
                    let bit = 1u64 << k;
                    m &= m - 1;
                    let w = cached_at(k);
                    if w[0] == crate::descriptor::VIEW_TAG {
                        if let Some(hit) =
                            srv_readable_hit_in(srv_readable, w, reset_gen, tested_depth, *we, cur_fg, cur_te, compute)
                        {
                            depth_hit_any |= hit;
                            if hit {
                                depth_hit_mask |= bit;
                            }
                            continue;
                        }
                        TESTED_DEPTH.set((tested_depth, false));
                        if let Some((_, target)) = rt_cache.as_deref_mut().and_then(|c| c.get(w)) {
                            readable_target(list, ResourceType::Srv, target);
                            *we = list.write_epoch();
                            cur_te = crate::descriptor::host::texture_view_epoch();
                            let hit = TESTED_DEPTH.get().1;
                            depth_hit_any |= hit;
                            if hit {
                                depth_hit_mask |= bit;
                            }
                            note_srv_readable_in(
                                srv_readable,
                                w,
                                reset_gen,
                                tested_depth,
                                *we,
                                cur_fg,
                                cur_te,
                                compute,
                                hit,
                            );
                        } else if let Some(view) = crate::descriptor::view_words(w) {
                            readable(list, ResourceType::Srv, &view);
                            *we = list.write_epoch();
                            cur_te = crate::descriptor::host::texture_view_epoch();
                            let hit = TESTED_DEPTH.get().1;
                            depth_hit_any |= hit;
                            if hit {
                                depth_hit_mask |= bit;
                            }
                            note_srv_readable_in(
                                srv_readable,
                                w,
                                reset_gen,
                                tested_depth,
                                *we,
                                cur_fg,
                                cur_te,
                                compute,
                                hit,
                            );
                        }
                    }
                }
                let start_si = if miss_mask != 0 {
                    0
                } else {
                    miss_sel.unwrap_or(selected.len())
                };
                for &k in &selected[start_si..] {
                    if k < 64 && (group.read_mask & (1u64 << k)) != 0 {
                        continue;
                    }
                    if k >= 64 && group.entry(k).is_some() {
                        continue;
                    }
                    let w = cached_at(k);
                    if w[0] == crate::descriptor::VIEW_TAG
                        && let Some(hit) =
                            srv_readable_hit_in(srv_readable, w, reset_gen, tested_depth, *we, cur_fg, cur_te, compute)
                    {
                        depth_hit_any |= hit;
                        continue;
                    }
                    if w[0] == crate::descriptor::VIEW_TAG
                        && let Some((Some(kind), target)) = rt_cache.as_deref_mut().and_then(|c| c.get(w))
                    {
                        TESTED_DEPTH.set((tested_depth, false));
                        readable_target(list, kind, target);
                        *we = list.write_epoch();
                        cur_te = crate::descriptor::host::texture_view_epoch();
                        let hit = TESTED_DEPTH.get().1;
                        depth_hit_any |= hit;
                        if kind == ResourceType::Srv {
                            note_srv_readable_in(
                                srv_readable,
                                w,
                                reset_gen,
                                tested_depth,
                                *we,
                                cur_fg,
                                cur_te,
                                compute,
                                hit,
                            );
                        }
                        continue;
                    }
                    if let Some(view) = crate::descriptor::view_words(w)
                        && let Some(kind) = view_kind(&view)
                    {
                        TESTED_DEPTH.set((tested_depth, false));
                        readable(list, kind, &view);
                        *we = list.write_epoch();
                        cur_te = crate::descriptor::host::texture_view_epoch();
                        let hit = TESTED_DEPTH.get().1;
                        depth_hit_any |= hit;
                        if kind == ResourceType::Srv && w[0] == crate::descriptor::VIEW_TAG {
                            note_srv_readable_in(
                                srv_readable,
                                w,
                                reset_gen,
                                tested_depth,
                                *we,
                                cur_fg,
                                cur_te,
                                compute,
                                hit,
                            );
                        }
                    }
                }
            });
            TESTED_DEPTH.set((tested_depth, depth_before_hit || depth_hit_any));
        } else if depth_hit_any {
            TESTED_DEPTH.set((tested_depth, true));
        }
        return (depth_hit_any, depth_hit_mask);
    }

    let entries = &group.non_cbv_entries;
    if entries.is_empty() && selected.is_empty() {
        return (false, 0);
    }
    let cur_fg = crate::descriptor::forget_gen();
    let mut cur_te = crate::descriptor::host::texture_view_epoch();
    let mut depth_hit_any = false;
    let mut depth_hit_mask = 0u64;
    let mut miss_entry: Option<usize> = None;
    if let Some(cache) = srv_readable.as_deref() {
        let epoch = *we;
        for (ei, u) in entries.iter().enumerate() {
            if u.kind == ResourceType::Srv {
                let k = u.table_offset_dwords / 8;
                let aligned = u.table_offset_dwords.is_multiple_of(8);
                if aligned && k < 64 && (skip_srv_mask & (1u64 << k)) != 0 {
                    continue;
                }
                let w = if aligned {
                    cached_at(k)
                } else {
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { ((table + u64::from(u.table_offset_dwords) * 4) as *const [u32; 3]).read_unaligned() }
                };
                if w[0] == crate::descriptor::VIEW_TAG
                    && let Some(hit) =
                        srv_readable_hit_slice(cache, w, reset_gen, tested_depth, epoch, cur_fg, cur_te, compute)
                {
                    depth_hit_any |= hit;
                    if hit && aligned && k < 64 {
                        depth_hit_mask |= 1u64 << k;
                    }
                    continue;
                }
            }
            miss_entry = Some(ei);
            break;
        }
    } else if !entries.is_empty() {
        miss_entry = Some(0);
    }
    let mut miss_sel: Option<usize> = None;
    if miss_entry.is_none() && !selected.is_empty() {
        if let Some(cache) = srv_readable.as_deref() {
            let epoch = *we;
            for (si, &k) in selected.iter().enumerate() {
                if group.entry(k).is_some() {
                    continue;
                }
                let w = cached_at(k);
                if w[0] == crate::descriptor::VIEW_TAG
                    && let Some(hit) =
                        srv_readable_hit_slice(cache, w, reset_gen, tested_depth, epoch, cur_fg, cur_te, compute)
                {
                    depth_hit_any |= hit;
                    continue;
                }
                miss_sel = Some(si);
                break;
            }
        } else {
            miss_sel = Some(0);
        }
    }
    if miss_entry.is_some() || miss_sel.is_some() {
        let depth_before_hit = TESTED_DEPTH.get().1;
        crate::descriptor::host::with_cached_read_targets(|mut rt_cache| {
            if let Some(start_ei) = miss_entry {
                for u in &entries[start_ei..] {
                    let k = u.table_offset_dwords / 8;
                    let aligned = u.table_offset_dwords.is_multiple_of(8);
                    if u.kind == ResourceType::Srv && aligned && k < 64 && (skip_srv_mask & (1u64 << k)) != 0 {
                        continue;
                    }
                    let w = if aligned {
                        cached_at(k)
                    } else {
                        // SAFETY: a descriptor slot in title memory.
                        unsafe {
                            ((table + u64::from(u.table_offset_dwords) * 4) as *const [u32; 3]).read_unaligned()
                        }
                    };
                    if u.kind == ResourceType::Srv && w[0] == crate::descriptor::VIEW_TAG {
                        if let Some(hit) =
                            srv_readable_hit_in(srv_readable, w, reset_gen, tested_depth, *we, cur_fg, cur_te, compute)
                        {
                            depth_hit_any |= hit;
                            if hit && aligned && k < 64 {
                                depth_hit_mask |= 1u64 << k;
                            }
                            continue;
                        }
                        TESTED_DEPTH.set((tested_depth, false));
                        if let Some((_, target)) = rt_cache.as_deref_mut().and_then(|c| c.get(w)) {
                            readable_target(list, u.kind, target);
                            *we = list.write_epoch();
                            cur_te = crate::descriptor::host::texture_view_epoch();
                            let hit = TESTED_DEPTH.get().1;
                            depth_hit_any |= hit;
                            if hit && aligned && k < 64 {
                                depth_hit_mask |= 1u64 << k;
                            }
                            note_srv_readable_in(
                                srv_readable,
                                w,
                                reset_gen,
                                tested_depth,
                                *we,
                                cur_fg,
                                cur_te,
                                compute,
                                hit,
                            );
                        } else if let Some(view) = crate::descriptor::view_words(w) {
                            readable(list, u.kind, &view);
                            *we = list.write_epoch();
                            cur_te = crate::descriptor::host::texture_view_epoch();
                            let hit = TESTED_DEPTH.get().1;
                            depth_hit_any |= hit;
                            if hit && aligned && k < 64 {
                                depth_hit_mask |= 1u64 << k;
                            }
                            note_srv_readable_in(
                                srv_readable,
                                w,
                                reset_gen,
                                tested_depth,
                                *we,
                                cur_fg,
                                cur_te,
                                compute,
                                hit,
                            );
                        }
                        continue;
                    }
                    if w[0] == crate::descriptor::VIEW_TAG
                        && let Some((_, target)) = rt_cache.as_deref_mut().and_then(|c| c.get(w))
                    {
                        TESTED_DEPTH.set((tested_depth, false));
                        readable_target(list, u.kind, target);
                        *we = list.write_epoch();
                        cur_te = crate::descriptor::host::texture_view_epoch();
                        let hit = TESTED_DEPTH.get().1;
                        depth_hit_any |= hit;
                        if hit && u.kind == ResourceType::Srv && aligned && k < 64 {
                            depth_hit_mask |= 1u64 << k;
                        }
                    } else if let Some(view) = crate::descriptor::view_words(w) {
                        TESTED_DEPTH.set((tested_depth, false));
                        readable(list, u.kind, &view);
                        *we = list.write_epoch();
                        cur_te = crate::descriptor::host::texture_view_epoch();
                        let hit = TESTED_DEPTH.get().1;
                        depth_hit_any |= hit;
                        if hit && u.kind == ResourceType::Srv && aligned && k < 64 {
                            depth_hit_mask |= 1u64 << k;
                        }
                    }
                }
            }
            let start_si = if miss_entry.is_some() {
                0
            } else {
                miss_sel.unwrap_or(selected.len())
            };
            for &k in &selected[start_si..] {
                if group.entry(k).is_some() {
                    continue;
                }
                let w = cached_at(k);
                if w[0] == crate::descriptor::VIEW_TAG
                    && let Some(hit) =
                        srv_readable_hit_in(srv_readable, w, reset_gen, tested_depth, *we, cur_fg, cur_te, compute)
                {
                    depth_hit_any |= hit;
                    continue;
                }
                if w[0] == crate::descriptor::VIEW_TAG
                    && let Some((Some(kind), target)) = rt_cache.as_deref_mut().and_then(|c| c.get(w))
                {
                    TESTED_DEPTH.set((tested_depth, false));
                    readable_target(list, kind, target);
                    *we = list.write_epoch();
                    cur_te = crate::descriptor::host::texture_view_epoch();
                    let hit = TESTED_DEPTH.get().1;
                    depth_hit_any |= hit;
                    if kind == ResourceType::Srv {
                        note_srv_readable_in(
                            srv_readable,
                            w,
                            reset_gen,
                            tested_depth,
                            *we,
                            cur_fg,
                            cur_te,
                            compute,
                            hit,
                        );
                    }
                    continue;
                }
                if let Some(view) = crate::descriptor::view_words(w)
                    && let Some(kind) = view_kind(&view)
                {
                    TESTED_DEPTH.set((tested_depth, false));
                    readable(list, kind, &view);
                    *we = list.write_epoch();
                    cur_te = crate::descriptor::host::texture_view_epoch();
                    let hit = TESTED_DEPTH.get().1;
                    depth_hit_any |= hit;
                    if kind == ResourceType::Srv && w[0] == crate::descriptor::VIEW_TAG {
                        note_srv_readable_in(
                            srv_readable,
                            w,
                            reset_gen,
                            tested_depth,
                            *we,
                            cur_fg,
                            cur_te,
                            compute,
                            hit,
                        );
                    }
                }
            }
        });
        TESTED_DEPTH.set((tested_depth, depth_before_hit || depth_hit_any));
    } else if depth_hit_any {
        TESTED_DEPTH.set((tested_depth, true));
    }
    (depth_hit_any, depth_hit_mask)
}

#[inline]
fn mask_for_n(n: u32) -> u64 {
    if n >= 64 {
        u64::MAX
    } else if n == 0 {
        0
    } else {
        (1u64 << n) - 1
    }
}

#[inline]
fn port_cbv_mode_tag(port_cbv_on: bool, native_cbv_256: bool) -> u8 {
    if !port_cbv_on {
        if native_cbv_256 { 5 } else { 0 }
    } else if !crate::port_cbv::in_place_on() {
        1
    } else {
        2u8.saturating_add(crate::port_cbv::shadow_mode())
    }
}

/// Env toggle (`VICTORY_SLICE4_UNION=0|1`, default `1`) for Stage 1 direct
/// pure-CBV table handoff in `State::tables`.
#[inline]
fn slice4_union_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SLICE4_UNION").is_none_or(|v| v != "0"))
}

/// Env toggle (`VICTORY_W33_STAGE_SRV_FAST=0|1`, default `1`) for stage-aware
/// `FreshTable` SRV-ready fast path (always runs `sync_cached_table_cbvs` first,
/// isolates graphics vs compute masks, excludes RTAS tables, and gates on exact
/// `(list.epoch(), list.write_epoch(), tested_depth)`).
#[inline]
fn parse_w33_stage_srv_fast(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_none_or(|v| v != "0")
}

#[inline]
fn w33_stage_srv_fast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_w33_stage_srv_fast(std::env::var_os("VICTORY_W33_STAGE_SRV_FAST").as_deref()))
}

/// Legacy W32 env toggle (`VICTORY_W32_SRV_SKIP=0|1`, default `0` / opt-in `=1`).
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn parse_w32_srv_skip(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_some_and(|v| v == "1")
}

/// Stage-union descriptor table specification accumulated across multiple
/// stages (VS/MS + PS) sharing the same title descriptor table VA in one draw.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct StageTableUnion {
    table: u64,
    heap_ptr: usize,
    n: u32,
    active_mask: u64,
    read_mask: u64,
    cached_hash: u64,
    cached_flags: u8,
    stage_count: u8,
    eligible: bool,
    has_cached: bool,
    built_first: u32,
    built_tex_mask: u64,
    built_list_epoch: u64,
    built_wgen: u64,
    built_valid: bool,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn merge_stage_table_union_uninit(
    out: &mut [std::mem::MaybeUninit<StageTableUnion>; 8],
    len: &mut usize,
    heap_ptr: usize,
    table: u64,
    n: u32,
    active_mask: u64,
    read_mask: u64,
    eligible: bool,
) {
    // SAFETY: `out[..*len]` was initialized on prior calls to this helper.
    let initialized: &mut [StageTableUnion] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), *len) };
    for entry in initialized {
        if entry.table == table && entry.heap_ptr == heap_ptr {
            entry.n = entry.n.max(n);
            entry.active_mask |= active_mask;
            entry.read_mask |= read_mask;
            entry.stage_count = entry.stage_count.saturating_add(1);
            entry.eligible &= eligible;
            return;
        }
    }
    if *len < out.len() {
        out[*len].write(StageTableUnion {
            table,
            heap_ptr,
            n,
            active_mask,
            read_mask,
            cached_hash: 0,
            cached_flags: 0,
            stage_count: 1,
            eligible,
            has_cached: false,
            built_first: 0,
            built_tex_mask: 0,
            built_list_epoch: 0,
            built_wgen: 0,
            built_valid: false,
        });
        *len += 1;
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
#[inline]
fn merge_stage_table_union(
    out: &mut [StageTableUnion; 8],
    len: &mut usize,
    heap_ptr: usize,
    table: u64,
    n: u32,
    active_mask: u64,
    read_mask: u64,
    eligible: bool,
) {
    for entry in &mut out[..*len] {
        if entry.table == table && entry.heap_ptr == heap_ptr {
            entry.n = entry.n.max(n);
            entry.active_mask |= active_mask;
            entry.read_mask |= read_mask;
            entry.stage_count = entry.stage_count.saturating_add(1);
            entry.eligible &= eligible;
            return;
        }
    }
    if *len < out.len() {
        out[*len] = StageTableUnion {
            table,
            heap_ptr,
            n,
            active_mask,
            read_mask,
            cached_hash: 0,
            cached_flags: 0,
            stage_count: 1,
            eligible,
            has_cached: false,
            built_first: 0,
            built_tex_mask: 0,
            built_list_epoch: 0,
            built_wgen: 0,
            built_valid: false,
        };
        *len += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bytes_eq_avx2(a: *const u8, b: *const u8, byte_len: usize) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
    };
    debug_assert!(byte_len >= 32);
    if byte_len <= 64 {
        // Overlapping 32-byte head + tail compare covers 3..=5 descriptor slots in 1 branch.
        // SAFETY: `byte_len >= 32` so both `[0..32]` and `[byte_len-32..byte_len]` are in bounds.
        let tail = byte_len - 32;
        let eq0 = unsafe {
            _mm256_cmpeq_epi8(
                _mm256_loadu_si256(a.cast::<__m256i>()),
                _mm256_loadu_si256(b.cast::<__m256i>()),
            )
        };
        let eq1 = unsafe {
            _mm256_cmpeq_epi8(
                _mm256_loadu_si256(a.add(tail).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(tail).cast::<__m256i>()),
            )
        };
        return _mm256_movemask_epi8(_mm256_and_si256(eq0, eq1)) == -1i32;
    }
    let mut off = 0usize;
    let limit = byte_len - 32;
    while off < limit {
        // SAFETY: `off + 32 < byte_len`.
        let eq = unsafe {
            _mm256_cmpeq_epi8(
                _mm256_loadu_si256(a.add(off).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(off).cast::<__m256i>()),
            )
        };
        if _mm256_movemask_epi8(eq) != -1i32 {
            return false;
        }
        off += 32;
    }
    // SAFETY: `limit + 32 == byte_len`.
    let eq_tail = unsafe {
        _mm256_cmpeq_epi8(
            _mm256_loadu_si256(a.add(limit).cast::<__m256i>()),
            _mm256_loadu_si256(b.add(limit).cast::<__m256i>()),
        )
    };
    _mm256_movemask_epi8(eq_tail) == -1i32
}

#[inline(always)]
unsafe fn words_eq_contiguous(a: *const u8, b: *const u8, count: usize) -> bool {
    let byte_len = count * 12;
    match count {
        0 => true,
        1 => {
            // SAFETY: 12 bytes valid at `a` and `b`.
            let d64 = unsafe { a.cast::<u64>().read_unaligned() ^ b.cast::<u64>().read_unaligned() };
            let d32 = unsafe {
                a.add(8).cast::<u32>().read_unaligned() ^ b.add(8).cast::<u32>().read_unaligned()
            };
            (d64 | u64::from(d32)) == 0
        }
        2 => {
            // SAFETY: 24 bytes valid at `a` and `b`.
            let d0 = unsafe { a.cast::<u64>().read_unaligned() ^ b.cast::<u64>().read_unaligned() };
            let d1 = unsafe {
                a.add(8).cast::<u64>().read_unaligned() ^ b.add(8).cast::<u64>().read_unaligned()
            };
            let d2 = unsafe {
                a.add(16).cast::<u64>().read_unaligned() ^ b.add(16).cast::<u64>().read_unaligned()
            };
            (d0 | d1 | d2) == 0
        }
        _ => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fast() {
                // SAFETY: runtime verified AVX2 and `byte_len >= 36 >= 32`.
                return unsafe { bytes_eq_avx2(a, b, byte_len) };
            }
            let mut off = 0usize;
            while off + 8 <= byte_len {
                // SAFETY: `off + 8 <= byte_len`.
                if unsafe {
                    a.add(off).cast::<u64>().read_unaligned() != b.add(off).cast::<u64>().read_unaligned()
                } {
                    return false;
                }
                off += 8;
            }
            if off < byte_len {
                // SAFETY: `byte_len` is a multiple of 4 so `off + 4 == byte_len`.
                return unsafe {
                    a.add(off).cast::<u32>().read_unaligned() == b.add(off).cast::<u32>().read_unaligned()
                };
            }
            true
        }
    }
}

#[inline]
fn words_match_slice(
    slice: &[[u32; 3]],
    cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
    cached_len: usize,
    sparse_mask: u64,
) -> bool {
    if sparse_mask == 0 {
        if slice.len() != cached_len {
            return false;
        }
        // SAFETY: `slice` has `cached_len` items and `cached_words[..cached_len]` were
        // initialized by `hash_table_records*`.
        unsafe {
            words_eq_contiguous(
                slice.as_ptr().cast::<u8>(),
                cached_words.as_ptr().cast::<u8>(),
                cached_len,
            )
        }
    } else {
        let mut m = sparse_mask;
        let mut idx = 0usize;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            if k < cached_len {
                let Some(sw) = slice.get(idx) else {
                    return false;
                };
                // SAFETY: set-bit indices were initialized by `hash_table_records_masked*`.
                let cw = unsafe { cached_words[k].assume_init() };
                if ((sw[0] ^ cw[0]) | (sw[1] ^ cw[1]) | (sw[2] ^ cw[2])) != 0 {
                    return false;
                }
                idx += 1;
            }
        }
        idx == slice.len()
    }
}

/// Pushes initialized descriptor words from `cached_words` (all `0..cached_len`
/// when `sparse_mask == 0`, or only set-bit indices of `sparse_mask`) into
/// `arena` and returns `(offset, len)`.
#[inline]
fn push_active_words_into(
    arena: &mut Vec<[u32; 3]>,
    cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
    cached_len: usize,
    sparse_mask: u64,
) -> (u32, u16) {
    let off = arena.len() as u32;
    if sparse_mask == 0 {
        // SAFETY: `0..cached_len` were initialized by `hash_table_records*`.
        let init: &[[u32; 3]] =
            unsafe { std::slice::from_raw_parts(cached_words.as_ptr().cast(), cached_len) };
        arena.extend_from_slice(init);
    } else {
        let mut m = sparse_mask;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            if k < cached_len {
                // SAFETY: set-bit indices were initialized by `hash_table_records_masked*`.
                arena.push(unsafe { cached_words[k].assume_init() });
            }
        }
    }
    let len = (arena.len() - off as usize) as u16;
    (off, len)
}

type FreshReaderKey = (usize, usize, bool, usize);

#[derive(Clone, Copy, Default)]
struct FreshReader {
    key: FreshReaderKey,
    depth: bool,
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// Offset into `State::fresh_words`.
    words_off: u32,
    /// Number of packed `[u32; 3]` words in `State::fresh_words[words_off..words_off + words_len]`.
    words_len: u16,
    /// True if any slot used a per-list deferred scratch CBV (`list.defer_constants`);
    /// blocks content dedup across distinct title `table_va`s and excludes TLS caching.
    has_deferred_cbv: bool,
    /// True if any slot holds a DXR RTAS SRV (`ViewDimension == 11`); disables
    /// stage-aware SRV-ready fast skipping for this table.
    has_rtas: bool,
    /// True if any slot used `ListViews::primary_in_place` (requires O(1) per-list pin).
    uses_primary_in_place: bool,
    /// First slot index (`0..64`) using `primary_in_place`, or `u8::MAX` if unset.
    primary_cbv_slot: u8,
    /// Bitmask of non-primary in-place CBV slots (`0..64`) requiring `list.keep_in_place`.
    in_place_cbv_mask: u64,
    /// Bitmask of card-backed shadow CBV slots (`0..64`) requiring `refresh_cbv_pages`.
    shadow_cbv_mask: u64,
    /// `descriptor::host::texture_view_epoch()` captured when this table was built/validated.
    tex_epoch: u64,
    /// `rtas::tlas_view_epoch()` captured before building a `has_rtas` table.
    tlas_epoch: u64,
    /// Bitmask of texture slots (`0..64`) for `texture_slot_tabled` / `mirror_after`.
    tex_mask: u64,
    /// `HostList::epoch()` at which `in_place` + `shadow_cbv` were last synced on this list.
    cbv_epoch: u64,
    /// `GPU_WRITE_GEN` at which `shadow_cbv_mask` was last refreshed on this list.
    shadow_cbv_wgen: u64,
    /// Number of valid `ready` entries recorded at `epoch` (0 = none, 1 = `ready0` only,
    /// 2..=16 = `ready0` plus overflow chain starting at `ready_overflow_head`).
    ready_len: u8,
    /// Head index into `State::fresh_ready_overflow` (`u32::MAX` = none).
    ready_overflow_head: u32,
    /// Title VA where this table was first built (used to distinguish same-VA vs content dedup).
    table_va: u64,
    /// The list's epoch ([`HostList::write_epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    /// First inline ready entry (valid when `ready_len > 0`).
    ready0: FreshReader,
    /// Stage-aware SRV-only readiness at exact `(srv_ready_list_epoch,
    /// srv_ready_write_epoch, srv_ready_tested_depth)` with SEPARATE graphics
    /// (`srv_ready_gfx_mask` / `srv_ready_gfx_depth_mask`) and compute
    /// (`srv_ready_cs_mask`) bitmasks so graphics readiness never skips compute
    /// SRV transitions and list cuts / write_epoch bumps invalidate immediately.
    srv_ready_list_epoch: u64,
    srv_ready_write_epoch: u64,
    srv_ready_tested_depth: usize,
    srv_ready_gfx_mask: u64,
    srv_ready_gfx_depth_mask: u64,
    srv_ready_cs_mask: u64,
}

impl FreshTable {
    #[inline]
    fn srv_ready_fast(
        &self,
        list_epoch: u64,
        write_epoch: u64,
        tested_depth: usize,
        compute: bool,
        want_mask: u64,
    ) -> Option<bool> {
        if self.has_rtas
            || self.srv_ready_list_epoch != list_epoch
            || self.srv_ready_write_epoch != write_epoch
            || self.srv_ready_tested_depth != tested_depth
        {
            return None;
        }
        let stage_mask = if compute {
            self.srv_ready_cs_mask
        } else {
            self.srv_ready_gfx_mask
        };
        if (want_mask & !stage_mask) == 0 {
            let depth_hit = !compute && (want_mask & self.srv_ready_gfx_depth_mask) != 0;
            Some(depth_hit)
        } else {
            None
        }
    }

    #[inline]
    fn srv_skip_mask(&self, list_epoch: u64, write_epoch: u64, tested_depth: usize, compute: bool) -> u64 {
        if self.has_rtas
            || self.srv_ready_list_epoch != list_epoch
            || self.srv_ready_write_epoch != write_epoch
            || self.srv_ready_tested_depth != tested_depth
        {
            return 0;
        }
        if compute {
            self.srv_ready_cs_mask
        } else {
            self.srv_ready_gfx_mask
        }
    }

    #[inline]
    fn note_srv_ready(
        &mut self,
        list_epoch: u64,
        write_epoch: u64,
        tested_depth: usize,
        compute: bool,
        synced_mask: u64,
        depth_mask: u64,
    ) {
        if self.has_rtas {
            return;
        }
        if self.srv_ready_list_epoch != list_epoch
            || self.srv_ready_write_epoch != write_epoch
            || self.srv_ready_tested_depth != tested_depth
        {
            self.srv_ready_list_epoch = list_epoch;
            self.srv_ready_write_epoch = write_epoch;
            self.srv_ready_tested_depth = tested_depth;
            self.srv_ready_gfx_mask = 0;
            self.srv_ready_gfx_depth_mask = 0;
            self.srv_ready_cs_mask = 0;
        }
        if compute {
            self.srv_ready_cs_mask |= synced_mask;
        } else {
            self.srv_ready_gfx_mask |= synced_mask;
            self.srv_ready_gfx_depth_mask |= depth_mask;
        }
    }
    #[inline]
    fn find_ready(&self, overflow: &[(FreshReader, u32)], reader: FreshReaderKey) -> Option<bool> {
        if self.ready_len == 0 {
            return None;
        }
        if self.ready0.key == reader {
            return Some(self.ready0.depth);
        }
        let mut cur = self.ready_overflow_head;
        while cur != u32::MAX {
            let &(entry, next) = &overflow[cur as usize];
            if entry.key == reader {
                return Some(entry.depth);
            }
            cur = next;
        }
        None
    }

    #[inline]
    fn clear_ready(&mut self) {
        self.ready_len = 0;
        self.ready_overflow_head = u32::MAX;
    }

    #[inline]
    fn push_ready(&mut self, overflow: &mut Vec<(FreshReader, u32)>, reader: FreshReaderKey, depth: bool) {
        if self.ready_len >= 16 {
            return;
        }
        let entry = FreshReader { key: reader, depth };
        if self.ready_len == 0 {
            self.ready0 = entry;
            self.ready_len = 1;
        } else {
            let idx = overflow.len() as u32;
            overflow.push((entry, self.ready_overflow_head));
            self.ready_overflow_head = idx;
            self.ready_len += 1;
        }
    }

    #[inline]
    fn words_match(
        &self,
        arena: &[[u32; 3]],
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
    ) -> bool {
        let start = self.words_off as usize;
        let slice = &arena[start..start + usize::from(self.words_len)];
        words_match_slice(slice, cached_words, cached_len, sparse_mask)
    }
}

/// Exact key for per-worker TLS [`FrameTableCache`] covering every factor that
/// affects the final host descriptor bytes in `HostHeap`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug)]
struct FrameTableKey {
    host_id: u64,
    active_mask: u64,
    words_hash: u64,
    raw_twins: u32,
    /// Low 8 bits = `n` (1..=64), bits 8..16 = `port_cbv_mode`, bit 16 = `amd_direct`.
    meta: u32,
}

impl FrameTableKey {
    #[inline]
    fn new(
        host_id: u64,
        raw_twins: u32,
        n: u32,
        port_cbv_mode: u8,
        amd_direct: bool,
        active_mask: u64,
        words_hash: u64,
    ) -> Self {
        let meta = (n & 0xff)
            | (u32::from(port_cbv_mode) << 8)
            | (u32::from(amd_direct) << 16);
        Self {
            host_id,
            active_mask,
            words_hash,
            raw_twins,
            meta,
        }
    }
}

#[derive(Clone, Copy)]
struct FrameTableEntry {
    first: u32,
    words_off: u32,
    words_len: u16,
    slab_idx: u8,
    /// Per-slab slot generation stamped from `FrameTableCache::slab_gens[slab_idx]`
    /// on insert, enabling O(1) per-slab invalidation without `HashMap::retain`.
    slot_gen: u32,
    /// `Zone2Slab::slab_gen()` for cross-worker `SharedFrameShard` / `SharedHitMirror`.
    slab_gen: u64,
    /// Last `descriptor::forget_gen()` verified against non-inline `Views::list` slots.
    checked_fg: u64,
    /// Last `shadow::buffers_removed()` verified against `shadows_off..+shadows_len`.
    checked_sg: u64,
    /// Offset into `FrameTableCache::shadows`.
    shadows_off: u32,
    /// Count of weak `Shadow` handles in `FrameTableCache::shadows` backing this table.
    shadows_len: u8,
    tex_epoch: u64,
    tex_mask: u64,
    in_place_cbv_mask: u64,
    shadow_cbv_mask: u64,
    table_va: u64,
    uses_primary_in_place: bool,
    /// First slot index (`0..64`) using `primary_in_place`, or `u8::MAX` if unset,
    /// enabling O(1) recovery after `let_go_ephemeral_mru()` or cross-worker hits.
    primary_cbv_slot: u8,
    /// True if any active slot in `words` is a non-inline `Views::list` record
    /// that can be invalidated by `descriptor::forget` / `free_ownerless`.
    has_non_inline_view: bool,
    /// Fail-closed per-entry flag: if true, any `shadow::buffers_removed()` bump
    /// evicts this entry without wiping the slab (used on `>8` shadows or untracked views).
    strict_sg: bool,
    /// True if any slot was populated via `ListViews::make_listed_into` (so cross-worker
    /// shared lookups invalidate when `list_views_any_clear_gen()` advances).
    uses_list_views: bool,
    /// True if any slot holds a DXR RTAS SRV (`ViewDimension == 11`).
    has_rtas: bool,
}

/// Stack-allocated upgraded `Arc<Shadow>` set collected on a Zone-2 descriptor table cache hit so
/// the caller can touch & pin every backing `Shadow.buffer` onto `HostList` outside cache locks.
struct PinnedTableShadows {
    buf: [Option<std::sync::Arc<crate::shadow::Shadow>>; crate::descriptor::host::MAX_TABLE_SHADOWS],
    len: usize,
}

impl PinnedTableShadows {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [const { None }; crate::descriptor::host::MAX_TABLE_SHADOWS],
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        for slot in &mut self.buf[..self.len] {
            *slot = None;
        }
        self.len = 0;
    }

    #[inline]
    fn push(&mut self, shadow: std::sync::Arc<crate::shadow::Shadow>) -> bool {
        if self.len < self.buf.len() {
            self.buf[self.len] = Some(shadow);
            self.len += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = &std::sync::Arc<crate::shadow::Shadow>> {
        self.buf[..self.len].iter().filter_map(Option::as_ref)
    }
}

/// Validates a byte offset into a view descriptor heap for a static
/// `RootType::Table` binding whose shader elided per-load `VIEW_LIMIT`
/// clamping (`VICTORY_ELIDE_TABLE_CLAMP=1`). Returns `Some(offset)` when
/// `table_base + max_static_slot < view_limit` (`views - 1`), falls back to the
/// permanent null tail `(view_limit - max_static_slot) * 32` when OOB or unset
/// and `max_static_slot <= NULL_TABLE_SLOTS`, or returns `None` if an OOB table
/// exceeds the permanent null tail (caller drops the draw).
#[inline]
fn clamp_static_view_table_offset(
    offset_bytes: Option<u32>,
    max_static_slot: u32,
    view_limit: u32,
) -> Option<u32> {
    if view_limit == 0 {
        return Some(offset_bytes.unwrap_or(0));
    }
    if let Some(off) = offset_bytes {
        let base = off / 32;
        if base
            .checked_add(max_static_slot)
            .is_some_and(|end| end < view_limit)
        {
            return Some(off);
        }
    }
    if max_static_slot <= crate::descriptor::host::NULL_TABLE_SLOTS
        && max_static_slot <= view_limit
    {
        Some((view_limit - max_static_slot).saturating_mul(32))
    } else {
        None
    }
}

struct SlabSlot {
    slab: std::sync::Arc<crate::descriptor::host::Zone2Slab>,
    created_frame: u64,
    last_hit_frame: u64,
    entry_count: u32,
    words_count: u32,
    shadows_count: u32,
}

/// Per-worker TLS cache of deduplicated ephemeral Zone-2 descriptor tables
/// across a rolling multi-frame window (`VICTORY_TABLE_CACHE`, on unless `"0"`).
struct FrameTableCache {
    epoch_start_frame: u64,
    last_checked_frame: u64,
    last_frame_window: u64,
    host_id: u64,
    heap_slab_gen: u64,
    shadow_gen: u64,
    lv_epochs: (u64, u64, u64),
    active_slab: Option<(u8, u32, u32)>,
    spare_slab: Option<(u8, u32, u32)>,
    /// Per-slab-slot generation counters (256 bytes = 4 cache lines) enabling O(1)
    /// `retire_slab_mask` invalidation with zero `HashMap::retain` scans.
    slab_gens: [u32; Self::MAX_SLABS],
    slabs: Vec<Option<SlabSlot>>,
    live_slabs: usize,
    live_entries: usize,
    entries: std::collections::HashMap<
        FrameTableKey,
        FrameTableEntry,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    words: Vec<[u32; 3]>,
    shadows: Vec<std::sync::Weak<crate::shadow::Shadow>>,
    dirty_words: usize,
    dirty_shadows: usize,
    #[cfg(test)]
    compact_count: u64,
    #[cfg(test)]
    sweep_count: u64,
}

impl FrameTableCache {
    const MAX_ENTRIES: usize = 32_768;
    const MAX_SLABS: usize = 64;
    const MAX_SLABS_MEDIUM: usize = 48;
    const MAX_SLABS_SMALL: usize = 16;
    const MAX_WORDS: usize = 524_288;
    const MAX_SHADOWS: usize = 65_536;

    fn new() -> Self {
        Self {
            epoch_start_frame: u64::MAX,
            last_checked_frame: u64::MAX,
            last_frame_window: 1,
            host_id: 0,
            heap_slab_gen: 0,
            shadow_gen: 0,
            lv_epochs: (0, 0, 0),
            active_slab: None,
            spare_slab: None,
            slab_gens: [1; Self::MAX_SLABS],
            slabs: Vec::new(),
            live_slabs: 0,
            live_entries: 0,
            entries: std::collections::HashMap::default(),
            words: Vec::new(),
            shadows: Vec::new(),
            dirty_words: 0,
            dirty_shadows: 0,
            #[cfg(test)]
            compact_count: 0,
            #[cfg(test)]
            sweep_count: 0,
        }
    }

    #[inline]
    fn current_frame_or_zero(&self) -> u64 {
        if self.last_checked_frame == u64::MAX {
            0
        } else {
            self.last_checked_frame
        }
    }

    #[inline]
    fn account_removed_entry(&mut self, old: FrameTableEntry) {
        let sidx = usize::from(old.slab_idx);
        if sidx < Self::MAX_SLABS && old.slot_gen == self.slab_gens[sidx] {
            if let Some(slot) = self.slabs.get_mut(sidx).and_then(Option::as_mut) {
                slot.entry_count = slot.entry_count.saturating_sub(1);
                slot.words_count = slot.words_count.saturating_sub(u32::from(old.words_len));
                slot.shadows_count = slot.shadows_count.saturating_sub(u32::from(old.shadows_len));
            }
            self.live_entries = self.live_entries.saturating_sub(1);
            self.dirty_words = self.dirty_words.saturating_add(usize::from(old.words_len));
            self.dirty_shadows = self.dirty_shadows.saturating_add(usize::from(old.shadows_len));
        }
    }

    /// Lazily sweeps entries belonging to already-retired slab generations.
    /// Only invoked on capacity ceiling, arena compaction, or `u32` gen wraparound.
    fn sweep_dead_entries(&mut self) {
        #[cfg(test)]
        {
            self.sweep_count += 1;
        }
        let gens = &self.slab_gens;
        self.entries.retain(|_, e| {
            let sidx = usize::from(e.slab_idx);
            sidx < Self::MAX_SLABS && e.slot_gen == gens[sidx]
        });
        self.live_entries = self.entries.len();
    }

    /// Retires all slabs owned by this TLS cache at `retire_fence` and clears
    /// cached entries while keeping container capacities warm.
    fn retire_all(&mut self, retire_fence: u64) -> usize {
        let mut count = 0usize;
        for (idx, slot) in self.slabs.drain(..).enumerate() {
            if let Some(slot) = slot {
                slot.slab.mark_retired(retire_fence);
                if idx < Self::MAX_SLABS {
                    self.slab_gens[idx] = self.slab_gens[idx].wrapping_add(1);
                }
                count += 1;
            }
        }
        self.live_slabs = 0;
        self.live_entries = 0;
        self.active_slab = None;
        self.spare_slab = None;
        self.entries.clear();
        self.words.clear();
        self.shadows.clear();
        self.dirty_words = 0;
        self.dirty_shadows = 0;
        count
    }

    /// Compacts `words` and `shadows` arenas in-place across surviving entries
    /// after rolling per-slab retirement, with zero atomic `Weak` refcount churn.
    fn compact_arenas(&mut self) {
        #[cfg(test)]
        {
            self.compact_count += 1;
        }
        if self.entries.len() > self.live_entries {
            self.sweep_dead_entries();
        }
        self.dirty_words = 0;
        self.dirty_shadows = 0;
        if self.entries.is_empty() {
            self.words.clear();
            self.shadows.clear();
            return;
        }
        let old_words = std::mem::take(&mut self.words);
        let mut old_shadows = std::mem::take(&mut self.shadows);
        let mut new_words = Vec::with_capacity(old_words.len().min(Self::MAX_WORDS));
        let mut new_shadows = Vec::with_capacity(old_shadows.len().min(Self::MAX_SHADOWS));
        for entry in self.entries.values_mut() {
            let ws = entry.words_off as usize;
            let we = ws.saturating_add(usize::from(entry.words_len));
            if let Some(slice) = old_words.get(ws..we) {
                entry.words_off = new_words.len() as u32;
                new_words.extend_from_slice(slice);
            } else {
                entry.words_off = 0;
                entry.words_len = 0;
            }
            if entry.shadows_len > 0 {
                let ss = entry.shadows_off as usize;
                let se = ss.saturating_add(usize::from(entry.shadows_len));
                if se <= old_shadows.len() {
                    entry.shadows_off = new_shadows.len() as u32;
                    for slot in &mut old_shadows[ss..se] {
                        new_shadows.push(std::mem::take(slot));
                    }
                } else {
                    entry.shadows_off = 0;
                    entry.shadows_len = 0;
                    entry.strict_sg = true;
                }
            } else {
                entry.shadows_off = 0;
            }
        }
        self.words = new_words;
        self.shadows = new_shadows;
    }

    /// Retires only the slab indices set in `dead_mask` (bits `0..64`) in
    /// O(popcount) time via per-slab generation counters (`slab_gens: [u32; 64]`),
    /// completely eliminating O(N) `HashMap::retain` scans on slab retirement.
    fn retire_slab_mask(&mut self, dead_mask: u64, retire_fence: impl FnOnce() -> u64) -> usize {
        if dead_mask == 0 {
            return 0;
        }
        let fence = retire_fence();
        let mut retired = 0usize;
        let mut wrapped = false;
        let mut m = dead_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(slot) = self.slabs.get_mut(idx).and_then(Option::take) {
                slot.slab.mark_retired(fence);
                let next_gen = self.slab_gens[idx].wrapping_add(1);
                self.slab_gens[idx] = next_gen;
                if next_gen == 0 {
                    wrapped = true;
                }
                self.live_slabs = self.live_slabs.saturating_sub(1);
                self.live_entries = self.live_entries.saturating_sub(slot.entry_count as usize);
                self.dirty_words = self.dirty_words.saturating_add(slot.words_count as usize);
                self.dirty_shadows = self.dirty_shadows.saturating_add(slot.shadows_count as usize);
                retired += 1;
            }
        }
        if retired == 0 {
            return 0;
        }
        if let Some((idx, _, _)) = self.active_slab
            && idx < 64
            && (dead_mask & (1u64 << idx)) != 0
        {
            self.active_slab = None;
        }
        if let Some((idx, _, _)) = self.spare_slab
            && idx < 64
            && (dead_mask & (1u64 << idx)) != 0
        {
            self.spare_slab = None;
        }
        if self.live_slabs == 0 {
            self.slabs.clear();
            self.entries.clear();
            self.words.clear();
            self.shadows.clear();
            self.live_entries = 0;
            self.dirty_words = 0;
            self.dirty_shadows = 0;
        } else if (self.words.len() > (Self::MAX_WORDS * 3) / 4 && self.dirty_words >= Self::MAX_WORDS / 4)
            || (self.shadows.len() > (Self::MAX_SHADOWS * 3) / 4 && self.dirty_shadows >= Self::MAX_SHADOWS / 4)
        {
            self.compact_arenas();
        } else if wrapped || self.entries.len() > Self::MAX_ENTRIES + Self::MAX_ENTRIES / 2 {
            self.sweep_dead_entries();
        }
        retired
    }

    /// Retires any slabs whose `last_hit_frame` aged past `win` frames (or whose
    /// `created_frame` exceeded `4 * win` frames, or that were already retired).
    fn retire_expired_slabs(
        &mut self,
        frame: u64,
        win: u64,
        retire_fence: impl FnOnce() -> u64,
    ) -> usize {
        if self.live_slabs == 0 {
            return 0;
        }
        let win = win.max(1);
        let max_life = win.saturating_mul(4);
        let mut dead_mask = 0u64;
        for (idx, slot) in self.slabs.iter().enumerate() {
            if idx >= 64 {
                break;
            }
            let Some(slot) = slot else {
                continue;
            };
            let last_hit = slot.last_hit_frame.max(slot.slab.last_hit_frame());
            if slot.slab.is_retired()
                || frame < slot.created_frame
                || frame.saturating_sub(last_hit) >= win
                || frame.saturating_sub(slot.created_frame) >= max_life
            {
                dead_mask |= 1u64 << idx;
            }
        }
        self.retire_slab_mask(dead_mask, retire_fence)
    }

    /// Synchronizes this TLS cache against the rolling multi-frame window,
    /// heap identity, Zone-2 slab invalidation generation, `ListViews` drain/wrap
    /// epochs, and dynamic-slot backpressure.
    ///
    /// Unrelated `shadow_gen` bumps do NOT wipe the cache; individual entries
    /// validate their weak `Shadow` references lazily in [`Self::lookup`].
    /// Frame advance retires ONLY cold/aged-out slabs instead of wiping hot slabs.
    ///
    /// Returns `(slabs_retired, reason)` where `reason` is:
    /// `0`=none, `1`=frame_window, `3`=lv_epochs, `4`=host/slab_gen/low_free.
    #[allow(clippy::too_many_arguments)]
    fn sync_epochs(
        &mut self,
        frame: u64,
        frame_window: u64,
        host_id: u64,
        heap_slab_gen: u64,
        shadow_gen: u64,
        lv_epochs: (u64, u64, u64),
        low_free: bool,
        retire_fence: impl FnOnce() -> u64,
    ) -> (usize, u8) {
        let win = frame_window.max(1);
        self.last_frame_window = win;
        self.shadow_gen = shadow_gen;
        if self.host_id == host_id
            && self.heap_slab_gen == heap_slab_gen
            && self.lv_epochs == lv_epochs
            && !low_free
            && self.last_checked_frame == frame
            && self.epoch_start_frame != u64::MAX
        {
            return (0, 0);
        }
        let hard_reason = if self.host_id != host_id || self.heap_slab_gen != heap_slab_gen || low_free {
            4u8
        } else if self.lv_epochs != lv_epochs {
            3u8
        } else if self.epoch_start_frame == u64::MAX || frame < self.epoch_start_frame {
            1u8
        } else {
            0u8
        };
        if hard_reason != 0 {
            let retired = if self.live_slabs > 0 || !self.entries.is_empty() {
                self.retire_all(retire_fence())
            } else {
                0
            };
            self.epoch_start_frame = frame;
            self.last_checked_frame = frame;
            self.host_id = host_id;
            self.heap_slab_gen = heap_slab_gen;
            self.lv_epochs = lv_epochs;
            return (retired, if retired > 0 { hard_reason } else { 0 });
        }
        self.last_checked_frame = frame;
        let retired = self.retire_expired_slabs(frame, win, retire_fence);
        if self.live_slabs == 0 {
            self.epoch_start_frame = frame;
        }
        (retired, if retired > 0 { 1u8 } else { 0u8 })
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    fn lookup(
        &mut self,
        key: &FrameTableKey,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_fg: u64,
        cur_sg: u64,
        tex_epoch_now: impl FnOnce() -> u64,
        is_live: impl Fn(u32, u32) -> bool,
        sg_evicted: &mut bool,
    ) -> Option<(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
        let mut pins = PinnedTableShadows::new();
        self.lookup_with_pins(
            key,
            cached_words,
            cached_len,
            sparse_mask,
            cur_fg,
            cur_sg,
            tex_epoch_now,
            is_live,
            sg_evicted,
            &mut pins,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_with_pins(
        &mut self,
        key: &FrameTableKey,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_fg: u64,
        cur_sg: u64,
        tex_epoch_now: impl FnOnce() -> u64,
        is_live: impl Fn(u32, u32) -> bool,
        sg_evicted: &mut bool,
        pins: &mut PinnedTableShadows,
    ) -> Option<(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
        pins.clear();
        let mut entry = *self.entries.get(key)?;
        let sidx = usize::from(entry.slab_idx);
        if sidx >= Self::MAX_SLABS || entry.slot_gen != self.slab_gens[sidx] {
            self.entries.remove(key);
            return None;
        }
        let Some(slot) = self.slabs.get_mut(sidx).and_then(Option::as_mut) else {
            self.remove(key);
            return None;
        };
        if slot.slab.is_retired()
            || slot.slab.slab_gen() != entry.slab_gen
            || slot.slab.host_id() != key.host_id
        {
            self.remove(key);
            return None;
        }
        if entry.tex_mask != 0 && entry.tex_epoch != tex_epoch_now() {
            self.remove(key);
            return None;
        }
        let start = entry.words_off as usize;
        let end = start.saturating_add(usize::from(entry.words_len));
        let slice = self.words.get(start..end)?;
        if !words_match_slice(slice, cached_words, cached_len, sparse_mask) {
            return None;
        }
        // Always upgrade & validate every backing `Shadow` on hit (not only on `checked_sg != cur_sg`)
        // so the caller pins `s.buffer` onto `HostList` before `shadow::let_go_idle` can reclaim it.
        let mut updated = false;
        if entry.checked_sg != cur_sg {
            if entry.strict_sg {
                self.remove(key);
                *sg_evicted = true;
                return None;
            }
            entry.checked_sg = cur_sg;
            updated = true;
        }
        if entry.shadows_len > 0 {
            let s_start = entry.shadows_off as usize;
            let s_end = s_start.saturating_add(usize::from(entry.shadows_len));
            let Some(s_slice) = self.shadows.get(s_start..s_end) else {
                self.remove(key);
                *sg_evicted = true;
                return None;
            };
            for w in s_slice {
                let Some(s) = w.upgrade() else {
                    pins.clear();
                    self.remove(key);
                    *sg_evicted = true;
                    return None;
                };
                if s.is_removed() || !pins.push(s) {
                    pins.clear();
                    self.remove(key);
                    *sg_evicted = true;
                    return None;
                }
            }
        }
        // Lazy per-entry `forget_gen` verification: inline CONSTANT/PLACED views
        // never die on `forget()`, and unrelated resource releases never wipe
        // live entries in this worker's cache.
        if entry.has_non_inline_view && entry.checked_fg != cur_fg {
            let all_live = slice.iter().all(|w| {
                if w[0] != crate::descriptor::VIEW_TAG {
                    return true;
                }
                let kind = w[2] >> crate::descriptor::KIND_SHIFT;
                if kind == crate::descriptor::CONSTANT || kind == crate::descriptor::PLACED {
                    return true;
                }
                is_live(w[1], w[2])
            });
            if !all_live {
                pins.clear();
                self.remove(key);
                return None;
            }
            entry.checked_fg = cur_fg;
            updated = true;
        }
        if self.last_checked_frame != u64::MAX && slot.last_hit_frame < self.last_checked_frame {
            slot.last_hit_frame = self.last_checked_frame;
            slot.slab.touch_frame(self.last_checked_frame);
        }
        let slab = std::sync::Arc::clone(&slot.slab);
        if updated && let Some(stored) = self.entries.get_mut(key) {
            stored.checked_fg = entry.checked_fg;
            stored.checked_sg = entry.checked_sg;
        }
        Some((entry, slab))
    }

    #[inline]
    fn remove(&mut self, key: &FrameTableKey) {
        if let Some(old) = self.entries.remove(key) {
            self.account_removed_entry(old);
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn alloc_slots(
        &mut self,
        n: u32,
        alloc_slab: impl FnOnce(u32) -> Option<std::sync::Arc<crate::descriptor::host::Zone2Slab>>,
    ) -> Option<(u32, u8, u64, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
        self.alloc_slots_capped(n, Self::MAX_SLABS, alloc_slab)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn alloc_slots_capped(
        &mut self,
        n: u32,
        max_slabs: usize,
        alloc_slab: impl FnOnce(u32) -> Option<std::sync::Arc<crate::descriptor::host::Zone2Slab>>,
    ) -> Option<(u32, u8, u64, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
        self.alloc_slots_with_evict(n, max_slabs, || 0, alloc_slab).0
    }

    /// Allocates `n` contiguous slots from `active_slab`, `spare_slab`, or a new
    /// `Zone2Slab`. When at slab/entry/word capacity across frames, smoothly evicts
    /// the single coldest slab from an earlier frame instead of dropping caching or
    /// wiping the entire cache.
    fn alloc_slots_with_evict(
        &mut self,
        n: u32,
        max_slabs: usize,
        retire_fence: impl FnOnce() -> u64,
        alloc_slab: impl FnOnce(u32) -> Option<std::sync::Arc<crate::descriptor::host::Zone2Slab>>,
    ) -> (Option<(u32, u8, u64, std::sync::Arc<crate::descriptor::host::Zone2Slab>)>, usize) {
        if n == 0 || n > 64 {
            return (None, 0);
        }
        if let Some((idx, next, rem)) = &mut self.active_slab {
            if let Some(slot) = self.slabs.get(usize::from(*idx)).and_then(Option::as_ref)
                && !slot.slab.is_retired()
            {
                if *rem >= n {
                    let first = *next;
                    *next += n;
                    *rem -= n;
                    return (
                        Some((first, *idx, slot.slab.slab_gen(), std::sync::Arc::clone(&slot.slab))),
                        0,
                    );
                }
            } else {
                self.active_slab = None;
            }
        }
        if let Some((idx, next, rem)) = &mut self.spare_slab {
            if let Some(slot) = self.slabs.get(usize::from(*idx)).and_then(Option::as_ref)
                && !slot.slab.is_retired()
            {
                if *rem >= n {
                    let first = *next;
                    *next += n;
                    *rem -= n;
                    return (
                        Some((first, *idx, slot.slab.slab_gen(), std::sync::Arc::clone(&slot.slab))),
                        0,
                    );
                }
            } else {
                self.spare_slab = None;
            }
        }
        let cap = max_slabs.min(Self::MAX_SLABS);
        let cur_frame = self.current_frame_or_zero();
        let mut rotated = 0usize;
        if self.live_slabs >= cap
            || self.live_entries >= Self::MAX_ENTRIES
            || self.words.len().saturating_add(n as usize) > Self::MAX_WORDS
        {
            let active_idx = self.active_slab.map(|a| usize::from(a.0));
            let victim = self
                .slabs
                .iter()
                .enumerate()
                .filter_map(|(i, s)| {
                    let slot = s.as_ref()?;
                    if i >= 64 || Some(i) == active_idx || slot.created_frame >= cur_frame {
                        return None;
                    }
                    let last_hit = slot.last_hit_frame.max(slot.slab.last_hit_frame());
                    Some((last_hit, slot.created_frame, i))
                })
                .min()
                .map(|(_, _, i)| i);
            if let Some(vi) = victim {
                rotated = self.retire_slab_mask(1u64 << vi, retire_fence);
            }
        }
        if self.live_slabs >= cap || self.live_entries >= Self::MAX_ENTRIES {
            return (None, rotated);
        }
        let Some(slab) = alloc_slab(n) else {
            return (None, rotated);
        };
        if slab.is_retired() || slab.len() < n {
            return (None, rotated);
        }
        slab.touch_frame(cur_frame);
        let slot_pos = if let Some(pos) = self.slabs.iter().position(Option::is_none) {
            pos
        } else if self.slabs.len() < Self::MAX_SLABS {
            self.slabs.push(None);
            self.slabs.len() - 1
        } else {
            return (None, rotated);
        };
        let Ok(idx) = u8::try_from(slot_pos) else {
            return (None, rotated);
        };
        let base = slab.base();
        let rem = slab.len() - n;
        let slab_gen = slab.slab_gen();
        self.slabs[slot_pos] = Some(SlabSlot {
            slab: std::sync::Arc::clone(&slab),
            created_frame: cur_frame,
            last_hit_frame: cur_frame,
            entry_count: 0,
            words_count: 0,
            shadows_count: 0,
        });
        self.live_slabs += 1;
        if let Some(prev) = self.active_slab.take()
            && prev.2 > self.spare_slab.map_or(0, |s| s.2)
        {
            self.spare_slab = Some(prev);
        }
        if rem > 0 {
            self.active_slab = Some((idx, base + n, rem));
        }
        (Some((base, idx, slab_gen, slab)), rotated)
    }

    #[cfg(test)]
    fn insert(
        &mut self,
        key: FrameTableKey,
        entry: FrameTableEntry,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
    ) -> bool {
        self.insert_with_shadows(key, entry, cached_words, cached_len, sparse_mask, &mut [])
    }

    #[cfg(test)]
    fn insert_with_shadows(
        &mut self,
        key: FrameTableKey,
        entry: FrameTableEntry,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        shadows: &mut [Option<std::sync::Weak<crate::shadow::Shadow>>],
    ) -> bool {
        self.insert_with_shadows_flag(key, entry, cached_words, cached_len, sparse_mask, shadows, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_with_shadows_flag(
        &mut self,
        key: FrameTableKey,
        mut entry: FrameTableEntry,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        shadows: &mut [Option<std::sync::Weak<crate::shadow::Shadow>>],
        known_non_inline: Option<bool>,
    ) -> bool {
        if self.entries.len() >= Self::MAX_ENTRIES {
            if self.entries.len() > self.live_entries {
                self.sweep_dead_entries();
            }
            if self.entries.len() >= Self::MAX_ENTRIES && !self.entries.contains_key(&key) {
                return false;
            }
        }
        let sidx = usize::from(entry.slab_idx);
        if sidx >= Self::MAX_SLABS {
            return false;
        }
        let needed = if sparse_mask == 0 {
            cached_len
        } else {
            (sparse_mask.count_ones() as usize).min(cached_len)
        };
        if self.words.len().saturating_add(needed) > Self::MAX_WORDS {
            if self.dirty_words >= Self::MAX_WORDS / 8 {
                self.compact_arenas();
            }
            if self.words.len().saturating_add(needed) > Self::MAX_WORDS {
                return false;
            }
        }
        let Some(slot) = self.slabs.get(sidx).and_then(Option::as_ref) else {
            return false;
        };
        if slot.slab.is_retired()
            || slot.slab.slab_gen() != entry.slab_gen
            || slot.slab.host_id() != key.host_id
        {
            return false;
        }
        if !entry.strict_sg && !shadows.is_empty() {
            if self.shadows.len().saturating_add(shadows.len()) > Self::MAX_SHADOWS
                && self.dirty_shadows >= Self::MAX_SHADOWS / 8
            {
                self.compact_arenas();
            }
            if self.shadows.len().saturating_add(shadows.len()) <= Self::MAX_SHADOWS
                && let Ok(off) = u32::try_from(self.shadows.len())
            {
                let mut pushed = 0u8;
                for slot in shadows.iter_mut() {
                    if let Some(w) = slot.take() {
                        self.shadows.push(w);
                        pushed = pushed.saturating_add(1);
                    }
                }
                entry.shadows_off = off;
                entry.shadows_len = pushed;
            } else {
                // Fail closed: never cache a Zone-2 table if we cannot track & pin its shadows.
                return false;
            }
        } else {
            entry.shadows_off = 0;
            entry.shadows_len = 0;
        }
        let (off, len) = push_active_words_into(&mut self.words, cached_words, cached_len, sparse_mask);
        let has_non_inline_view = known_non_inline.unwrap_or_else(|| {
            self.words[off as usize..off as usize + usize::from(len)]
                .iter()
                .any(|w| {
                    w[0] == crate::descriptor::VIEW_TAG && {
                        let kind = w[2] >> crate::descriptor::KIND_SHIFT;
                        kind != crate::descriptor::CONSTANT && kind != crate::descriptor::PLACED
                    }
                })
        });
        entry.words_off = off;
        entry.words_len = len;
        entry.has_non_inline_view = has_non_inline_view;
        entry.slot_gen = self.slab_gens[sidx];
        let old = self.entries.insert(key, entry);
        if let Some(old) = old {
            self.account_removed_entry(old);
        }
        if let Some(slot) = self.slabs.get_mut(sidx).and_then(Option::as_mut) {
            slot.entry_count = slot.entry_count.saturating_add(1);
            slot.words_count = slot.words_count.saturating_add(u32::from(len));
            slot.shadows_count = slot.shadows_count.saturating_add(u32::from(entry.shadows_len));
        }
        self.live_entries += 1;
        true
    }
}

impl Drop for FrameTableCache {
    fn drop(&mut self) {
        self.retire_all(0);
    }
}

const SHARED_FT_SHARDS: usize = 64;
const SHARED_FT_MAX_ENTRIES_PER_SHARD: usize = 1024;
const SHARED_FT_MAX_WORDS_PER_SHARD: usize = 16_384;
const SHARED_FT_MAX_SHADOWS_PER_SHARD: usize = 4_096;

struct SharedFrameEntry {
    entry: FrameTableEntry,
    slab: std::sync::Weak<crate::descriptor::host::Zone2Slab>,
    lv_clear_gen: u64,
    last_hit_frame: u64,
}

/// 64-shard cross-worker L2.5 descriptor table cache holding ONLY `Weak<Zone2Slab>`
/// references so owning workers retain 100% control over Zone-2 slab lifetimes and
/// dynamic-slot reclamation while eliminating 4-worker TLS duplication & misses.
struct SharedFrameShard {
    host_id: u64,
    heap_slab_gen: u64,
    drain_epochs: (u64, u64),
    entries: std::collections::HashMap<
        FrameTableKey,
        SharedFrameEntry,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    words: Vec<[u32; 3]>,
    shadows: Vec<std::sync::Weak<crate::shadow::Shadow>>,
    #[cfg(test)]
    prune_count: u64,
}

impl SharedFrameShard {
    fn new() -> Self {
        Self {
            host_id: 0,
            heap_slab_gen: 0,
            drain_epochs: (0, 0),
            entries: std::collections::HashMap::default(),
            words: Vec::new(),
            shadows: Vec::new(),
            #[cfg(test)]
            prune_count: 0,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.words.clear();
        self.shadows.clear();
    }

    /// Prunes dead/retired entries and, if live occupancy still exceeds 50% of
    /// any shard limit, evicts the coldest entries by `last_hit_frame` until
    /// every limit is `<= 50%`, guaranteeing strictly amortized O(1) maintenance.
    fn prune_and_compact(&mut self, cur_lv_any_clear: u64) {
        #[cfg(test)]
        {
            self.prune_count += 1;
        }
        self.entries.retain(|_, se| {
            if se.entry.uses_list_views && se.lv_clear_gen != cur_lv_any_clear {
                return false;
            }
            se.slab.upgrade().is_some_and(|s| !s.is_retired())
        });
        let target_entries = SHARED_FT_MAX_ENTRIES_PER_SHARD / 2;
        let target_words = SHARED_FT_MAX_WORDS_PER_SHARD / 2;
        let target_shadows = SHARED_FT_MAX_SHADOWS_PER_SHARD / 2;
        loop {
            let mut live_words = 0usize;
            let mut live_shadows = 0usize;
            let mut min_f = u64::MAX;
            let mut max_f = 0u64;
            for se in self.entries.values() {
                live_words += usize::from(se.entry.words_len);
                live_shadows += usize::from(se.entry.shadows_len);
                min_f = min_f.min(se.last_hit_frame);
                max_f = max_f.max(se.last_hit_frame);
            }
            if self.entries.len() <= target_entries
                && live_words <= target_words
                && live_shadows <= target_shadows
            {
                break;
            }
            let before = self.entries.len();
            if max_f > min_f {
                let cutoff = min_f + (max_f - min_f) / 2;
                self.entries.retain(|_, se| se.last_hit_frame > cutoff);
            }
            if self.entries.len() == before {
                let mut keep = false;
                self.entries.retain(|_, _| {
                    keep = !keep;
                    keep
                });
            }
        }
        if self.entries.is_empty() {
            self.words.clear();
            self.shadows.clear();
            return;
        }
        let old_words = std::mem::take(&mut self.words);
        let mut old_shadows = std::mem::take(&mut self.shadows);
        let mut new_words = Vec::with_capacity(old_words.len().min(SHARED_FT_MAX_WORDS_PER_SHARD));
        let mut new_shadows = Vec::with_capacity(old_shadows.len().min(SHARED_FT_MAX_SHADOWS_PER_SHARD));
        for se in self.entries.values_mut() {
            let ws = se.entry.words_off as usize;
            let we = ws.saturating_add(usize::from(se.entry.words_len));
            if let Some(slice) = old_words.get(ws..we) {
                se.entry.words_off = new_words.len() as u32;
                new_words.extend_from_slice(slice);
            } else {
                se.entry.words_off = 0;
                se.entry.words_len = 0;
            }
            if se.entry.shadows_len > 0 {
                let ss = se.entry.shadows_off as usize;
                let se_end = ss.saturating_add(usize::from(se.entry.shadows_len));
                if se_end <= old_shadows.len() {
                    se.entry.shadows_off = new_shadows.len() as u32;
                    for slot in &mut old_shadows[ss..se_end] {
                        new_shadows.push(std::mem::take(slot));
                    }
                } else {
                    se.entry.shadows_off = 0;
                    se.entry.shadows_len = 0;
                    se.entry.strict_sg = true;
                }
            } else {
                se.entry.shadows_off = 0;
            }
        }
        self.words = new_words;
        self.shadows = new_shadows;
    }

    /// Read-only fast path for [`shared_frame_table_lookup`]: resolves misses and
    /// steady-state same-frame hits under a shared `RwLock` read guard without
    /// acquiring an exclusive lock or performing a second HashMap lookup.
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    fn lookup_read_only(
        &self,
        key: &FrameTableKey,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        cur_lv_any_clear: u64,
        cur_fg: u64,
        cur_sg: u64,
        low_free: bool,
        tex_epoch_now: impl FnOnce() -> u64,
    ) -> SharedReadOutcome {
        let mut pins = PinnedTableShadows::new();
        self.lookup_read_only_with_pins(
            key,
            cached_words,
            cached_len,
            sparse_mask,
            cur_frame,
            host_id,
            heap_slab_gen,
            drain_epochs,
            cur_lv_any_clear,
            cur_fg,
            cur_sg,
            low_free,
            tex_epoch_now,
            &mut pins,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_read_only_with_pins(
        &self,
        key: &FrameTableKey,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        cur_lv_any_clear: u64,
        cur_fg: u64,
        cur_sg: u64,
        low_free: bool,
        tex_epoch_now: impl FnOnce() -> u64,
        pins: &mut PinnedTableShadows,
    ) -> SharedReadOutcome {
        pins.clear();
        if low_free
            || self.host_id != host_id
            || self.heap_slab_gen != heap_slab_gen
            || self.drain_epochs != drain_epochs
        {
            return if self.entries.is_empty() && self.host_id == host_id && self.heap_slab_gen == heap_slab_gen && self.drain_epochs == drain_epochs {
                SharedReadOutcome::Miss
            } else {
                SharedReadOutcome::NeedWrite
            };
        }
        let Some(se) = self.entries.get(key) else {
            return SharedReadOutcome::Miss;
        };
        if se.last_hit_frame < cur_frame
            || se.entry.checked_sg != cur_sg
            || (se.entry.has_non_inline_view && se.entry.checked_fg != cur_fg)
        {
            return SharedReadOutcome::NeedWrite;
        }
        let Some(slab) = se.slab.upgrade() else {
            return SharedReadOutcome::NeedWrite;
        };
        if slab.is_retired()
            || slab.slab_gen() != se.entry.slab_gen
            || slab.host_id() != key.host_id
            || (se.entry.uses_list_views && se.lv_clear_gen != cur_lv_any_clear)
            || (se.entry.tex_mask != 0 && se.entry.tex_epoch != tex_epoch_now())
        {
            return SharedReadOutcome::NeedWrite;
        }
        let start = se.entry.words_off as usize;
        let end = start.saturating_add(usize::from(se.entry.words_len));
        let Some(slice) = self.words.get(start..end) else {
            return SharedReadOutcome::Miss;
        };
        if !words_match_slice(slice, cached_words, cached_len, sparse_mask) {
            return SharedReadOutcome::Miss;
        }
        if se.entry.shadows_len > 0 {
            let s_start = se.entry.shadows_off as usize;
            let s_end = s_start.saturating_add(usize::from(se.entry.shadows_len));
            let Some(s_slice) = self.shadows.get(s_start..s_end) else {
                return SharedReadOutcome::NeedWrite;
            };
            for w in s_slice {
                let Some(s) = w.upgrade() else {
                    pins.clear();
                    return SharedReadOutcome::NeedWrite;
                };
                if s.is_removed() || !pins.push(s) {
                    pins.clear();
                    return SharedReadOutcome::NeedWrite;
                }
            }
        }
        SharedReadOutcome::Hit(se.entry, slab)
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    fn lookup(
        &mut self,
        key: &FrameTableKey,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        cur_lv_any_clear: u64,
        cur_fg: u64,
        cur_sg: u64,
        low_free: bool,
        tex_epoch_now: impl FnOnce() -> u64,
        is_live: impl Fn(u32, u32) -> bool,
        sg_evicted: &mut bool,
    ) -> Option<(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
        let mut pins = PinnedTableShadows::new();
        self.lookup_with_pins(
            key,
            cached_words,
            cached_len,
            sparse_mask,
            cur_frame,
            host_id,
            heap_slab_gen,
            drain_epochs,
            cur_lv_any_clear,
            cur_fg,
            cur_sg,
            low_free,
            tex_epoch_now,
            is_live,
            sg_evicted,
            &mut pins,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_with_pins(
        &mut self,
        key: &FrameTableKey,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        cur_lv_any_clear: u64,
        cur_fg: u64,
        cur_sg: u64,
        low_free: bool,
        tex_epoch_now: impl FnOnce() -> u64,
        is_live: impl Fn(u32, u32) -> bool,
        sg_evicted: &mut bool,
        pins: &mut PinnedTableShadows,
    ) -> Option<(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
        pins.clear();
        if low_free
            || self.host_id != host_id
            || self.heap_slab_gen != heap_slab_gen
            || self.drain_epochs != drain_epochs
        {
            if !self.entries.is_empty() {
                self.clear();
            }
            self.host_id = host_id;
            self.heap_slab_gen = heap_slab_gen;
            self.drain_epochs = drain_epochs;
            return None;
        }
        let (mut entry, slab, lv_clear_gen) = {
            let se = self.entries.get(key)?;
            let Some(slab) = se.slab.upgrade() else {
                self.entries.remove(key);
                return None;
            };
            (se.entry, slab, se.lv_clear_gen)
        };
        if slab.is_retired()
            || slab.slab_gen() != entry.slab_gen
            || slab.host_id() != key.host_id
        {
            self.entries.remove(key);
            return None;
        }
        if entry.uses_list_views && lv_clear_gen != cur_lv_any_clear {
            self.entries.remove(key);
            return None;
        }
        if entry.tex_mask != 0 && entry.tex_epoch != tex_epoch_now() {
            self.entries.remove(key);
            return None;
        }
        let start = entry.words_off as usize;
        let end = start.saturating_add(usize::from(entry.words_len));
        let slice = self.words.get(start..end)?;
        if !words_match_slice(slice, cached_words, cached_len, sparse_mask) {
            return None;
        }
        let mut updated = false;
        if entry.checked_sg != cur_sg {
            if entry.strict_sg {
                self.entries.remove(key);
                *sg_evicted = true;
                return None;
            }
            entry.checked_sg = cur_sg;
            updated = true;
        }
        if entry.shadows_len > 0 {
            let s_start = entry.shadows_off as usize;
            let s_end = s_start.saturating_add(usize::from(entry.shadows_len));
            let Some(s_slice) = self.shadows.get(s_start..s_end) else {
                self.entries.remove(key);
                *sg_evicted = true;
                return None;
            };
            for w in s_slice {
                let Some(s) = w.upgrade() else {
                    pins.clear();
                    self.entries.remove(key);
                    *sg_evicted = true;
                    return None;
                };
                if s.is_removed() || !pins.push(s) {
                    pins.clear();
                    self.entries.remove(key);
                    *sg_evicted = true;
                    return None;
                }
            }
        }
        if entry.has_non_inline_view && entry.checked_fg != cur_fg {
            let all_live = slice.iter().all(|w| {
                if w[0] != crate::descriptor::VIEW_TAG {
                    return true;
                }
                let kind = w[2] >> crate::descriptor::KIND_SHIFT;
                if kind == crate::descriptor::CONSTANT || kind == crate::descriptor::PLACED {
                    return true;
                }
                is_live(w[1], w[2])
            });
            if !all_live {
                pins.clear();
                self.entries.remove(key);
                return None;
            }
            entry.checked_fg = cur_fg;
            updated = true;
        }
        slab.touch_frame(cur_frame);
        if let Some(stored) = self.entries.get_mut(key) {
            if cur_frame > stored.last_hit_frame {
                stored.last_hit_frame = cur_frame;
            }
            if updated {
                stored.entry.checked_fg = entry.checked_fg;
                stored.entry.checked_sg = entry.checked_sg;
            }
        }
        Some((entry, slab))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        key: FrameTableKey,
        entry: FrameTableEntry,
        slab: &std::sync::Arc<crate::descriptor::host::Zone2Slab>,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        shadows: &[Option<std::sync::Weak<crate::shadow::Shadow>>],
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        lv_clear_gen: u64,
    ) -> bool {
        self.insert_with_flag(
            key,
            entry,
            slab,
            cached_words,
            cached_len,
            sparse_mask,
            shadows,
            cur_frame,
            host_id,
            heap_slab_gen,
            drain_epochs,
            lv_clear_gen,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_with_flag(
        &mut self,
        key: FrameTableKey,
        mut entry: FrameTableEntry,
        slab: &std::sync::Arc<crate::descriptor::host::Zone2Slab>,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        shadows: &[Option<std::sync::Weak<crate::shadow::Shadow>>],
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        lv_clear_gen: u64,
        known_non_inline: Option<bool>,
    ) -> bool {
        if slab.is_retired() || slab.slab_gen() != entry.slab_gen || slab.host_id() != key.host_id {
            return false;
        }
        if self.host_id != host_id
            || self.heap_slab_gen != heap_slab_gen
            || self.drain_epochs != drain_epochs
        {
            self.clear();
            self.host_id = host_id;
            self.heap_slab_gen = heap_slab_gen;
            self.drain_epochs = drain_epochs;
        }
        let needed = if sparse_mask == 0 {
            cached_len
        } else {
            (sparse_mask.count_ones() as usize).min(cached_len)
        };
        let shadow_need = if !entry.strict_sg {
            shadows.iter().filter(|w| w.is_some()).count()
        } else {
            0
        };
        if self.entries.contains_key(&key) {
            self.entries.remove(&key);
        }
        if self.entries.len() >= SHARED_FT_MAX_ENTRIES_PER_SHARD
            || self.words.len().saturating_add(needed) > SHARED_FT_MAX_WORDS_PER_SHARD
            || self.shadows.len().saturating_add(shadow_need) > SHARED_FT_MAX_SHADOWS_PER_SHARD
        {
            self.prune_and_compact(lv_clear_gen);
            if self.entries.len() >= SHARED_FT_MAX_ENTRIES_PER_SHARD
                || self.words.len().saturating_add(needed) > SHARED_FT_MAX_WORDS_PER_SHARD
            {
                return false;
            }
        }
        if shadow_need > 0 {
            if self.shadows.len().saturating_add(shadow_need) <= SHARED_FT_MAX_SHADOWS_PER_SHARD
                && let Ok(off) = u32::try_from(self.shadows.len())
            {
                let mut pushed = 0u8;
                for w in shadows.iter().flatten() {
                    self.shadows.push(std::sync::Weak::clone(w));
                    pushed = pushed.saturating_add(1);
                }
                entry.shadows_off = off;
                entry.shadows_len = pushed;
            } else {
                // Fail closed: never cache a shared Zone-2 table if its shadows do not fit.
                return false;
            }
        } else {
            entry.shadows_off = 0;
            entry.shadows_len = 0;
        }
        let (off, len) = push_active_words_into(&mut self.words, cached_words, cached_len, sparse_mask);
        let has_non_inline_view = known_non_inline.unwrap_or_else(|| {
            self.words[off as usize..off as usize + usize::from(len)]
                .iter()
                .any(|w| {
                    w[0] == crate::descriptor::VIEW_TAG && {
                        let kind = w[2] >> crate::descriptor::KIND_SHIFT;
                        kind != crate::descriptor::CONSTANT && kind != crate::descriptor::PLACED
                    }
                })
        });
        entry.words_off = off;
        entry.words_len = len;
        entry.has_non_inline_view = has_non_inline_view;
        self.entries.insert(
            key,
            SharedFrameEntry {
                entry,
                slab: std::sync::Arc::downgrade(slab),
                lv_clear_gen,
                last_hit_frame: cur_frame,
            },
        );
        true
    }
}

enum SharedReadOutcome {
    Miss,
    Hit(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>),
    NeedWrite,
}

static SHARED_FRAME_TABLE_CACHE: std::sync::LazyLock<[std::sync::RwLock<SharedFrameShard>; SHARED_FT_SHARDS]> =
    std::sync::LazyLock::new(|| std::array::from_fn(|_| std::sync::RwLock::new(SharedFrameShard::new())));

#[inline]
fn shared_frame_shard_idx(key: &FrameTableKey) -> usize {
    (key.words_hash as usize) & (SHARED_FT_SHARDS - 1)
}

#[allow(clippy::too_many_arguments)]
fn shared_frame_table_lookup(
    key: &FrameTableKey,
    cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
    cached_len: usize,
    sparse_mask: u64,
    cur_frame: u64,
    host_id: u64,
    heap_slab_gen: u64,
    drain_epochs: (u64, u64),
    cur_lv_any_clear: u64,
    cur_fg: u64,
    cur_sg: u64,
    low_free: bool,
    tex_epoch_now: impl Fn() -> u64,
    is_live: impl Fn(u32, u32) -> bool,
    sg_evicted: &mut bool,
    pins: &mut PinnedTableShadows,
) -> Option<(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
    let lock = &SHARED_FRAME_TABLE_CACHE[shared_frame_shard_idx(key)];
    {
        let shard = lock.read().unwrap_or_else(|e| e.into_inner());
        match shard.lookup_read_only_with_pins(
            key,
            cached_words,
            cached_len,
            sparse_mask,
            cur_frame,
            host_id,
            heap_slab_gen,
            drain_epochs,
            cur_lv_any_clear,
            cur_fg,
            cur_sg,
            low_free,
            &tex_epoch_now,
            pins,
        ) {
            SharedReadOutcome::Miss => return None,
            SharedReadOutcome::Hit(entry, slab) => return Some((entry, slab)),
            SharedReadOutcome::NeedWrite => {}
        }
    }
    let mut shard = lock.write().unwrap_or_else(|e| e.into_inner());
    shard.lookup_with_pins(
        key,
        cached_words,
        cached_len,
        sparse_mask,
        cur_frame,
        host_id,
        heap_slab_gen,
        drain_epochs,
        cur_lv_any_clear,
        cur_fg,
        cur_sg,
        low_free,
        tex_epoch_now,
        is_live,
        sg_evicted,
        pins,
    )
}

#[allow(clippy::too_many_arguments)]
fn shared_frame_table_insert(
    key: FrameTableKey,
    entry: FrameTableEntry,
    slab: &std::sync::Arc<crate::descriptor::host::Zone2Slab>,
    cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
    cached_len: usize,
    sparse_mask: u64,
    shadows: &[Option<std::sync::Weak<crate::shadow::Shadow>>],
    cur_frame: u64,
    host_id: u64,
    heap_slab_gen: u64,
    drain_epochs: (u64, u64),
    lv_clear_gen: u64,
    known_non_inline: Option<bool>,
) {
    let mut shard = SHARED_FRAME_TABLE_CACHE[shared_frame_shard_idx(&key)]
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let _ = shard.insert_with_flag(
        key,
        entry,
        slab,
        cached_words,
        cached_len,
        sparse_mask,
        shadows,
        cur_frame,
        host_id,
        heap_slab_gen,
        drain_epochs,
        lv_clear_gen,
        known_non_inline,
    );
}

#[inline]
fn shared_frame_table_remove(key: &FrameTableKey) {
    let mut shard = SHARED_FRAME_TABLE_CACHE[shared_frame_shard_idx(key)]
        .write()
        .unwrap_or_else(|e| e.into_inner());
    shard.entries.remove(key);
}

const SHARED_HIT_MIRROR_SLOTS: usize = 256;

struct SharedHitMirrorSlot {
    key: FrameTableKey,
    entry: FrameTableEntry,
    slab: Option<std::sync::Arc<crate::descriptor::host::Zone2Slab>>,
    words: Vec<[u32; 3]>,
    shadows: [Option<std::sync::Weak<crate::shadow::Shadow>>; crate::descriptor::host::MAX_TABLE_SHADOWS],
    shadows_len: u8,
    frame: u64,
    host_id: u64,
    heap_slab_gen: u64,
    drain_epochs: (u64, u64),
    lv_clear_gen: u64,
}

impl SharedHitMirrorSlot {
    fn empty() -> Self {
        Self {
            key: FrameTableKey::default(),
            entry: FrameTableEntry {
                first: 0,
                words_off: 0,
                words_len: 0,
                slab_idx: 0,
                slot_gen: 0,
                slab_gen: 0,
                checked_fg: 0,
                checked_sg: 0,
                shadows_off: 0,
                shadows_len: 0,
                tex_epoch: 0,
                tex_mask: 0,
                in_place_cbv_mask: 0,
                shadow_cbv_mask: 0,
                table_va: 0,
                uses_primary_in_place: false,
                primary_cbv_slot: u8::MAX,
                has_non_inline_view: false,
                strict_sg: false,
                uses_list_views: false,
                has_rtas: false,
            },
            slab: None,
            words: Vec::new(),
            shadows: [const { None }; crate::descriptor::host::MAX_TABLE_SHADOWS],
            shadows_len: 0,
            frame: 0,
            host_id: 0,
            heap_slab_gen: 0,
            drain_epochs: (0, 0),
            lv_clear_gen: 0,
        }
    }

    #[inline]
    fn invalidate(&mut self) {
        self.slab = None;
        self.words.clear();
        for s in &mut self.shadows[..usize::from(self.shadows_len)] {
            *s = None;
        }
        self.shadows_len = 0;
    }
}

struct SharedHitMirror {
    frame: u64,
    host_id: u64,
    heap_slab_gen: u64,
    drain_epochs: (u64, u64),
    slots: Box<[SharedHitMirrorSlot; SHARED_HIT_MIRROR_SLOTS]>,
}

impl SharedHitMirror {
    fn new() -> Self {
        Self {
            frame: 0,
            host_id: 0,
            heap_slab_gen: 0,
            drain_epochs: (0, 0),
            slots: (0..SHARED_HIT_MIRROR_SLOTS)
                .map(|_| SharedHitMirrorSlot::empty())
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .ok()
                .unwrap(),
        }
    }

    #[inline]
    fn slot_idx(key: &FrameTableKey) -> usize {
        (key.words_hash as usize) & (SHARED_HIT_MIRROR_SLOTS - 1)
    }

    fn clear(&mut self) {
        for s in self.slots.iter_mut() {
            if s.slab.is_some() {
                s.invalidate();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    fn lookup(
        &mut self,
        key: &FrameTableKey,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        cur_lv_any_clear: u64,
        cur_fg: u64,
        cur_sg: u64,
        tex_epoch_now: impl FnOnce() -> u64,
    ) -> Option<(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
        let mut pins = PinnedTableShadows::new();
        self.lookup_with_pins(
            key,
            cached_words,
            cached_len,
            sparse_mask,
            cur_frame,
            host_id,
            heap_slab_gen,
            drain_epochs,
            cur_lv_any_clear,
            cur_fg,
            cur_sg,
            tex_epoch_now,
            &mut pins,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_with_pins(
        &mut self,
        key: &FrameTableKey,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        cur_lv_any_clear: u64,
        cur_fg: u64,
        cur_sg: u64,
        tex_epoch_now: impl FnOnce() -> u64,
        pins: &mut PinnedTableShadows,
    ) -> Option<(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
        pins.clear();
        if self.frame != cur_frame
            || self.host_id != host_id
            || self.heap_slab_gen != heap_slab_gen
            || self.drain_epochs != drain_epochs
        {
            self.clear();
            self.frame = cur_frame;
            self.host_id = host_id;
            self.heap_slab_gen = heap_slab_gen;
            self.drain_epochs = drain_epochs;
            return None;
        }
        let idx = Self::slot_idx(key);
        let slot = &mut self.slots[idx];
        let slab = slot.slab.as_ref()?;
        if slot.key != *key {
            return None;
        }
        if slot.frame != cur_frame
            || slot.host_id != host_id
            || slot.heap_slab_gen != heap_slab_gen
            || slot.drain_epochs != drain_epochs
            || slot.entry.checked_sg != cur_sg
            || (slot.entry.has_non_inline_view && slot.entry.checked_fg != cur_fg)
            || slab.is_retired()
            || slab.slab_gen() != slot.entry.slab_gen
            || slab.host_id() != key.host_id
            || (slot.entry.uses_list_views && slot.lv_clear_gen != cur_lv_any_clear)
            || (slot.entry.tex_mask != 0 && slot.entry.tex_epoch != tex_epoch_now())
        {
            slot.invalidate();
            return None;
        }
        if !words_match_slice(&slot.words, cached_words, cached_len, sparse_mask) {
            return None;
        }
        for w in slot.shadows[..usize::from(slot.shadows_len)].iter() {
            let Some(s) = w.as_ref().and_then(std::sync::Weak::upgrade) else {
                pins.clear();
                slot.invalidate();
                return None;
            };
            if s.is_removed() || !pins.push(s) {
                pins.clear();
                slot.invalidate();
                return None;
            }
        }
        Some((slot.entry, slab.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    fn store(
        &mut self,
        key: FrameTableKey,
        entry: FrameTableEntry,
        slab: &std::sync::Arc<crate::descriptor::host::Zone2Slab>,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        lv_clear_gen: u64,
    ) {
        let pins = PinnedTableShadows::new();
        self.store_with_pins(
            key,
            entry,
            slab,
            cached_words,
            cached_len,
            sparse_mask,
            &pins,
            cur_frame,
            host_id,
            heap_slab_gen,
            drain_epochs,
            lv_clear_gen,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn store_with_pins(
        &mut self,
        key: FrameTableKey,
        entry: FrameTableEntry,
        slab: &std::sync::Arc<crate::descriptor::host::Zone2Slab>,
        cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
        cached_len: usize,
        sparse_mask: u64,
        pins: &PinnedTableShadows,
        cur_frame: u64,
        host_id: u64,
        heap_slab_gen: u64,
        drain_epochs: (u64, u64),
        lv_clear_gen: u64,
    ) {
        if self.frame != cur_frame
            || self.host_id != host_id
            || self.heap_slab_gen != heap_slab_gen
            || self.drain_epochs != drain_epochs
        {
            self.clear();
            self.frame = cur_frame;
            self.host_id = host_id;
            self.heap_slab_gen = heap_slab_gen;
            self.drain_epochs = drain_epochs;
        }
        let idx = Self::slot_idx(&key);
        let slot = &mut self.slots[idx];
        slot.words.clear();
        let _ = push_active_words_into(&mut slot.words, cached_words, cached_len, sparse_mask);
        for s in &mut slot.shadows[..usize::from(slot.shadows_len)] {
            *s = None;
        }
        let mut slen = 0usize;
        for s in pins.iter() {
            if slen < slot.shadows.len() {
                slot.shadows[slen] = Some(std::sync::Arc::downgrade(s));
                slen += 1;
            }
        }
        slot.shadows_len = slen as u8;
        slot.key = key;
        slot.entry = entry;
        slot.slab = Some(slab.clone());
        slot.frame = cur_frame;
        slot.host_id = host_id;
        slot.heap_slab_gen = heap_slab_gen;
        slot.drain_epochs = drain_epochs;
        slot.lv_clear_gen = lv_clear_gen;
    }

    fn remove(&mut self, key: &FrameTableKey) {
        let idx = Self::slot_idx(key);
        if self.slots[idx].slab.is_some() && self.slots[idx].key == *key {
            self.slots[idx].invalidate();
        }
    }
}

thread_local! {
    static FRAME_TABLE_CACHE: std::cell::RefCell<FrameTableCache> =
        std::cell::RefCell::new(FrameTableCache::new());
    static SHARED_FT_TLS_MIRROR: std::cell::RefCell<SharedHitMirror> =
        std::cell::RefCell::new(SharedHitMirror::new());
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn shared_hit_mirror_lookup(
    key: &FrameTableKey,
    cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
    cached_len: usize,
    sparse_mask: u64,
    cur_frame: u64,
    host_id: u64,
    heap_slab_gen: u64,
    drain_epochs: (u64, u64),
    cur_lv_any_clear: u64,
    cur_fg: u64,
    cur_sg: u64,
    tex_epoch_now: impl FnOnce() -> u64,
    pins: &mut PinnedTableShadows,
) -> Option<(FrameTableEntry, std::sync::Arc<crate::descriptor::host::Zone2Slab>)> {
    SHARED_FT_TLS_MIRROR.with(|cell| {
        cell.borrow_mut().lookup_with_pins(
            key,
            cached_words,
            cached_len,
            sparse_mask,
            cur_frame,
            host_id,
            heap_slab_gen,
            drain_epochs,
            cur_lv_any_clear,
            cur_fg,
            cur_sg,
            tex_epoch_now,
            pins,
        )
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn shared_hit_mirror_store(
    key: FrameTableKey,
    entry: FrameTableEntry,
    slab: &std::sync::Arc<crate::descriptor::host::Zone2Slab>,
    cached_words: &[std::mem::MaybeUninit<[u32; 3]>; 64],
    cached_len: usize,
    sparse_mask: u64,
    pins: &PinnedTableShadows,
    cur_frame: u64,
    host_id: u64,
    heap_slab_gen: u64,
    drain_epochs: (u64, u64),
    lv_clear_gen: u64,
) {
    SHARED_FT_TLS_MIRROR.with(|cell| {
        cell.borrow_mut().store_with_pins(
            key,
            entry,
            slab,
            cached_words,
            cached_len,
            sparse_mask,
            pins,
            cur_frame,
            host_id,
            heap_slab_gen,
            drain_epochs,
            lv_clear_gen,
        );
    });
}

#[inline]
fn shared_hit_mirror_remove(key: &FrameTableKey) {
    SHARED_FT_TLS_MIRROR.with(|cell| {
        if let Ok(mut m) = cell.try_borrow_mut() {
            m.remove(key);
        }
    });
}

#[inline]
fn clear_shared_hit_mirror() {
    SHARED_FT_TLS_MIRROR.with(|cell| {
        if let Ok(mut m) = cell.try_borrow_mut() {
            m.clear();
        }
    });
}

/// Flushes this worker thread's TLS [`FrameTableCache`] unconditionally.
pub(crate) fn flush_frame_table_cache_tls() {
    clear_shared_hit_mirror();
    let fence = crate::host::submissions().0;
    let retired = FRAME_TABLE_CACHE.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            cache.retire_all(fence)
        } else {
            0
        }
    });
    if retired > 0 {
        note_frame_table_cache_by(3, retired as u64);
        note_frame_table_cache_by(8, retired as u64);
    }
}

/// Conditionally flushes this thread's TLS [`FrameTableCache`] on worker park /
/// steal-end (`let_go_ephemeral_mru`): when `force` is true (global drain epoch
/// advanced or emergency/critical memory pressure), retires all slabs immediately;
/// otherwise retires ONLY slabs whose age exceeded the active frame window,
/// keeping warm slabs alive across non-conflicting steals.
pub(crate) fn flush_frame_table_cache_tls_if_needed(force: bool) {
    clear_shared_hit_mirror();
    if force {
        flush_frame_table_cache_tls();
        return;
    }
    let cur_frame = crate::frame::current();
    let retired = FRAME_TABLE_CACHE.with(|cell| {
        let Ok(mut cache) = cell.try_borrow_mut() else {
            return 0;
        };
        if cache.live_slabs == 0 {
            return 0;
        }
        let win = cache.last_frame_window;
        cache.retire_expired_slabs(cur_frame, win, || crate::host::submissions().0)
    });
    if retired > 0 {
        note_frame_table_cache_by(3, retired as u64);
        note_frame_table_cache_by(5, retired as u64);
    }
}

/// Whether per-worker TLS `FrameTableCache` + Stage-Union Mask is enabled
/// (`VICTORY_TABLE_CACHE`, on by default unless `"0"`).
#[inline]
pub(crate) fn table_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_CACHE").is_none_or(|v| v != "0"))
}

/// Whether O(1) uncacheable table fast bypass is enabled (`VICTORY_TABLE_CACHE_BYPASS`,
/// on by default unless `"0"`): skips `FrameTableCache` + `SHARED_FRAME_TABLE_CACHE`
/// hashing/locks/slab alloc/insert for deferred-CBV and per-draw changing ring-CBV tables.
#[inline]
fn table_cache_bypass_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_CACHE_BYPASS").is_none_or(|v| v != "0"))
}

/// Pure resolver for `USER_RTAS_SLOT` (`0x107`): maps `xbox_tlas_va` to the live
/// `HostHeap` RTAS bank slot (`base + rel`), or `0` when unmapped / `RtMode::Off`
/// so lifted DXIL 1.6 `RayQuery` shaders short-circuit on `tlas_slot != 0`.
#[inline]
fn resolve_rtas_slot_for_bind(
    title_va: u64,
    dxr_active: bool,
    heap_bank: impl FnOnce() -> Option<(u32, u32)>,
    lookup_slot: impl FnOnce(u64) -> u32,
) -> u32 {
    if !dxr_active || title_va == 0 {
        return 0;
    }
    let Some((base, len)) = heap_bank() else {
        return 0;
    };
    let rel = lookup_slot(title_va);
    if rel == 0 || rel >= len {
        0
    } else {
        base.saturating_add(rel)
    }
}

const TBL_FLAG_HAS_CONSTANT: u8 = 1 << 0;
const TBL_FLAG_HAS_RING_CBV: u8 = 1 << 1;
const TBL_FLAG_HAS_NON_INLINE: u8 = 1 << 2;

/// Extracts table-level cacheability and view-kind flags branchlessly from a
/// 12-byte descriptor record header already in registers (zero extra memory reads).
#[inline(always)]
fn record_word_flags(w: [u32; 3]) -> u8 {
    const _: () = assert!(crate::descriptor::CONSTANT != crate::descriptor::PLACED);
    let is_view = u8::from(w[0] == crate::descriptor::VIEW_TAG);
    let kind = w[2] >> crate::descriptor::KIND_SHIFT;
    let is_const = u8::from(kind == crate::descriptor::CONSTANT);
    let is_placed = u8::from(kind == crate::descriptor::PLACED);
    // In `constant_of`, bits `0..47` hold the address (`w[1]` = bits 0..32,
    // `w[2] & 0x7FFF` = bits 32..47). Addresses in `< 4 GiB` belong to the
    // title's 174 MiB per-frame dynamic constant ring.
    let is_ring = u8::from((w[2] & 0x7FFF) == 0 && w[1] != 0) & is_const;
    let is_non_inline = 1 ^ is_const ^ is_placed;
    let raw = (is_const * TBL_FLAG_HAS_CONSTANT)
        | (is_ring * TBL_FLAG_HAS_RING_CBV)
        | (is_non_inline * TBL_FLAG_HAS_NON_INLINE);
    raw & 0u8.wrapping_sub(is_view)
}

#[derive(Clone, Copy, Default)]
struct CacheabilitySlot {
    tag: u64,
    cooldown: u16,
    max_cooldown: u16,
    miss_streak: u8,
    deferred: bool,
}

/// Lock-free, atomic-free per-worker L1D tracker (4 KiB) that identifies shader
/// table groups carrying per-draw changing `<4 GiB` ring CBVs or deferred CBVs
/// so they bypass `FrameTableCache` + `SHARED_FRAME_TABLE_CACHE` in O(1) instead
/// of thrashing Zone-2 slabs and 64 shards.
struct TableCacheabilityTracker {
    slots: [CacheabilitySlot; 256],
}

impl TableCacheabilityTracker {
    const MISS_THRESHOLD: u8 = 6;
    const COOLDOWN_INITIAL: u16 = 32;
    const COOLDOWN_MID: u16 = 128;
    const COOLDOWN_MAX: u16 = 256;

    const fn new() -> Self {
        Self {
            slots: [CacheabilitySlot {
                tag: 0,
                cooldown: 0,
                max_cooldown: 0,
                miss_streak: 0,
                deferred: false,
            }; 256],
        }
    }

    #[inline(always)]
    fn slot_idx(tag: u64) -> usize {
        ((tag.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize
    }

    #[inline]
    fn should_bypass(
        &mut self,
        tag: u64,
        tbl_flags: u8,
        port_cbv_on: bool,
        port_cbv_in_place: bool,
    ) -> bool {
        // Instant deterministic bypass: inline CBV when Port 5 in-place is off
        // ALWAYS produces `has_deferred_cbv == true` and can never enter the cache.
        if (tbl_flags & TBL_FLAG_HAS_CONSTANT) != 0 && (!port_cbv_on || !port_cbv_in_place) {
            return true;
        }
        let slot = &mut self.slots[Self::slot_idx(tag)];
        if slot.tag == tag && slot.cooldown > 0 && ((tbl_flags & TBL_FLAG_HAS_RING_CBV) != 0 || slot.deferred) {
            slot.cooldown -= 1;
            return true;
        }
        false
    }

    #[inline]
    fn note_hit(&mut self, tag: u64) {
        let slot = &mut self.slots[Self::slot_idx(tag)];
        if slot.tag == tag {
            slot.miss_streak = 0;
            slot.cooldown = 0;
            slot.max_cooldown = 0;
            slot.deferred = false;
        }
    }

    #[inline]
    fn note_miss(&mut self, tag: u64, has_ring_cbv: bool, has_deferred_cbv: bool) {
        let slot = &mut self.slots[Self::slot_idx(tag)];
        if slot.tag != tag {
            *slot = CacheabilitySlot {
                tag,
                cooldown: 0,
                max_cooldown: 0,
                miss_streak: 0,
                deferred: false,
            };
        }
        if has_deferred_cbv {
            slot.miss_streak = Self::MISS_THRESHOLD;
            slot.cooldown = Self::COOLDOWN_MAX;
            slot.max_cooldown = Self::COOLDOWN_MAX;
            slot.deferred = true;
        } else if has_ring_cbv {
            slot.miss_streak = slot.miss_streak.saturating_add(1);
            if slot.miss_streak >= Self::MISS_THRESHOLD {
                let next_cd = if slot.max_cooldown == 0 {
                    Self::COOLDOWN_INITIAL
                } else if slot.max_cooldown < Self::COOLDOWN_MID {
                    Self::COOLDOWN_MID
                } else {
                    Self::COOLDOWN_MAX
                };
                slot.max_cooldown = next_cd;
                slot.cooldown = next_cd;
            }
        } else {
            slot.miss_streak = 0;
        }
    }
}

thread_local! {
    static TABLE_CACHEABILITY: std::cell::RefCell<TableCacheabilityTracker> =
        const { std::cell::RefCell::new(TableCacheabilityTracker::new()) };
}

/// Read-only dynamic descriptor table shared across command lists within one frame
/// (`VICTORY_SHARE_TABLES=1`). Owns its `[first, first + n)` dynamic range in
/// `HostHeap` (whose `kept` table keeps referenced D3D12 resources alive until drop).
struct SharedTable {
    heap_ptr: usize,
    first: u32,
    n: u32,
    slot_mask: u64,
    forget_gen: u64,
    shadow_gen: u64,
    tex_epoch: u64,
    tex_mask: u64,
    has_rtas: bool,
    words: Box<[[u32; 3]]>,
}

impl SharedTable {
    fn matches(&self, slot_mask: u64, words: &[[u32; 3]], forget_gen: u64, shadow_gen: u64, tex_epoch: u64) -> bool {
        self.slot_mask == slot_mask
            && self.forget_gen == forget_gen
            && self.shadow_gen == shadow_gen
            && self.tex_epoch == tex_epoch
            && self.words.as_ref() == words
            && forget_gen == crate::descriptor::forget_gen()
            && shadow_gen == crate::shadow::buffers_removed()
            && tex_epoch == crate::descriptor::host::texture_view_epoch()
    }
}

impl Drop for SharedTable {
    fn drop(&mut self) {
        crate::descriptor::release_dynamic_batch(&[(self.heap_ptr, self.first, self.n)]);
    }
}

type SharedKey = (usize, (u32, u64));
type SharedTables = std::collections::HashMap<SharedKey, std::sync::Weak<SharedTable>>;

fn shared_tables<T>(key: SharedKey, visit: impl FnOnce(&mut SharedTables) -> T) -> T {
    static SHARDS: [std::sync::Mutex<Option<(u64, SharedTables)>>; 16] =
        [const { std::sync::Mutex::new(None) }; 16];
    let frame = crate::frame::current();
    let mut shard = SHARDS[(key.1.1 as usize) % SHARDS.len()]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (old, tables) = shard.get_or_insert_with(Default::default);
    if *old != frame {
        tables.clear();
        *old = frame;
    }
    visit(tables)
}

fn share_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHARE_TABLES").is_some_and(|v| v == "1"))
}

fn sparse_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPARSE_TABLES").is_none_or(|v| v != "0"))
}

static SHARE_TABLE_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SPARSE_TABLE_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Diagnostic probe #4: `[same_va_hit, content_hit, miss, collision_or_skip]`.
static FRESH_DEDUP_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Per-worker TLS + cross-worker shared `FrameTableCache` stats:
/// `[tls_hit, tls_miss, tls_insert, slabs_retired, stage_union_hits, retire_frame, retire_sg, retire_lv, retire_other, shared_hits, bypassed]`.
static FRAME_TABLE_CACHE_STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

thread_local! {
    // [sparse, dense, done, skipped, pending_tables]
    static SPARSE_TABLE_TLS: std::cell::Cell<[u64; 5]> = const { std::cell::Cell::new([0; 5]) };
    // [same_va_hit, content_hit, miss, collision_or_skip, pending_ops]
    static FRESH_DEDUP_TLS: std::cell::Cell<[u64; 5]> = const { std::cell::Cell::new([0; 5]) };
    // [tls_hit, tls_miss, tls_insert, slabs_retired, stage_union_hits, retire_frame, retire_sg, retire_lv, retire_other, shared_hits, bypassed, pending_ops]
    static FRAME_TABLE_CACHE_TLS: std::cell::Cell<[u64; 12]> = const { std::cell::Cell::new([0; 12]) };
}

#[inline]
fn note_frame_table_cache(idx: usize) {
    note_frame_table_cache_by(idx, 1);
}

#[inline]
fn note_frame_table_cache_by(idx: usize, delta: u64) {
    FRAME_TABLE_CACHE_TLS.with(|cell| {
        let mut s = cell.get();
        s[idx] += delta;
        s[11] += 1;
        if s[11] >= 64 {
            for (i, &val) in s[..11].iter().enumerate() {
                if val != 0 {
                    FRAME_TABLE_CACHE_STATS[i].fetch_add(val, Ordering::Relaxed);
                }
            }
            s = [0; 12];
        }
        cell.set(s);
    });
}

#[inline]
fn note_fresh_dedup(idx: usize) {
    FRESH_DEDUP_TLS.with(|cell| {
        let mut s = cell.get();
        s[idx] += 1;
        s[4] += 1;
        if s[4] >= 64 {
            for (i, &val) in s[..4].iter().enumerate() {
                if val != 0 {
                    FRESH_DEDUP_STATS[i].fetch_add(val, Ordering::Relaxed);
                }
            }
            s = [0; 5];
        }
        cell.set(s);
    });
}

#[inline]
fn note_sparse_table(sparse: bool, done: u64, skipped: u64) {
    SPARSE_TABLE_TLS.with(|cell| {
        let mut s = cell.get();
        s[usize::from(!sparse)] += 1;
        s[2] += done;
        s[3] += skipped;
        s[4] += 1;
        if s[4] >= 64 {
            for (i, val) in s[..4].iter().enumerate() {
                if *val != 0 {
                    SPARSE_TABLE_STATS[i].fetch_add(*val, Ordering::Relaxed);
                }
            }
            s = [0; 5];
        }
        cell.set(s);
    });
}

pub(crate) fn share_tables_line(frames: f64) {
    let [same_va, content, miss, coll] =
        [0, 1, 2, 3].map(|i| FRESH_DEDUP_STATS[i].swap(0, Ordering::Relaxed));
    let buf_chg = crate::shadow::take_buffers_changed_delta();
    let [bg_calls, bg_glob, bg_tex, bg_buf, bg_other] = crate::list::thin::take_barrier_groups_hist();
    let [bp_skip, bp_sync, bp_glob] = crate::list::take_barrier_parse_stats();
    let [enh_skip, enh_cs, enh_gfx, enh_war, enh_all] = crate::list::take_barrier_enh_stats();
    let tot = same_va + content + miss + coll;
    if tot > 0 || bg_calls > 0 {
        let hit_pct = if tot > 0 { 100.0 * (same_va + content) as f64 / tot as f64 } else { 0.0 };
        tracing::info!(
            "probe[w21] per frame: fresh_tables same_va={:.0} content={:.0} miss={:.0} coll={:.0} ({hit_pct:.1}% hit); \
             BUFFERS_CHANGED={:.1}; barrier_groups={:.0} [global={:.0} tex={:.0} buf={:.0} other={:.0}] parse=[skip={:.0} sync={:.0} glob={:.0}] enh=[skip={:.0} cs={:.0} gfx={:.0} war={:.0} all={:.0}]",
            same_va as f64 / frames,
            content as f64 / frames,
            miss as f64 / frames,
            coll as f64 / frames,
            buf_chg as f64 / frames,
            bg_calls as f64 / frames,
            bg_glob as f64 / frames,
            bg_tex as f64 / frames,
            bg_buf as f64 / frames,
            bg_other as f64 / frames,
            bp_skip as f64 / frames,
            bp_sync as f64 / frames,
            bp_glob as f64 / frames,
            enh_skip as f64 / frames,
            enh_cs as f64 / frames,
            enh_gfx as f64 / frames,
            enh_war as f64 / frames,
            enh_all as f64 / frames,
        );
    }
    if table_cache_on() {
        let [tls_hit, tls_miss, tls_ins, tls_ret, su_hits, ret_fr, ret_sg, ret_lv, ret_oth, sh_hits, tls_byp] =
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|i| FRAME_TABLE_CACHE_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        let tls_tot = tls_hit + tls_miss;
        if tls_tot > 0.0 || su_hits > 0.0 || tls_byp > 0.0 {
            let pct = if tls_tot > 0.0 { 100.0 * tls_hit / tls_tot } else { 0.0 };
            tracing::info!(
                "tls frame table cache per frame (VICTORY_TABLE_CACHE=1): hit={tls_hit:.0} (shared={sh_hits:.0}) miss={tls_miss:.0} ({pct:.1}% hit), bypassed={tls_byp:.0}, inserted={tls_ins:.0}, slabs_retired={tls_ret:.1} [frame={ret_fr:.1} sg={ret_sg:.1} lv={ret_lv:.1} oth={ret_oth:.1}], stage_union_hits={su_hits:.0}"
            );
        }
    }
    if sparse_tables() {
        let [sparse, dense, done, skipped] =
            [0, 1, 2, 3].map(|i| SPARSE_TABLE_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        if sparse > 0.0 || dense > 0.0 {
            let total = done + skipped;
            let pct = if total > 0.0 { 100.0 * skipped / total } else { 0.0 };
            tracing::info!(
                "sparse descriptor tables per frame (VICTORY_SPARSE_TABLES=1): {sparse:.0} sparse, {dense:.0} dense; {done:.0} slots populated, {skipped:.0} unused slots skipped ({pct:.1}%)"
            );
        }
    }
    if !share_tables() {
        return;
    }
    let [hits, misses, published] =
        [0, 1, 2].map(|i| SHARE_TABLE_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "shared fresh descriptor tables per frame (VICTORY_SHARE_TABLES=1): {hits:.0} cross-list hits, {misses:.0} misses, {published:.0} published"
    );
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_sse42_fast() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    let yes = std::arch::is_x86_feature_detected!("sse4.2");
    STATE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
    yes
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fast() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    let yes = std::arch::is_x86_feature_detected!("avx2");
    STATE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
    yes
}

/// Reads and hashes `n` descriptor records starting at `table` (32B stride),
/// caching the first `n.min(64)` records into `cached_words` and simultaneously
/// accumulating `TBL_FLAG_*` cacheability/view-kind flags with zero extra memory
/// reads. Uses 4-lane unrolled hardware SSE4.2 `crc32` (2 records/iter) when available.
#[inline]
fn hash_table_records_with_flags(
    table: u64,
    n: u32,
    cached_words: &mut [std::mem::MaybeUninit<[u32; 3]>; 64],
) -> (u64, u8) {
    #[cfg(target_arch = "x86_64")]
    if has_sse42_fast() {
        // SAFETY: runtime check confirmed SSE4.2 support; `table..table+n*32`
        // is a live descriptor range in title memory.
        return unsafe { hash_table_records_sse42_with_flags(table, n, cached_words) };
    }
    let mut h = RecordHash::default();
    let mut flags = 0u8;
    for k in 0..n {
        let at = table + u64::from(k) * 32;
        // SAFETY: a descriptor slot in title memory.
        let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
        if (k as usize) < 64 {
            cached_words[k as usize].write(w);
        }
        flags |= record_word_flags(w);
        h.add(w);
    }
    (h.0, flags)
}

/// Branchless fused flag extraction directly from raw `(ab: u64, c: u32)`
/// descriptor header words in registers (zero `[u32; 3]` unpacking, fewer ALU ops).
#[inline(always)]
fn record_word_flags_raw(ab: u64, c: u32) -> u8 {
    const _: () = assert!(crate::descriptor::CONSTANT == 1);
    const _: () = assert!(crate::descriptor::PLACED == 2);
    const _: () = assert!(crate::descriptor::KIND_SHIFT == 30);
    const _: () = assert!(TBL_FLAG_HAS_CONSTANT == 1);
    const _: () = assert!(TBL_FLAG_HAS_RING_CBV == 2);
    const _: () = assert!(TBL_FLAG_HAS_NON_INLINE == 4);
    let view_mask = 0u8.wrapping_sub(u8::from((ab as u32) == crate::descriptor::VIEW_TAG));
    let is_const = u8::from((c >> 30) == 1);
    // `kind == CONSTANT` (1) AND `(c & 0x7FFF) == 0` in one masked compare:
    let is_ring = u8::from(((c & 0xC000_7FFF) == (1u32 << 30)) & ((ab >> 32) != 0));
    // `kind == 0 || kind == 3` iff bit 31 of `(c + (1 << 30))` is 0:
    let is_non_inline = u8::from(((c.wrapping_add(1u32 << 30)) & (1u32 << 31)) == 0);
    (is_const | (is_ring << 1) | (is_non_inline << 2)) & view_mask
}

/// Writes 12-byte descriptor header `(ab, c)` into `dst` with 2 stores (8B + 4B)
/// instead of unpacking into 3 separate `u32` stores.
#[inline(always)]
unsafe fn write_word_raw(dst: *mut [u32; 3], ab: u64, c: u32) {
    // SAFETY: caller guarantees `dst` is valid for 12-byte unaligned writes.
    unsafe {
        dst.cast::<u64>().write_unaligned(ab);
        dst.cast::<u8>().add(8).cast::<u32>().write_unaligned(c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn hash_table_records_sse42_with_flags(
    table: u64,
    n: u32,
    cached_words: &mut [std::mem::MaybeUninit<[u32; 3]>; 64],
) -> (u64, u8) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_crc32_u32, _mm_crc32_u64, _mm_prefetch};
    let mut h0 = 0x2d35_8dcc_aa6c_78a5u64;
    let mut h1 = 0x8bb8_4b93_962e_acc9u64;
    let mut h2 = 0x4b33_a62e_d433_d4a3u64;
    let mut h3 = 0x4d5a_2da5_1de1_aa47u64;
    let mut flags = 0u8;
    let cached_n = n.min(64) as usize;
    let base = table as *const u8;
    let dst_base = cached_words.as_mut_ptr().cast::<[u32; 3]>();
    let mut k = 0usize;
    // 4-record (2 cache lines = 128 B) unrolled loop with prefetching and
    // 4 independent CRC32 accumulators hiding 3-cycle CRC32 latency.
    while k + 3 < cached_n {
        // SAFETY: descriptor slots `k..k+4` in live title table memory.
        let p0 = unsafe { base.add(k * 32) };
        if k + 7 < cached_n {
            // SAFETY: prefetch is a non-faulting hint.
            unsafe { _mm_prefetch(p0.add(128).cast::<i8>(), _MM_HINT_T0) };
        }
        let ab0 = unsafe { p0.cast::<u64>().read_unaligned() };
        let c0 = unsafe { p0.add(8).cast::<u32>().read_unaligned() };
        let ab1 = unsafe { p0.add(32).cast::<u64>().read_unaligned() };
        let c1 = unsafe { p0.add(40).cast::<u32>().read_unaligned() };
        let ab2 = unsafe { p0.add(64).cast::<u64>().read_unaligned() };
        let c2 = unsafe { p0.add(72).cast::<u32>().read_unaligned() };
        let ab3 = unsafe { p0.add(96).cast::<u64>().read_unaligned() };
        let c3 = unsafe { p0.add(104).cast::<u32>().read_unaligned() };
        unsafe {
            write_word_raw(dst_base.add(k), ab0, c0);
            write_word_raw(dst_base.add(k + 1), ab1, c1);
            write_word_raw(dst_base.add(k + 2), ab2, c2);
            write_word_raw(dst_base.add(k + 3), ab3, c3);
        }
        flags |= record_word_flags_raw(ab0, c0)
            | record_word_flags_raw(ab1, c1)
            | record_word_flags_raw(ab2, c2)
            | record_word_flags_raw(ab3, c3);
        h0 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h0, ab0) as u32, c0));
        h1 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h1, ab1) as u32, c1));
        h2 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h2, ab2) as u32, c2));
        h3 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h3, ab3) as u32, c3));
        k += 4;
    }
    if k + 1 < cached_n {
        // SAFETY: descriptor slots `k..k+2` in live title table memory.
        let p0 = unsafe { base.add(k * 32) };
        let ab0 = unsafe { p0.cast::<u64>().read_unaligned() };
        let c0 = unsafe { p0.add(8).cast::<u32>().read_unaligned() };
        let ab1 = unsafe { p0.add(32).cast::<u64>().read_unaligned() };
        let c1 = unsafe { p0.add(40).cast::<u32>().read_unaligned() };
        unsafe {
            write_word_raw(dst_base.add(k), ab0, c0);
            write_word_raw(dst_base.add(k + 1), ab1, c1);
        }
        flags |= record_word_flags_raw(ab0, c0) | record_word_flags_raw(ab1, c1);
        h0 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h0, ab0) as u32, c0));
        h1 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h1, ab1) as u32, c1));
        k += 2;
    }
    if k < cached_n {
        // SAFETY: descriptor slot `k` in live title table memory.
        let p0 = unsafe { base.add(k * 32) };
        let ab0 = unsafe { p0.cast::<u64>().read_unaligned() };
        let c0 = unsafe { p0.add(8).cast::<u32>().read_unaligned() };
        unsafe { write_word_raw(dst_base.add(k), ab0, c0) };
        flags |= record_word_flags_raw(ab0, c0);
        h2 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h2, ab0) as u32, c0));
    }
    if n > 64 {
        let mut k = 64usize;
        let total = n as usize;
        while k + 3 < total {
            // SAFETY: descriptor slots `k..k+4` in live title table memory.
            let p0 = unsafe { base.add(k * 32) };
            let ab0 = unsafe { p0.cast::<u64>().read_unaligned() };
            let c0 = unsafe { p0.add(8).cast::<u32>().read_unaligned() };
            let ab1 = unsafe { p0.add(32).cast::<u64>().read_unaligned() };
            let c1 = unsafe { p0.add(40).cast::<u32>().read_unaligned() };
            let ab2 = unsafe { p0.add(64).cast::<u64>().read_unaligned() };
            let c2 = unsafe { p0.add(72).cast::<u32>().read_unaligned() };
            let ab3 = unsafe { p0.add(96).cast::<u64>().read_unaligned() };
            let c3 = unsafe { p0.add(104).cast::<u32>().read_unaligned() };
            flags |= record_word_flags_raw(ab0, c0)
                | record_word_flags_raw(ab1, c1)
                | record_word_flags_raw(ab2, c2)
                | record_word_flags_raw(ab3, c3);
            h0 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h0, ab0) as u32, c0));
            h1 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h1, ab1) as u32, c1));
            h2 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h2, ab2) as u32, c2));
            h3 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h3, ab3) as u32, c3));
            k += 4;
        }
        while k < total {
            // SAFETY: descriptor slot `k` in live title table memory.
            let p0 = unsafe { base.add(k * 32) };
            let ab0 = unsafe { p0.cast::<u64>().read_unaligned() };
            let c0 = unsafe { p0.add(8).cast::<u32>().read_unaligned() };
            flags |= record_word_flags_raw(ab0, c0);
            match k & 3 {
                0 => h0 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h0, ab0) as u32, c0)),
                1 => h1 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h1, ab0) as u32, c0)),
                2 => h2 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h2, ab0) as u32, c0)),
                _ => h3 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h3, ab0) as u32, c0)),
            }
            k += 1;
        }
    }
    // Fold `n` into `h3` so tables differing only in trailing zero slots hash apart.
    h3 = u64::from(_mm_crc32_u32(h3 as u32, n));
    let lo = (h0 ^ (h2 << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let hi = (h1 ^ (h3 << 32)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (lo ^ hi.rotate_left(31) ^ (lo >> 29), flags)
}

/// Reads and hashes only the bit-set descriptor slots in `mask` (`0..64`),
/// populating `cached_words[k]` for every set bit `k` and accumulating `TBL_FLAG_*`.
#[inline]
fn hash_table_records_masked_with_flags(
    table: u64,
    mask: u64,
    cached_words: &mut [std::mem::MaybeUninit<[u32; 3]>; 64],
) -> (u64, u8) {
    #[cfg(target_arch = "x86_64")]
    if has_sse42_fast() {
        // SAFETY: runtime verified SSE4.2; bit-set slots lie within live table range.
        return unsafe { hash_table_records_masked_sse42_with_flags(table, mask, cached_words) };
    }
    let mut h = RecordHash::default();
    let mut flags = 0u8;
    let mut m = mask;
    while m != 0 {
        let k = m.trailing_zeros();
        m &= m - 1;
        let at = table + u64::from(k) * 32;
        // SAFETY: a descriptor slot in title memory.
        let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
        cached_words[k as usize].write(w);
        flags |= record_word_flags(w);
        h.add(w);
    }
    (h.0, flags)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn hash_table_records_masked_sse42_with_flags(
    table: u64,
    mask: u64,
    cached_words: &mut [std::mem::MaybeUninit<[u32; 3]>; 64],
) -> (u64, u8) {
    use std::arch::x86_64::{_mm_crc32_u32, _mm_crc32_u64};
    let mut h0 = 0x2d35_8dcc_aa6c_78a5u64;
    let mut h1 = 0x8bb8_4b93_962e_acc9u64;
    let mut flags = 0u8;
    let base = table as *const u8;
    let dst_base = cached_words.as_mut_ptr().cast::<[u32; 3]>();
    let mut m = mask;
    while m != 0 {
        let k0 = m.trailing_zeros() as usize;
        m &= m - 1;
        // SAFETY: descriptor slot `k0` in live title table memory.
        let p0 = unsafe { base.add(k0 * 32) };
        let ab0 = unsafe { p0.cast::<u64>().read_unaligned() };
        let c0 = unsafe { p0.add(8).cast::<u32>().read_unaligned() };
        unsafe { write_word_raw(dst_base.add(k0), ab0, c0) };
        flags |= record_word_flags_raw(ab0, c0);
        h0 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h0, ab0) as u32, c0));
        if m != 0 {
            let k1 = m.trailing_zeros() as usize;
            m &= m - 1;
            // SAFETY: descriptor slot `k1` in live title table memory.
            let p1 = unsafe { base.add(k1 * 32) };
            let ab1 = unsafe { p1.cast::<u64>().read_unaligned() };
            let c1 = unsafe { p1.add(8).cast::<u32>().read_unaligned() };
            unsafe { write_word_raw(dst_base.add(k1), ab1, c1) };
            flags |= record_word_flags_raw(ab1, c1);
            h1 = u64::from(_mm_crc32_u32(_mm_crc32_u64(h1, ab1) as u32, c1));
        }
    }
    let lo = h0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let hi = (h1 ^ mask).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (lo ^ hi.rotate_left(31) ^ (lo >> 29), flags)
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

/// Fast-path [`readable`] using a pre-resolved [`ReadTargetRef`] cached on
/// `ListView` or `FreshTable`, skipping `placed_texture` locks and redundant
/// `shadow::find` lookups (zero `Arc<Shadow>` clone/drop atomics).
fn readable_target(list: &HostList, kind: ResourceType, target: crate::descriptor::host::ReadTargetRef<'_>) {
    let _p2_rd = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_READABLE);
    const UNORDERED_ACCESS: u32 = 0x8;
    match target {
        crate::descriptor::host::ReadTargetRef::None => {}
        crate::descriptor::host::ReadTargetRef::Buffer { shadow, address, len } => {
            shadow.refresh(list, address, len);
            if kind == ResourceType::Uav {
                if STORES.get() || !write_skip() {
                    #[cfg(feature = "diagnostics")]
                    crate::host::wide_write(address, len, 0);
                    shadow.gpu_writes(list, address, len);
                    note_write(address, len);
                    crate::port_cbv::mark_gpu_written(shadow.id());
                    GPU_WRITE_GEN.set(GPU_WRITE_GEN.get().wrapping_add(1));
                } else {
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                        crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                    }
                }
            }
        }
        crate::descriptor::host::ReadTargetRef::TextureSrv { resource, first_mip } => {
            if kind != ResourceType::Srv {
                return;
            }
            let aliased = crate::resource::alias_of(resource as This)
                .is_some_and(|source| crate::texture::alias(list, resource as This, source));
            if !aliased
                && let Some(t) = crate::resource::host_copy(resource as This)
                && t.flags() & 0x7 == 0
            {
                crate::texture::upload_from(list, resource as This, first_mip);
            }
            list.twin_use(resource as This, false, false);
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, resource as This, state);
        }
        crate::descriptor::host::ReadTargetRef::TextureUav { resource } => {
            if kind != ResourceType::Uav {
                return;
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(resource as This);
            list.texture_written(resource as This);
            let is_twin = list.twin_use(resource as This, true, true);
            note_uav_texture(resource as This, is_twin);
            if !is_twin {
                crate::list::ensure_state(list, resource as This, UNORDERED_ACCESS);
            }
        }
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    let _p2_rd = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_READABLE);
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                shadow.gpu_writes(list, address, len);
                note_write(address, len);
                crate::port_cbv::mark_gpu_written(shadow.id());
                GPU_WRITE_GEN.set(GPU_WRITE_GEN.get().wrapping_add(1));
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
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
            let is_twin = list.twin_use(*resource as This, true, true);
            note_uav_texture(*resource as This, is_twin);
            if !is_twin {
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

/// Fixed-function state, straight onto the host list without flushing held barriers.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.raw().RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.raw().RSSetScissorRects(rects) };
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
        && let Some(l1) = list.list.raw1()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The longest wait, in milliseconds, between two looks at a texture slot
/// whose memory is not there yet (`VICTORY_TEXTURE_LOOK_MS`; unset: 350 ms;
/// `0`: legacy pass-based `4000 / took` which often saturated to 256 frames /
/// 15-32 s and left streamed cutscene & open-world textures missing or gray).
fn look_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = match std::env::var("VICTORY_TEXTURE_LOOK_MS") {
            Ok(v) => match v.trim().parse::<u64>() {
                Ok(0) => return None,
                Ok(ms) => ms,
                Err(_) => 350,
            },
            Err(_) => 350,
        };
        tracing::info!(ms, "texture slots waiting for their memory are looked at at least this often (VICTORY_TEXTURE_LOOK_MS)");
        Some(ms)
    })
}

/// The milliseconds of a frame lately (a mean over the last frames), from
/// the pass's frame number and clock.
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
    use super::{next_texture_recheck, staging_budget_per_frame};

    #[test]
    fn only_previously_changed_textures_keep_the_final_recheck_interval() {
        for changed in [false, true] {
            assert_eq!(next_texture_recheck(0, changed), Some((1, 12)));
            assert_eq!(next_texture_recheck(1, changed), Some((2, 40)));
            assert_eq!(next_texture_recheck(2, changed), Some((3, 120)));
            assert_eq!(next_texture_recheck(3, changed), Some((4, 400)));
        }
        assert_eq!(next_texture_recheck(4, false), None);
        let (looks, wait) = next_texture_recheck(4, true).unwrap();
        assert_eq!((looks, wait), (4, 400));
        assert_eq!(next_texture_recheck(looks, true), Some((4, 400)));
    }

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

    #[test]
    fn spread_skip_condition_matches_part_modulo_semantics() {
        let part = 5u32;
        let round = super::HEAP_ROUND as u32;
        let in_part = 5u32 + 3 * round;
        let other = 6u32 + 3 * round;
        assert_eq!(in_part % round, part);
        assert_ne!(other % round, part);
    }

    #[test]
    fn root_sig_id_elides_clear_host_roots_and_preserves_asymmetric_consts() {
        let mut s = super::State::default();

        // First graphics root-sig bind (id=1) emits and populates cache.
        assert!(s.should_bind_root_sig(false, 1));
        assert!(!s.root_val_hit(false, 2, 2, 0x1000));
        assert!(s.root_val_hit(false, 2, 2, 0x1000));

        // Asymmetric root_consts_hit sequence: 4 -> 4(hit) -> 6(miss) -> 4 same(hit)
        // -> 4 diff(miss, preserves tail [5,6]) -> 6 updated prefix + old tail(hit) -> 6 diff tail(miss).
        assert!(!s.root_consts_hit(false, 0, &[1, 2, 3, 4]));
        assert!(s.root_consts_hit(false, 0, &[1, 2, 3, 4]));
        assert!(!s.root_consts_hit(false, 0, &[1, 2, 3, 4, 5, 6]));
        assert!(s.root_consts_hit(false, 0, &[1, 2, 3, 4]));
        assert!(!s.root_consts_hit(false, 0, &[9, 2, 3, 4]));
        assert!(s.root_consts_hit(false, 0, &[9, 2, 3, 4, 5, 6]));
        assert!(!s.root_consts_hit(false, 0, &[9, 2, 3, 4, 7, 8]));
        assert!(s.root_consts_hit(false, 0, &[9, 2, 3, 4, 7, 8]));

        // Switching to another PSO sharing the SAME interned root_id=1 must
        // elide SetGraphicsRootSignature and clear_host_roots, keeping hits live.
        assert!(!s.should_bind_root_sig(false, 1));
        assert!(s.root_val_hit(false, 2, 2, 0x1000));
        assert!(s.root_consts_hit(false, 0, &[9, 2, 3, 4, 7, 8]));

        // Bind a compute root signature (id=10) independently.
        assert!(s.should_bind_root_sig(true, 10));
        assert!(!s.root_val_hit(true, 1, 2, 0x2000));
        assert!(s.root_val_hit(true, 1, 2, 0x2000));

        // Switching graphics to a DIFFERENT root_id=2 clears graphics root cache
        // while leaving the compute side intact.
        assert!(s.should_bind_root_sig(false, 2));
        assert!(!s.root_val_hit(false, 2, 2, 0x1000));
        assert!(!s.root_consts_hit(false, 0, &[9, 2, 3, 4, 7, 8]));
        assert!(!s.should_bind_root_sig(true, 10));
        assert!(s.root_val_hit(true, 1, 2, 0x2000));

        // external_compute() invalidates both sides.
        s.external_compute();
        assert!(s.should_bind_root_sig(false, 2));
        assert!(s.should_bind_root_sig(true, 10));
    }

    #[test]
    fn fixed_function_dirty_bits_filter_and_invalidate_across_plane_pass() {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

        let mut s = super::State::default();
        let vp1 = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let vp2 = D3D12_VIEWPORT { Width: 1280.0, Height: 720.0, ..vp1 };
        let r1 = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };
        let r2 = RECT { left: 10, top: 10, right: 100, bottom: 100 };

        // Initial updates mark each respective dirty bit.
        s.update_topology(4);
        s.update_viewports(&[vp1]);
        s.update_scissors(&[r1]);
        s.update_blend_factor(Some(&[1.0, 0.5, 0.25, 1.0]));
        s.update_stencil_ref(0x3f);
        s.update_depth_bounds(0.1, 0.9);
        assert_eq!(
            s.ff_dirty,
            super::FF_TOPOLOGY
                | super::FF_VIEWPORTS
                | super::FF_SCISSORS
                | super::FF_BLEND
                | super::FF_STENCIL
                | super::FF_DEPTH_BOUNDS
        );

        // Simulate flushed host state.
        s.ff_dirty = 0;
        s.host_topology = Some(4);
        s.host_viewports = vec![vp1];
        s.host_viewports_set = true;
        s.host_scissors = vec![r1];
        s.host_scissors_set = true;
        s.host_blend = Some([1.0, 0.5, 0.25, 1.0]);
        s.host_stencil = Some(0x3f);
        s.host_depth_bounds = Some([0.1, 0.9]);
        s.targets_set = true;

        // Redundant re-sets leave ff_dirty == 0 (when VICTORY_BIND_CACHE != 0).
        s.update_topology(4);
        s.update_viewports(&[vp1]);
        s.update_scissors(&[r1]);
        s.update_blend_factor(Some(&[1.0, 0.5, 0.25, 1.0]));
        s.update_stencil_ref(0x3f);
        s.update_depth_bounds(0.1, 0.9);
        if super::bind_cache_on() {
            assert_eq!(s.ff_dirty, 0);
        }

        // Changing to a new value and reverting back before draw clears the dirty bit.
        s.update_viewports(&[vp2]);
        s.update_scissors(&[r2]);
        assert_ne!(s.ff_dirty & super::FF_VIEWPORTS, 0);
        assert_ne!(s.ff_dirty & super::FF_SCISSORS, 0);
        s.update_viewports(&[vp1]);
        s.update_scissors(&[r1]);
        if super::bind_cache_on() {
            assert_eq!(s.ff_dirty & (super::FF_VIEWPORTS | super::FF_SCISSORS), 0);
        }

        // Mid-list plane pass clobbers ONLY topology, targets, viewports, scissors
        // (leaving blend, stencil, depth_bounds clean and host-cached).
        s.invalidate_plane_pass_state();
        assert_eq!(
            s.ff_dirty,
            super::FF_TOPOLOGY | super::FF_TARGETS | super::FF_VIEWPORTS | super::FF_SCISSORS
        );
        assert_eq!(s.host_blend, Some([1.0, 0.5, 0.25, 1.0]));
        assert_eq!(s.host_stencil, Some(0x3f));
        assert_eq!(s.host_depth_bounds, Some([0.1, 0.9]));
    }

    #[test]
    fn vb_and_ib_equality_and_dirty_mask_filter_unchanged_slots() {
        let mut s = super::State::default();
        let v0 = super::VertexView { address: 0x1000, size: 256, stride: 16 };
        let v1 = super::VertexView { address: 0x2000, size: 512, stride: 32 };
        let v1_alt = super::VertexView { address: 0x3000, size: 512, stride: 32 };

        s.set_vertex_buffers(0, &[v0, v1]);
        assert_eq!(s.vb_dirty_mask, 0b11);
        s.vb_dirty_mask = 0;

        // Re-binding identical views leaves vb_dirty_mask == 0.
        s.set_vertex_buffers(0, &[v0, v1]);
        assert_eq!(s.vb_dirty_mask, 0);

        // Updating only slot 1 dirties only bit 1.
        s.set_vertex_buffers(0, &[v0, v1_alt]);
        assert_eq!(s.vb_dirty_mask, 0b10);
        s.vb_dirty_mask = 0;

        // Clearing an already-empty slot does nothing; clearing slot 0 dirties bit 0.
        s.clear_vertex_buffers(5, 2);
        assert_eq!(s.vb_dirty_mask, 0);
        s.clear_vertex_buffers(0, 1);
        assert_eq!(s.vb_dirty_mask, 0b01);

        // Index buffer equality check.
        let ib = super::IndexView { address: 0x4000, size: 1024, format: 57 };
        s.set_index_buffer(Some(&ib));
        assert!(s.ib_dirty);
        s.ib_dirty = false;
        s.set_index_buffer(Some(&ib));
        assert!(!s.ib_dirty);
        s.set_index_buffer(None);
        assert!(s.ib_dirty);
    }

    fn make_cached_words(words: &[[u32; 3]]) -> [std::mem::MaybeUninit<[u32; 3]>; 64] {
        let mut buf = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
        for (i, &w) in words.iter().take(64).enumerate() {
            buf[i].write(w);
        }
        buf
    }

    fn hash_words_slice(words: &[[u32; 3]], sparse_mask: u64) -> u64 {
        let mut h = super::RecordHash::default();
        if sparse_mask == 0 {
            for &w in words {
                h.add(w);
            }
        } else {
            let mut m = sparse_mask;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                if k < words.len() {
                    h.add(words[k]);
                }
            }
        }
        h.0
    }

    #[test]
    fn frame_table_cache_dedup_hit_rate_and_key_discrimination() {
        use super::{FrameTableCache, FrameTableEntry, FrameTableKey, mask_for_n};
        use crate::descriptor::host::Zone2Slab;

        let mut cache = FrameTableCache::new();
        let mut next_slab_base = 500_000u32;
        let mut next_slab_gen = 1u64;
        let host_id = 11u64;
        let raw_twins = 1u32 << 21;
        let port_cbv_mode = 4u8;
        let amd_direct = true;

        assert_eq!(
            cache.sync_epochs(1, 4, host_id, 0, 20, (0, 0, 0), false, || 1),
            (0, 0)
        );

        // Build 8 distinct 6-slot Zone-2 tables and replay them across 6 lists (48 lookups total):
        // first 8 miss & populate, next 40 hit -> 40/48 = 83.3% hit rate (>= 75%).
        let mut tables: Vec<([[u32; 3]; 6], u64)> = Vec::new();
        for tid in 0..8u32 {
            let mut recs = [[0u32; 3]; 6];
            for k in 0..6u32 {
                recs[k as usize] = [
                    crate::descriptor::VIEW_TAG,
                    tid * 16 + k + 1,
                    (crate::descriptor::CONSTANT << crate::descriptor::KIND_SHIFT) | (100 + tid),
                ];
            }
            let h = hash_words_slice(&recs, 0);
            tables.push((recs, h));
        }

        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut first_slots = [0u32; 8];
        for list_idx in 0..6u32 {
            for (tid, (recs, h)) in tables.iter().enumerate() {
                let cw = make_cached_words(recs);
                let key = FrameTableKey::new(
                    host_id,
                    raw_twins,
                    6,
                    port_cbv_mode,
                    amd_direct,
                    mask_for_n(6),
                    *h,
                );
                let mut sg_evicted = false;
                if let Some((entry, _slab)) =
                    cache.lookup(&key, &cw, 6, 0, 10, 20, || 1, |_, _| true, &mut sg_evicted)
                {
                    hits += 1;
                    assert_eq!(entry.first, first_slots[tid]);
                } else {
                    misses += 1;
                    let (first, slab_idx, slab_gen, _slab) = cache
                        .alloc_slots(6, |_| {
                            let base = next_slab_base;
                            next_slab_base += 512;
                            let slab_gen = next_slab_gen;
                            next_slab_gen += 1;
                            Some(Zone2Slab::new_for_test(host_id, base, 512, slab_gen, None))
                        })
                        .expect("alloc_slots");
                    first_slots[tid] = first;
                    let inserted = cache.insert(
                        key,
                        FrameTableEntry {
                            first,
                            words_off: 0,
                            words_len: 0,
                            slab_idx,
                            slot_gen: 0,
                            slab_gen,
                            checked_fg: 10,
                            checked_sg: 20,
                            shadows_off: 0,
                            shadows_len: 0,
                            tex_epoch: 0,
                            tex_mask: 0,
                            in_place_cbv_mask: 0,
                            shadow_cbv_mask: 0b1,
                            table_va: 0x1_0000_0000 + u64::from(list_idx) * 0x1000 + (tid as u64) * 0x100,
                            uses_primary_in_place: true,
                            primary_cbv_slot: 0,
                            has_non_inline_view: false,
                            strict_sg: false,
                            uses_list_views: false,
            has_rtas: false,
                        },
                        &cw,
                        6,
                        0,
                    );
                    assert!(inserted);
                }
            }
        }
        assert_eq!(misses, 8);
        assert_eq!(hits, 40);
        let hit_rate = hits as f64 / (hits + misses) as f64;
        assert!(hit_rate >= 0.75, "expected >=75% hit rate, got {:.1}%", hit_rate * 100.0);

        // Key discrimination: changing raw_twins, host_id, active_mask, port_cbv_mode,
        // or exact descriptor words (simulated hash collision) MUST miss.
        let (ref recs0, h0) = tables[0];
        let cw0 = make_cached_words(recs0);
        let mut sg_ev = false;
        let base_key = FrameTableKey::new(host_id, raw_twins, 6, port_cbv_mode, amd_direct, mask_for_n(6), h0);
        assert!(cache.lookup(&base_key, &cw0, 6, 0, 10, 20, || 1, |_, _| true, &mut sg_ev).is_some());

        let diff_twins = FrameTableKey::new(host_id, 0, 6, port_cbv_mode, amd_direct, mask_for_n(6), h0);
        assert!(cache.lookup(&diff_twins, &cw0, 6, 0, 10, 20, || 1, |_, _| true, &mut sg_ev).is_none());

        let diff_host = FrameTableKey::new(host_id + 1, raw_twins, 6, port_cbv_mode, amd_direct, mask_for_n(6), h0);
        assert!(cache.lookup(&diff_host, &cw0, 6, 0, 10, 20, || 1, |_, _| true, &mut sg_ev).is_none());

        let diff_mask = FrameTableKey::new(host_id, raw_twins, 6, port_cbv_mode, amd_direct, 0b01_1111, h0);
        assert!(cache.lookup(&diff_mask, &cw0, 6, 0, 10, 20, || 1, |_, _| true, &mut sg_ev).is_none());

        let diff_cbv_mode = FrameTableKey::new(host_id, raw_twins, 6, 0, amd_direct, mask_for_n(6), h0);
        assert!(cache.lookup(&diff_cbv_mode, &cw0, 6, 0, 10, 20, || 1, |_, _| true, &mut sg_ev).is_none());

        // Simulated hash collision: same key/hash, 1 word changed -> exact words_match rejects.
        let mut mutated = *recs0;
        mutated[3][2] ^= 1;
        let cw_mut = make_cached_words(&mutated);
        assert!(cache.lookup(&base_key, &cw_mut, 6, 0, 10, 20, || 1, |_, _| true, &mut sg_ev).is_none());
    }

    #[test]
    fn frame_table_cache_4_thread_concurrent_tls_isolation() {
        use super::{FRAME_TABLE_CACHE, FrameTableEntry, FrameTableKey, flush_frame_table_cache_tls, mask_for_n};
        use crate::descriptor::host::Zone2Slab;

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let released = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut handles = Vec::new();
        for tid in 0..4u64 {
            let b = barrier.clone();
            let rel = released.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                let host_id = 100 + tid;
                let base_offset = 10_000u32 + (tid as u32) * 4096;
                let mut pinned_in_flight = Vec::new();
                for frame in 1..=3u64 {
                    let recs = [
                        [crate::descriptor::VIEW_TAG, (tid as u32) * 100 + 1, frame as u32],
                        [crate::descriptor::VIEW_TAG, (tid as u32) * 100 + 2, frame as u32],
                        [crate::descriptor::VIEW_TAG, (tid as u32) * 100 + 3, frame as u32],
                        [crate::descriptor::VIEW_TAG, (tid as u32) * 100 + 4, frame as u32],
                    ];
                    let cw = make_cached_words(&recs);
                    let h = hash_words_slice(&recs, 0);
                    let key = FrameTableKey::new(host_id, 1 << 21, 4, 4, true, mask_for_n(4), h);
                    for pass in 0..16u32 {
                        let hit = FRAME_TABLE_CACHE.with(|cell| {
                            let mut cache = cell.borrow_mut();
                            cache.sync_epochs(frame, 1, host_id, 0, 1, (0, 0, 0), false, || frame);
                            let mut sg_ev = false;
                            if let Some((e, slab)) =
                                cache.lookup(&key, &cw, 4, 0, 1, 1, || 1, |_, _| true, &mut sg_ev)
                            {
                                assert_eq!(slab.host_id(), host_id);
                                assert!(e.first >= base_offset && e.first < base_offset + 4096);
                                true
                            } else {
                                let rel_cb = rel.clone();
                                let (first, slab_idx, slab_gen, slab) = cache
                                    .alloc_slots(4, |_| {
                                        Some(Zone2Slab::new_for_test(
                                            host_id,
                                            base_offset + (frame as u32 - 1) * 512,
                                            512,
                                            frame,
                                            Some(std::sync::Arc::new(move |_, _| {
                                                rel_cb.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                            })),
                                        ))
                                    })
                                    .expect("tls alloc_slots");
                                assert!(cache.insert(
                                    key,
                                    FrameTableEntry {
                                        first,
                                        words_off: 0,
                                        words_len: 0,
                                        slab_idx,
                                        slot_gen: 0,
                                        slab_gen,
                                        checked_fg: 1,
                                        checked_sg: 1,
                                        shadows_off: 0,
                                        shadows_len: 0,
                                        tex_epoch: 0,
                                        tex_mask: 0,
                                        in_place_cbv_mask: 0,
                                        shadow_cbv_mask: 0,
                                        table_va: 0x2000_0000 + u64::from(pass) * 128,
                                        uses_primary_in_place: true,
                                        primary_cbv_slot: 0,
                                        has_non_inline_view: false,
                                        strict_sg: false,
                                        uses_list_views: false,
            has_rtas: false,
                                    },
                                    &cw,
                                    4,
                                    0,
                                ));
                                pinned_in_flight.push(slab);
                                false
                            }
                        });
                        if pass == 0 {
                            assert!(!hit, "first access in frame {frame} on worker {tid} must miss");
                        } else {
                            assert!(hit, "repeat access {pass} in frame {frame} on worker {tid} must hit");
                        }
                    }
                }
                flush_frame_table_cache_tls();
                // While `pinned_in_flight` holds the 3 slabs, none of them can drop yet.
                assert_eq!(pinned_in_flight.len(), 3);
                for slab in &pinned_in_flight {
                    assert!(slab.is_retired());
                }
                drop(pinned_in_flight);
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
        assert_eq!(
            released.load(std::sync::atomic::Ordering::Acquire),
            12,
            "all 4 workers x 3 frames slabs must cleanly release after pinned lists finish"
        );
    }

    #[test]
    fn frame_table_cache_mid_frame_slab_reuse_and_epoch_invalidation() {
        use super::{FrameTableCache, FrameTableEntry, FrameTableKey, mask_for_n};
        use crate::descriptor::host::Zone2Slab;

        let released = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(u32, u32)>::new()));
        let mut cache = FrameTableCache::new();
        let host_id = 77u64;
        assert_eq!(
            cache.sync_epochs(5, 4, host_id, 1, 20, (1, 2, 3), false, || 100),
            (0, 0)
        );

        // Insert an inline-only CBV table and a non-inline Views::list texture table in the same slab.
        let inline_word = (crate::descriptor::CONSTANT << crate::descriptor::KIND_SHIFT) | 1;
        let recs_cbv = [
            [crate::descriptor::VIEW_TAG, 1, inline_word],
            [crate::descriptor::VIEW_TAG, 2, inline_word],
        ];
        let recs_tex = [
            [crate::descriptor::VIEW_TAG, 3, 1],
            [crate::descriptor::VIEW_TAG, 4, 1],
        ];
        let cw_cbv = make_cached_words(&recs_cbv);
        let cw_tex = make_cached_words(&recs_tex);
        let key_cbv = FrameTableKey::new(host_id, 1 << 21, 2, 4, true, mask_for_n(2), hash_words_slice(&recs_cbv, 0));
        let key_tex = FrameTableKey::new(host_id, 1 << 21, 2, 4, true, mask_for_n(2), hash_words_slice(&recs_tex, 0));

        let rel_cb = released.clone();
        let (f1, sidx1, sgen1, slab1) = cache
            .alloc_slots(2, |_| {
                Some(Zone2Slab::new_for_test(
                    host_id,
                    200_000,
                    512,
                    1,
                    Some(std::sync::Arc::new(move |b, l| {
                        rel_cb.lock().unwrap_or_else(|e| e.into_inner()).push((b, l));
                    })),
                ))
            })
            .unwrap();
        let (f2, sidx2, sgen2, _) = cache.alloc_slots(2, |_| None).unwrap();
        assert_eq!(sidx1, sidx2);
        assert_eq!(f2, f1 + 2);

        assert!(cache.insert(
            key_cbv,
            FrameTableEntry {
                first: f1,
                words_off: 0,
                words_len: 0,
                slab_idx: sidx1,
                slot_gen: 0,
                slab_gen: sgen1,
                checked_fg: 10,
                checked_sg: 20,
                shadows_off: 0,
                shadows_len: 0,
                tex_epoch: 0,
                tex_mask: 0,
                in_place_cbv_mask: 0,
                shadow_cbv_mask: 0,
                table_va: 0x4000_0000,
                uses_primary_in_place: true,
                primary_cbv_slot: 0,
                has_non_inline_view: false,
                strict_sg: false,
                uses_list_views: false,
            has_rtas: false,
            },
            &cw_cbv,
            2,
            0,
        ));
        assert!(cache.insert(
            key_tex,
            FrameTableEntry {
                first: f2,
                words_off: 0,
                words_len: 0,
                slab_idx: sidx2,
                slot_gen: 0,
                slab_gen: sgen2,
                checked_fg: 10,
                checked_sg: 20,
                shadows_off: 0,
                shadows_len: 0,
                tex_epoch: 50,
                tex_mask: 0b10,
                in_place_cbv_mask: 0,
                shadow_cbv_mask: 0,
                table_va: 0x4000_0100,
                uses_primary_in_place: false,
                primary_cbv_slot: u8::MAX,
                has_non_inline_view: false,
                strict_sg: false,
                uses_list_views: true,
                has_rtas: false,
            },
            &cw_tex,
            2,
            0,
        ));

        // 1. Multi-frame window retention: frames 6, 7, 8 stay warm (0 slabs retired)
        //    even across unrelated `shadow_gen` bumps (20 -> 21 -> 22)!
        for (i, f) in (6..=8u64).enumerate() {
            assert_eq!(
                cache.sync_epochs(f, 4, host_id, 1, 20 + i as u64, (1, 2, 3), false, || 100),
                (0, 0)
            );
        }

        // 2. Lazy forget_gen & shadow_gen verification: unrelated forget (cur_fg 10 -> 11) and
        //    shadow_gen (20 -> 22) keep BOTH entries warm without wiping slabs; freeing view
        //    idx==3 (cur_fg 12) evicts ONLY the non-inline table while keeping the inline CBV warm!
        let mut sg_ev = false;
        let (e_tex, _) = cache.lookup(&key_tex, &cw_tex, 2, 0, 11, 22, || 50, |_, _| true, &mut sg_ev).unwrap();
        assert!(!sg_ev);
        assert!(e_tex.has_non_inline_view);
        assert_eq!(e_tex.checked_fg, 11);
        assert_eq!(e_tex.checked_sg, 22);
        assert!(cache.lookup(&key_tex, &cw_tex, 2, 0, 12, 22, || 50, |idx, _| idx != 3, &mut sg_ev).is_none());
        let (e_cbv, _) = cache.lookup(&key_cbv, &cw_cbv, 2, 0, 12, 22, || 50, |_, _| false, &mut sg_ev).unwrap();
        assert!(!e_cbv.has_non_inline_view);
        assert_eq!(e_cbv.checked_sg, 22);

        // 2b. Per-entry lazy shadow_gen eviction: a dead `Weak<Shadow>` or `strict_sg` entry
        //     is evicted individually on `cur_sg` bump (`sg_ev == true`) while sibling entries
        //     in the SAME slab remain warm with 0 slabs retired!
        let (f_dead, sidx_d, sgen_d, _) = cache.alloc_slots(2, |_| None).unwrap();
        assert_eq!(sidx_d, sidx1);
        let recs_dead = [
            [crate::descriptor::VIEW_TAG, 99, inline_word],
            [crate::descriptor::VIEW_TAG, 100, inline_word],
        ];
        let cw_dead = make_cached_words(&recs_dead);
        let key_dead = FrameTableKey::new(host_id, 1 << 21, 2, 4, true, mask_for_n(2), hash_words_slice(&recs_dead, 0));
        let mut dead_shadows = [Some(std::sync::Weak::<crate::shadow::Shadow>::new())];
        assert!(cache.insert_with_shadows(
            key_dead,
            FrameTableEntry {
                first: f_dead,
                words_off: 0,
                words_len: 0,
                slab_idx: sidx_d,
                slot_gen: 0,
                slab_gen: sgen_d,
                checked_fg: 12,
                checked_sg: 22,
                shadows_off: 0,
                shadows_len: 0,
                tex_epoch: 0,
                tex_mask: 0,
                in_place_cbv_mask: 0,
                shadow_cbv_mask: 0,
                table_va: 0x4000_0200,
                uses_primary_in_place: false,
                primary_cbv_slot: u8::MAX,
                has_non_inline_view: false,
                strict_sg: false,
                uses_list_views: true,
                has_rtas: false,
            },
            &cw_dead,
            2,
            0,
            &mut dead_shadows,
        ));
        // Even at the SAME shadow_gen (22), lookup MUST upgrade & validate every weak shadow so
        // callers pin live `Shadow.buffer`s onto `HostList` and never hit a freed/evicted shadow!
        sg_ev = false;
        assert!(cache.lookup(&key_dead, &cw_dead, 2, 0, 12, 22, || 50, |_, _| true, &mut sg_ev).is_none());
        assert!(sg_ev, "dead weak shadow must trigger immediate per-entry sg eviction even at same sg");
        // Next shadow_gen (23): sync_epochs retires 0 slabs, and sibling `key_cbv` in the exact
        // same slab stays warm and hits!
        assert_eq!(cache.sync_epochs(8, 4, host_id, 1, 23, (1, 2, 3), false, || 100), (0, 0));
        sg_ev = false;
        assert!(cache.lookup(&key_cbv, &cw_cbv, 2, 0, 12, 23, || 50, |_, _| true, &mut sg_ev).is_some());
        assert!(!sg_ev);

        // 3. Re-insert tex table and verify per-entry texture_view_epoch bump invalidates ONLY tex table.
        assert!(cache.insert(
            key_tex,
            FrameTableEntry {
                first: f2,
                words_off: 0,
                words_len: 0,
                slab_idx: sidx2,
                slot_gen: 0,
                slab_gen: sgen2,
                checked_fg: 12,
                checked_sg: 23,
                shadows_off: 0,
                shadows_len: 0,
                tex_epoch: 50,
                tex_mask: 0b10,
                in_place_cbv_mask: 0,
                shadow_cbv_mask: 0,
                table_va: 0x4000_0100,
                uses_primary_in_place: false,
                primary_cbv_slot: u8::MAX,
                has_non_inline_view: false,
                strict_sg: false,
                uses_list_views: true,
                has_rtas: false,
            },
            &cw_tex,
            2,
            0,
        ));
        assert!(cache.lookup(&key_tex, &cw_tex, 2, 0, 12, 23, || 51, |_, _| true, &mut sg_ev).is_none());
        assert!(cache.lookup(&key_cbv, &cw_cbv, 2, 0, 12, 23, || 51, |_, _| true, &mut sg_ev).is_some());

        // 4. Direct mid-frame slab retirement (e.g., slab reclaimed) immediately invalidates lookup
        //    while keeping the backing range pinned until `in_flight` drops.
        let in_flight = std::sync::Arc::clone(&slab1);
        slab1.mark_retired(101);
        assert!(cache.lookup(&key_cbv, &cw_cbv, 2, 0, 12, 23, || 51, |_, _| true, &mut sg_ev).is_none());
        assert!(released.lock().unwrap().is_empty());

        // 5. Mid-frame heap_slab_gen bump retires TLS's ref at fence 102; range still held by `in_flight`!
        let (retired, reason) = cache.sync_epochs(8, 4, host_id, 2, 23, (1, 2, 3), false, || 102);
        assert_eq!((retired, reason), (1, 4));
        drop(slab1);
        assert!(
            released.lock().unwrap().is_empty(),
            "slab must not be freed while in-flight GPU list still pins it"
        );
        drop(in_flight);
        assert_eq!(*released.lock().unwrap(), vec![(200_000, 512)]);

        // 6. Verify frame_window expiry (reason=1), ListViews epoch (reason=3),
        //    and low_free backpressure (reason=4) each retire slabs immediately.
        let cases = [
            (12u64, 23u64, (1u64, 2u64, 3u64), false, 1u8),
            (12u64, 24u64, (1u64, 2u64, 4u64), false, 3u8),
            (12u64, 24u64, (1u64, 2u64, 4u64), true, 4u8),
        ];
        for (fr, sg, lv, low_free, expected_reason) in cases {
            let (f, si, sg_id, _s) = cache
                .alloc_slots(2, |_| Some(Zone2Slab::new_for_test(host_id, 210_000, 512, 9, None)))
                .unwrap();
            assert!(cache.insert(
                key_cbv,
                FrameTableEntry {
                    first: f,
                    words_off: 0,
                    words_len: 0,
                    slab_idx: si,
                    slot_gen: 0,
                    slab_gen: sg_id,
                    checked_fg: 12,
                    checked_sg: sg,
                    shadows_off: 0,
                    shadows_len: 0,
                    tex_epoch: 0,
                    tex_mask: 0,
                    in_place_cbv_mask: 0,
                    shadow_cbv_mask: 0,
                    table_va: 0x4000_0000,
                    uses_primary_in_place: true,
                    primary_cbv_slot: 0,
                    has_non_inline_view: false,
                    strict_sg: false,
                    uses_list_views: false,
            has_rtas: false,
                },
                &cw_cbv,
                2,
                0,
            ));
            assert!(cache.lookup(&key_cbv, &cw_cbv, 2, 0, 12, sg, || 51, |_, _| true, &mut sg_ev).is_some());
            let r = cache.sync_epochs(fr, 4, host_id, 2, sg, lv, low_free, || 105);
            assert_eq!(r, (1, expected_reason));
            assert!(cache.lookup(&key_cbv, &cw_cbv, 2, 0, 12, sg, || 51, |_, _| true, &mut sg_ev).is_none());
        }
    }

    #[test]
    fn stage_union_mask_merges_shared_tables_and_handles_sparse_dense_mix() {
        use super::{StageTableUnion, mask_for_n, merge_stage_table_union};

        let mut unions = [StageTableUnion::default(); 8];
        let mut len = 0usize;
        let heap_ptr = 0x1234_5678usize;
        let shared_table = 0x00b1_0000u64;
        let ps_only_table = 0x00b1_1000u64;

        // Case 1: Sparse VS {0, 2} (n=3) + Sparse PS {0, 1, 6} (n=7) on same table_va
        // -> ONE unioned sparse table n=7, active_mask = 0b0100_0111 (4 slots instead of 2+3=5).
        merge_stage_table_union(&mut unions, &mut len, heap_ptr, shared_table, 3, 0b0101, 0b0101, true);
        merge_stage_table_union(&mut unions, &mut len, heap_ptr, shared_table, 7, 0b0100_0011, 0b0100_0010, true);
        // Unshared PS-only table stays stage_count == 1.
        merge_stage_table_union(&mut unions, &mut len, heap_ptr, ps_only_table, 4, 0b1001, 0b1001, true);

        assert_eq!(len, 2);
        assert!(unions[0].eligible);
        assert_eq!(unions[0].stage_count, 2);
        assert_eq!(unions[0].n, 7);
        assert_eq!(unions[0].active_mask, 0b0100_0111);
        assert_eq!(unions[0].read_mask, 0b0100_0111);
        assert!(unions[0].active_mask.count_ones() < unions[0].n);
        assert_eq!(unions[1].stage_count, 1);

        // Case 2: Dense VS 0..3 + Sparse PS {0, 7} (n=8) -> n=8, active_mask = 0b1000_0111 (still sparse!).
        let mut u2 = [StageTableUnion::default(); 8];
        let mut l2 = 0usize;
        merge_stage_table_union(&mut u2, &mut l2, heap_ptr, shared_table, 3, mask_for_n(3), 0b0111, true);
        merge_stage_table_union(&mut u2, &mut l2, heap_ptr, shared_table, 8, 0b1000_0001, 0b1000_0000, true);
        assert_eq!(l2, 1);
        assert!(u2[0].eligible);
        assert_eq!(u2[0].n, 8);
        assert_eq!(u2[0].active_mask, 0b1000_0111);
        assert_eq!(u2[0].active_mask.count_ones(), 4);

        // Case 3: Sparse VS {0, 2} (n=3) + Dense PS 0..6 -> collapses to dense 0..6 (count_ones == 6).
        let mut u3 = [StageTableUnion::default(); 8];
        let mut l3 = 0usize;
        merge_stage_table_union(&mut u3, &mut l3, heap_ptr, shared_table, 3, 0b0101, 0b0101, true);
        merge_stage_table_union(&mut u3, &mut l3, heap_ptr, shared_table, 6, mask_for_n(6), 0b11_1111, true);
        assert_eq!(u3[0].n, 6);
        assert_eq!(u3[0].active_mask, mask_for_n(6));
        assert_eq!(u3[0].active_mask.count_ones(), u3[0].n);

        // Case 4: Any ineligible stage (e.g., n > 64 or VICTORY_SHARE_TABLES) disables unioning for that table.
        let mut u4 = [StageTableUnion::default(); 8];
        let mut l4 = 0usize;
        merge_stage_table_union(&mut u4, &mut l4, heap_ptr, shared_table, 4, 0b1111, 0b1111, true);
        merge_stage_table_union(&mut u4, &mut l4, heap_ptr, shared_table, 96, 0, 0, false);
        assert!(!u4[0].eligible);
        assert_eq!(u4[0].stage_count, 2);
    }

    #[test]
    fn frame_table_cache_max_slabs_retention_and_non_conflicting_steal_flush() {
        use super::{
            FRAME_TABLE_CACHE, FrameTableCache, FrameTableEntry, FrameTableKey,
            flush_frame_table_cache_tls, flush_frame_table_cache_tls_if_needed, mask_for_n,
        };
        use crate::descriptor::host::Zone2Slab;

        // 1. Verify raised MAX_SLABS (48) retains >16 slabs on big heaps while
        //    `alloc_slots_capped(..., MAX_SLABS_SMALL, ...)` still caps small heaps at 16.
        let mut cache = FrameTableCache::new();
        let host_id = 55u64;
        assert_eq!(
            cache.sync_epochs(10, 8, host_id, 0, 1, (0, 0, 0), false, || 1),
            (0, 0)
        );
        let mut next_base = 400_000u32;
        for s in 0..24u32 {
            let (first, idx, _gen, _slab) = cache
                .alloc_slots_capped(64, FrameTableCache::MAX_SLABS, |_| {
                    let base = next_base;
                    next_base += 64;
                    Some(Zone2Slab::new_for_test(host_id, base, 64, u64::from(s) + 1, None))
                })
                .expect("big heap should allocate past old 16-slab cap");
            assert_eq!(idx, s as u8);
            assert_eq!(first, 400_000 + s * 64);
        }
        // Small-heap cap (16) refuses further slabs once >= 16 slabs exist.
        assert!(
            cache
                .alloc_slots_capped(64, FrameTableCache::MAX_SLABS_SMALL, |_| {
                    Some(Zone2Slab::new_for_test(host_id, 900_000, 64, 99, None))
                })
                .is_none()
        );

        // 2. Verify spare_slab retains tail slots from a prior slab instead of wasting them.
        let mut tail_cache = FrameTableCache::new();
        tail_cache.sync_epochs(10, 8, host_id, 0, 1, (0, 0, 0), false, || 1);
        let (a0, s0, _, _) = tail_cache
            .alloc_slots_capped(50, FrameTableCache::MAX_SLABS, |_| {
                Some(Zone2Slab::new_for_test(host_id, 1000, 64, 1, None))
            })
            .unwrap();
        assert_eq!((a0, s0), (1000, 0));
        // Requesting 32 > 14 remaining opens slab 1 and parks slab 0's 14 tail slots in spare_slab.
        let (a1, s1, _, _) = tail_cache
            .alloc_slots_capped(32, FrameTableCache::MAX_SLABS, |_| {
                Some(Zone2Slab::new_for_test(host_id, 2000, 64, 2, None))
            })
            .unwrap();
        assert_eq!((a1, s1), (2000, 1));
        // Requesting 40 > 32 remaining in slab 1 opens slab 2 and parks slab 1's 32 tail slots.
        let (_, s2, _, _) = tail_cache
            .alloc_slots_capped(40, FrameTableCache::MAX_SLABS, |_| {
                Some(Zone2Slab::new_for_test(host_id, 3000, 64, 3, None))
            })
            .unwrap();
        assert_eq!(s2, 2);
        // Requesting 28 > 24 remaining in slab 2 reuses spare_slab (slab 1) with 0 new slabs!
        let (a_reused, s_reused, _, _) = tail_cache
            .alloc_slots_capped(28, FrameTableCache::MAX_SLABS, |_| {
                panic!("should reuse spare_slab tail instead of allocating a new slab")
            })
            .unwrap();
        assert_eq!((a_reused, s_reused), (2032, 1));

        // 3. Verify non-conflicting steal-flush (`force = false`) preserves warm TLS slabs
        //    within the active frame window, while `force = true` retires them immediately.
        let cur_frame = crate::frame::current();
        let recs = [[crate::descriptor::VIEW_TAG, 7, 1], [crate::descriptor::VIEW_TAG, 8, 1]];
        let cw = make_cached_words(&recs);
        let key = FrameTableKey::new(host_id, 1 << 21, 2, 4, true, mask_for_n(2), hash_words_slice(&recs, 0));
        let slab = FRAME_TABLE_CACHE.with(|cell| {
            let mut c = cell.borrow_mut();
            c.retire_all(0);
            c.sync_epochs(cur_frame, 8, host_id, 0, 1, (0, 0, 0), false, || 1);
            let (first, si, sg, slab) = c
                .alloc_slots(2, |_| Some(Zone2Slab::new_for_test(host_id, 500_000, 512, 1, None)))
                .unwrap();
            assert!(c.insert(
                key,
                FrameTableEntry {
                    first,
                    words_off: 0,
                    words_len: 0,
                    slab_idx: si,
                    slot_gen: 0,
                    slab_gen: sg,
                    checked_fg: 1,
                    checked_sg: 1,
                    shadows_off: 0,
                    shadows_len: 0,
                    tex_epoch: 0,
                    tex_mask: 0,
                    in_place_cbv_mask: 0,
                    shadow_cbv_mask: 0,
                    table_va: 0x5000_0000,
                    uses_primary_in_place: false,
                    primary_cbv_slot: u8::MAX,
                    has_non_inline_view: false,
                    strict_sg: false,
                    uses_list_views: false,
            has_rtas: false,
                },
                &cw,
                2,
                0,
            ));
            slab
        });
        flush_frame_table_cache_tls_if_needed(false);
        assert!(
            !slab.is_retired(),
            "non-conflicting steal flush inside frame window must retain warm slabs"
        );
        FRAME_TABLE_CACHE.with(|cell| {
            let mut sg_ev = false;
            assert!(
                cell.borrow_mut()
                    .lookup(&key, &cw, 2, 0, 1, 1, || 0, |_, _| true, &mut sg_ev)
                    .is_some(),
                "cached table must still hit after non-conflicting steal flush"
            );
        });
        flush_frame_table_cache_tls_if_needed(true);
        assert!(slab.is_retired(), "forced drain/pressure flush must retire slabs immediately");
        flush_frame_table_cache_tls();
    }

    #[test]
    fn frame_table_cache_rolling_multi_frame_retention_and_lru_slab_eviction() {
        use super::{FrameTableCache, FrameTableEntry, FrameTableKey, mask_for_n};
        use crate::descriptor::host::Zone2Slab;

        let mut cache = FrameTableCache::new();
        let host_id = 303u64;
        let win = 24u64;
        assert_eq!(cache.sync_epochs(1, win, host_id, 1, 10, (0, 0, 0), false, || 1), (0, 0));

        let inline_word = (crate::descriptor::CONSTANT << crate::descriptor::KIND_SHIFT) | 5;
        let recs_hot = [[crate::descriptor::VIEW_TAG, 101, inline_word]];
        let recs_cold = [[crate::descriptor::VIEW_TAG, 202, inline_word]];
        let cw_hot = make_cached_words(&recs_hot);
        let cw_cold = make_cached_words(&recs_cold);
        let key_hot = FrameTableKey::new(host_id, 1 << 21, 1, 4, true, mask_for_n(1), hash_words_slice(&recs_hot, 0));
        let key_cold = FrameTableKey::new(host_id, 1 << 21, 1, 4, true, mask_for_n(1), hash_words_slice(&recs_cold, 0));

        // Put `key_hot` in slab 0 (len=1 so it fills slab 0) and `key_cold` in slab 1.
        let (f_hot, s_hot, g_hot, slab_hot) = cache
            .alloc_slots(1, |_| Some(Zone2Slab::new_for_test(host_id, 10_000, 1, 1, None)))
            .unwrap();
        assert!(cache.insert(
            key_hot,
            FrameTableEntry {
                first: f_hot,
                words_off: 0,
                words_len: 0,
                slab_idx: s_hot,
                slot_gen: 0,
                slab_gen: g_hot,
                checked_fg: 1,
                checked_sg: 10,
                shadows_off: 0,
                shadows_len: 0,
                tex_epoch: 0,
                tex_mask: 0,
                in_place_cbv_mask: 0,
                shadow_cbv_mask: 0,
                table_va: 0x1000,
                uses_primary_in_place: true,
                primary_cbv_slot: 0,
                has_non_inline_view: false,
                strict_sg: false,
                uses_list_views: false,
            has_rtas: false,
            },
            &cw_hot,
            1,
            0,
        ));
        let (f_cold, s_cold, g_cold, slab_cold) = cache
            .alloc_slots(1, |_| Some(Zone2Slab::new_for_test(host_id, 20_000, 1, 2, None)))
            .unwrap();
        assert_ne!(s_hot, s_cold);
        assert!(cache.insert(
            key_cold,
            FrameTableEntry {
                first: f_cold,
                words_off: 0,
                words_len: 0,
                slab_idx: s_cold,
                slot_gen: 0,
                slab_gen: g_cold,
                checked_fg: 1,
                checked_sg: 10,
                shadows_off: 0,
                shadows_len: 0,
                tex_epoch: 0,
                tex_mask: 0,
                in_place_cbv_mask: 0,
                shadow_cbv_mask: 0,
                table_va: 0x2000,
                uses_primary_in_place: true,
                primary_cbv_slot: 0,
                has_non_inline_view: false,
                strict_sg: false,
                uses_list_views: false,
            has_rtas: false,
            },
            &cw_cold,
            1,
            0,
        ));

        // Keep `key_hot` active on frames 10 and 20 while `key_cold` is untouched.
        let mut sg_ev = false;
        for f in [10u64, 20u64] {
            assert_eq!(cache.sync_epochs(f, win, host_id, 1, 10, (0, 0, 0), false, || f), (0, 0));
            assert!(cache.lookup(&key_hot, &cw_hot, 1, 0, 1, 10, || 0, |_, _| true, &mut sg_ev).is_some());
        }
        // At frame 25 (`25 - 1 == 24 >= win`), ONLY `slab_cold` retires; `slab_hot` (last hit frame 20) stays warm!
        assert_eq!(cache.sync_epochs(25, win, host_id, 1, 10, (0, 0, 0), false, || 25), (1, 1));
        assert!(slab_cold.is_retired(), "cold slab aged >= frame_window must retire");
        assert!(!slab_hot.is_retired(), "hot slab hit at frame 20 must remain warm across frame 25");
        assert!(cache.lookup(&key_cold, &cw_cold, 1, 0, 1, 10, || 0, |_, _| true, &mut sg_ev).is_none());
        assert!(cache.lookup(&key_hot, &cw_hot, 1, 0, 1, 10, || 0, |_, _| true, &mut sg_ev).is_some());

        // Even a continuously hit slab rotates cleanly once `created_frame` reaches `4 * win` (frame 97).
        for f in [40u64, 60u64, 80u64] {
            assert_eq!(cache.sync_epochs(f, win, host_id, 1, 10, (0, 0, 0), false, || f), (0, 0));
            assert!(cache.lookup(&key_hot, &cw_hot, 1, 0, 1, 10, || 0, |_, _| true, &mut sg_ev).is_some());
        }
        assert_eq!(cache.sync_epochs(97, win, host_id, 1, 10, (0, 0, 0), false, || 97), (1, 1));
        assert!(slab_hot.is_retired(), "slab exceeding 4*frame_window max lifetime must retire");

        // LRU-slab eviction across frames: fill 4 slabs (cap=4) across frames 100..=103, touch slab 0
        // on frame 103, then on frame 104 requesting a 5th slab evicts ONLY slab 1 (coldest), keeping slab 0!
        let mut lru_cache = FrameTableCache::new();
        let mut lru_slabs = Vec::new();
        let mut lru_keys = Vec::new();
        for i in 0..4u64 {
            let f = 100 + i;
            assert_eq!(lru_cache.sync_epochs(f, 24, host_id, 1, 1, (0, 0, 0), false, || f), (0, 0));
            let recs = [[crate::descriptor::VIEW_TAG, 500 + i as u32, inline_word]];
            let cw = make_cached_words(&recs);
            let k = FrameTableKey::new(host_id, 1 << 21, 1, 4, true, mask_for_n(1), hash_words_slice(&recs, 0));
            let (alloc, rot) = lru_cache.alloc_slots_with_evict(1, 4, || f, |_| {
                Some(Zone2Slab::new_for_test(host_id, 30_000 + i as u32 * 64, 1, i + 1, None))
            });
            assert_eq!(rot, 0);
            let (first, si, sgen, slab) = alloc.unwrap();
            assert!(lru_cache.insert(
                k,
                FrameTableEntry {
                    first,
                    words_off: 0,
                    words_len: 0,
                    slab_idx: si,
                    slot_gen: 0,
                    slab_gen: sgen,
                    checked_fg: 1,
                    checked_sg: 1,
                    shadows_off: 0,
                    shadows_len: 0,
                    tex_epoch: 0,
                    tex_mask: 0,
                    in_place_cbv_mask: 0,
                    shadow_cbv_mask: 0,
                    table_va: 0x3000 + i * 64,
                    uses_primary_in_place: true,
                    primary_cbv_slot: 0,
                    has_non_inline_view: false,
                    strict_sg: false,
                    uses_list_views: false,
            has_rtas: false,
                },
                &cw,
                1,
                0,
            ));
            lru_slabs.push(slab);
            lru_keys.push((k, cw));
        }
        // Touch slab 0 on frame 103 so slab 1 (last hit 101) is now the coldest.
        assert!(lru_cache.lookup(&lru_keys[0].0, &lru_keys[0].1, 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_some());
        assert_eq!(lru_cache.sync_epochs(104, 24, host_id, 1, 1, (0, 0, 0), false, || 104), (0, 0));
        let (alloc5, rot5) = lru_cache.alloc_slots_with_evict(1, 4, || 104, |_| {
            Some(Zone2Slab::new_for_test(host_id, 40_000, 1, 5, None))
        });
        assert_eq!(rot5, 1, "at cap across frames, exactly 1 coldest slab rotates out");
        assert!(alloc5.is_some());
        assert!(!lru_slabs[0].is_retired(), "touched slab 0 must survive LRU rotation");
        assert!(lru_slabs[1].is_retired(), "coldest slab 1 must be evicted first");
        assert!(lru_cache.lookup(&lru_keys[0].0, &lru_keys[0].1, 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_some());
        assert!(lru_cache.lookup(&lru_keys[1].0, &lru_keys[1].1, 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_none());
    }

    #[test]
    fn shared_frame_table_cache_cross_worker_hits_and_stale_rejection() {
        use super::{FrameTableEntry, FrameTableKey, SharedFrameShard, mask_for_n};
        use crate::descriptor::host::Zone2Slab;

        let mut shard = SharedFrameShard::new();
        let host_id = 404u64;
        let inline_word = (crate::descriptor::CONSTANT << crate::descriptor::KIND_SHIFT) | 7;
        let recs_direct = [[crate::descriptor::VIEW_TAG, 11, inline_word]];
        let recs_lv = [[crate::descriptor::VIEW_TAG, 22, 1]]; // non-inline + uses_list_views
        let recs_dead_sg = [[crate::descriptor::VIEW_TAG, 33, inline_word]];
        let cw_direct = make_cached_words(&recs_direct);
        let cw_lv = make_cached_words(&recs_lv);
        let cw_dead = make_cached_words(&recs_dead_sg);
        let key_direct = FrameTableKey::new(host_id, 1 << 21, 1, 4, true, mask_for_n(1), hash_words_slice(&recs_direct, 0));
        let key_lv = FrameTableKey::new(host_id, 1 << 21, 1, 4, true, mask_for_n(1), hash_words_slice(&recs_lv, 0));
        let key_dead = FrameTableKey::new(host_id, 1 << 21, 1, 4, true, mask_for_n(1), hash_words_slice(&recs_dead_sg, 0));

        let released = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let rel_cb = released.clone();
        let slab = Zone2Slab::new_for_test(
            host_id,
            800_000,
            512,
            1,
            Some(std::sync::Arc::new(move |_, _| {
                rel_cb.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            })),
        );
        let mk_entry = |first: u32, uses_lv: bool| FrameTableEntry {
            first,
            words_off: 0,
            words_len: 0,
            slab_idx: 0,
            slot_gen: 0,
            slab_gen: 1,
            checked_fg: 5,
            checked_sg: 9,
            shadows_off: 0,
            shadows_len: 0,
            tex_epoch: 0,
            tex_mask: 0,
            in_place_cbv_mask: 0,
            shadow_cbv_mask: 0,
            table_va: 0x8000,
            uses_primary_in_place: true,
            primary_cbv_slot: 0,
            has_non_inline_view: false,
            strict_sg: false,
            uses_list_views: uses_lv,
            has_rtas: false,
        };

        assert!(shard.insert(key_direct, mk_entry(800_000, false), &slab, &cw_direct, 1, 0, &[], 10, host_id, 1, (0, 0), 10));
        assert!(shard.insert(key_lv, mk_entry(800_001, true), &slab, &cw_lv, 1, 0, &[], 10, host_id, 1, (0, 0), 10));
        let dead_weak = [Some(std::sync::Weak::<crate::shadow::Shadow>::new())];
        assert!(shard.insert(key_dead, mk_entry(800_002, false), &slab, &cw_dead, 1, 0, &dead_weak, 10, host_id, 1, (0, 0), 10));

        // 1. Cross-worker hit updates slab `last_hit_frame` and returns pinned `Arc<Zone2Slab>`.
        let mut sg_ev = false;
        let (e1, s1) = shard
            .lookup(&key_direct, &cw_direct, 1, 0, 15, host_id, 1, (0, 0), 10, 5, 9, false, || 0, |_, _| true, &mut sg_ev)
            .expect("cross-worker direct table must hit");
        assert_eq!(e1.first, 800_000);
        assert_eq!(s1.last_hit_frame(), 15);
        drop(s1);

        // 2. `list_views_any_clear_gen` bump (10 -> 11) evicts ONLY `uses_list_views` entry,
        //    leaving pure `write_ephemeral_direct` table warm!
        assert!(
            shard
                .lookup(&key_lv, &cw_lv, 1, 0, 15, host_id, 1, (0, 0), 11, 5, 9, false, || 0, |_, _| true, &mut sg_ev)
                .is_none(),
            "ListViews clear must reject shared entry backed by ListViews"
        );
        assert!(
            shard
                .lookup(&key_direct, &cw_direct, 1, 0, 16, host_id, 1, (0, 0), 11, 5, 9, false, || 0, |_, _| true, &mut sg_ev)
                .is_some(),
            "pure direct shared table must survive unrelated ListViews clear"
        );

        // 3. `cur_sg` bump (9 -> 10) evicts dead-shadow entry (`sg_ev == true`) while keeping `key_direct` warm.
        sg_ev = false;
        assert!(
            shard
                .lookup(&key_dead, &cw_dead, 1, 0, 16, host_id, 1, (0, 0), 11, 5, 10, false, || 0, |_, _| true, &mut sg_ev)
                .is_none()
        );
        assert!(sg_ev, "dead Weak<Shadow> in shared cache must set sg_evicted");
        sg_ev = false;
        assert!(
            shard
                .lookup(&key_direct, &cw_direct, 1, 0, 16, host_id, 1, (0, 0), 11, 5, 10, false, || 0, |_, _| true, &mut sg_ev)
                .is_some()
        );

        // 4. `Weak<Zone2Slab>` guarantees dropping the owning slab releases Zone-2 slots immediately
        //    with ZERO pinning by SharedFrameShard, and subsequent lookups miss cleanly!
        slab.mark_retired(77);
        assert!(
            shard
                .lookup(&key_direct, &cw_direct, 1, 0, 17, host_id, 1, (0, 0), 11, 5, 10, false, || 0, |_, _| true, &mut sg_ev)
                .is_none(),
            "retired slab must immediately fail shared lookup"
        );
        drop(slab);
        assert_eq!(
            released.load(std::sync::atomic::Ordering::Acquire),
            1,
            "SharedFrameShard holding Weak<Zone2Slab> must never pin or leak Zone2Slab"
        );

        // 5. `low_free = true` clears shard immediately.
        let slab2 = Zone2Slab::new_for_test(host_id, 810_000, 512, 2, None);
        let mut e2 = mk_entry(810_000, false);
        e2.slab_gen = 2;
        assert!(shard.insert(key_direct, e2, &slab2, &cw_direct, 1, 0, &[], 18, host_id, 1, (0, 0), 11));
        assert!(
            shard
                .lookup(&key_direct, &cw_direct, 1, 0, 18, host_id, 1, (0, 0), 11, 5, 10, true, || 0, |_, _| true, &mut sg_ev)
                .is_none(),
            "low_free backpressure must clear shared shard immediately"
        );
        assert!(shard.entries.is_empty());
    }

    #[test]
    fn shared_and_tls_frame_table_cache_bounded_amortized_pruning() {
        use super::{
            FrameTableCache, FrameTableEntry, FrameTableKey, SHARED_FT_MAX_ENTRIES_PER_SHARD,
            SHARED_FT_MAX_SHADOWS_PER_SHARD, SHARED_FT_MAX_WORDS_PER_SHARD, SharedFrameShard, mask_for_n,
        };
        use crate::descriptor::host::Zone2Slab;

        // 1. Insert 6,000 live entries (each with 8 words + 4 weak shadows = 48,000 words & 24,000 shadows,
        //    far past MAX_ENTRIES=1024, MAX_WORDS=16384, and MAX_SHADOWS=4096) into ONE SharedFrameShard.
        //    Guaranteed <=50% post-prune occupancy must keep prune_count strictly O(N / cap) (NOT O(N))!
        let mut shard = SharedFrameShard::new();
        let host_id = 505u64;
        let slab = Zone2Slab::new_for_test(host_id, 900_000, 65_536, 1, None);
        let inline_word = (crate::descriptor::CONSTANT << crate::descriptor::KIND_SHIFT) | 9;
        let weak_buf: [Option<std::sync::Weak<crate::shadow::Shadow>>; 4] = [
            Some(std::sync::Weak::new()),
            Some(std::sync::Weak::new()),
            Some(std::sync::Weak::new()),
            Some(std::sync::Weak::new()),
        ];

        let mut last_key = FrameTableKey::default();
        let mut last_cw = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
        for i in 0..6_000u32 {
            let mut recs = [[0u32; 3]; 8];
            for k in 0..8u32 {
                recs[k as usize] = [crate::descriptor::VIEW_TAG, i * 16 + k + 1, inline_word];
            }
            let cw = make_cached_words(&recs);
            let key = FrameTableKey::new(
                host_id,
                1 << 21,
                8,
                4,
                true,
                mask_for_n(8),
                hash_words_slice(&recs, 0),
            );
            let frame = u64::from(i / 200) + 1;
            let entry = FrameTableEntry {
                first: 900_000 + (i % 4096),
                words_off: 0,
                words_len: 0,
                slab_idx: 0,
                slot_gen: 0,
                slab_gen: 1,
                checked_fg: 1,
                checked_sg: 1,
                shadows_off: 0,
                shadows_len: 0,
                tex_epoch: 0,
                tex_mask: 0,
                in_place_cbv_mask: 0,
                shadow_cbv_mask: 0,
                table_va: 0x10_0000 + u64::from(i) * 32,
                uses_primary_in_place: true,
                primary_cbv_slot: 0,
                has_non_inline_view: false,
                strict_sg: false,
                uses_list_views: false,
            has_rtas: false,
            };
            let entry_shadows: &[Option<std::sync::Weak<crate::shadow::Shadow>>] =
                if i + 1 == 6_000 { &[] } else { &weak_buf };
            assert!(shard.insert(key, entry, &slab, &cw, 8, 0, entry_shadows, frame, host_id, 1, (0, 0), 1));
            last_key = key;
            last_cw = cw;
        }
        assert!(
            shard.prune_count <= 25,
            "expected amortized O(1) pruning (<=25 prunes across 6,000 live inserts), got {}",
            shard.prune_count
        );
        assert!(shard.entries.len() <= SHARED_FT_MAX_ENTRIES_PER_SHARD);
        assert!(shard.words.len() <= SHARED_FT_MAX_WORDS_PER_SHARD);
        assert!(shard.shadows.len() <= SHARED_FT_MAX_SHADOWS_PER_SHARD);
        // Latest hot entry must be admitted and hit cleanly!
        let mut sg_ev = false;
        assert!(
            shard
                .lookup(&last_key, &last_cw, 8, 0, 35, host_id, 1, (0, 0), 1, 1, 1, false, || 0, |_, _| true, &mut sg_ev)
                .is_some(),
            "newest hot entry must stay admitted after amortized cold eviction"
        );

        // 2. Verify FrameTableCache::insert_with_shadows does NOT re-compact on every overflow insert
        //    when the words/shadows arenas are full of 100%-live entries (`dirty_words == 0`).
        let mut cache = FrameTableCache::new();
        cache.sync_epochs(1, 24, host_id, 1, 1, (0, 0, 0), false, || 1);
        let (f0, s0, g0, _slab0) = cache
            .alloc_slots(64, |_| Some(Zone2Slab::new_for_test(host_id, 100_000, 64, 1, None)))
            .unwrap();
        // Fill words arena to capacity with live entries (8192 entries * 64 words = 524,288 == MAX_WORDS).
        let mut recs64 = [[crate::descriptor::VIEW_TAG, 1, inline_word]; 64];
        for i in 0..8_500u32 {
            recs64[0][1] = i + 1;
            let cw = make_cached_words(&recs64);
            let key = FrameTableKey::new(host_id, 1 << 21, 64, 4, true, mask_for_n(64), u64::from(i) + 1);
            let mut ws = [Some(std::sync::Weak::<crate::shadow::Shadow>::new())];
            let _ = cache.insert_with_shadows(
                key,
                FrameTableEntry {
                    first: f0,
                    words_off: 0,
                    words_len: 0,
                    slab_idx: s0,
                    slot_gen: 0,
                    slab_gen: g0,
                    checked_fg: 1,
                    checked_sg: 1,
                    shadows_off: 0,
                    shadows_len: 0,
                    tex_epoch: 0,
                    tex_mask: 0,
                    in_place_cbv_mask: 0,
                    shadow_cbv_mask: 0,
                    table_va: 0x20_0000,
                    uses_primary_in_place: true,
                    primary_cbv_slot: 0,
                    has_non_inline_view: false,
                    strict_sg: false,
                    uses_list_views: false,
            has_rtas: false,
                },
                &cw,
                64,
                0,
                &mut ws,
            );
        }
        assert_eq!(
            cache.compact_count, 0,
            "full 100%-live TLS arena must never thrash compact_arenas() on overflow inserts"
        );
    }

    #[test]
    fn bind_time_static_view_table_oob_clamp_and_null_table_fallback() {
        use super::clamp_static_view_table_offset;
        let view_limit = (1u32 << 22) - 1; // 4,194,303 (`views - 1`)
        let null_tail = crate::descriptor::host::NULL_TABLE_SLOTS;

        // In-bounds static table (`base + max_static_slot < view_limit`): passed unchanged.
        assert_eq!(
            clamp_static_view_table_offset(Some(1000 * 32), 15, view_limit),
            Some(1000 * 32)
        );
        // Boundary: `base + max_slot == view_limit - 1` is strictly `< view_limit` -> OK.
        let last_valid_base = view_limit - 1 - 15;
        assert_eq!(
            clamp_static_view_table_offset(Some(last_valid_base * 32), 15, view_limit),
            Some(last_valid_base * 32)
        );
        // OOB: `base + max_slot == view_limit` -> redirected to permanent null tail
        // `(view_limit - max_slot) * 32` so every static slot `0..=15` lands inside
        // `[view_limit - 15 ..= view_limit]` (100% null, strictly `<= view_limit`).
        let oob_base = view_limit - 15;
        assert_eq!(
            clamp_static_view_table_offset(Some(oob_base * 32), 15, view_limit),
            Some((view_limit - 15) * 32)
        );
        // Far OOB (overflowing `base + max_slot`): safely redirected to null tail.
        assert_eq!(
            clamp_static_view_table_offset(Some(u32::MAX), 31, view_limit),
            Some((view_limit - 31) * 32)
        );
        // Unset / outside-heap view table (`None`): safely redirected to null tail.
        assert_eq!(
            clamp_static_view_table_offset(None, 7, view_limit),
            Some((view_limit - 7) * 32)
        );
        // OOB table whose `max_static_slot` exceeds permanent null tail (`> NULL_TABLE_SLOTS`):
        // returns `None` so caller drops the invalid draw rather than reading non-null slots.
        assert_eq!(
            clamp_static_view_table_offset(Some(view_limit * 32), null_tail + 1, view_limit),
            None
        );
        // Disabled view limit (`0`): passes offset through without clamping.
        assert_eq!(clamp_static_view_table_offset(Some(64), 10, 0), Some(64));
    }

    #[test]
    fn state_uav_disjoint_tracker_fail_closed_and_clear_matched() {
        let mut s = super::State::default();
        // Fresh/reset State MUST start opaque (fail-closed) so prior CL writes are never elided.
        assert!(!s.uav_disjoint_check(&[0x1000], &[]));
        assert!(!s.uav_disjoint_check(&[], &[(0x2000, 0x3000)]));

        // Full UAV barrier clears opaque state and starts exact per-list tracking.
        s.uav_clear_all();
        assert!(s.uav_disjoint_check(&[0x1000], &[]));
        assert!(s.uav_disjoint_check(&[], &[]));

        // Record texture UAV 0x1000 and buffer UAV [0x2000, 0x3000).
        s.record_uav_tex(0x1000);
        s.record_uav_buf(0x2000, 0x3000);
        // Matching or overlapping targets fail disjoint check; disjoint targets pass.
        assert!(!s.uav_disjoint_check(&[0x1000], &[]));
        assert!(s.uav_disjoint_check(&[0x9000], &[]));
        assert!(!s.uav_disjoint_check(&[], &[(0x2800, 0x3800)]));
        assert!(s.uav_disjoint_check(&[], &[(0x3000, 0x4000)]));
        // Unknown target (0 pointer, empty interval, or empty both while dirty) fails closed.
        assert!(!s.uav_disjoint_check(&[0], &[]));
        assert!(!s.uav_disjoint_check(&[], &[(0x4000, 0x4000)]));
        assert!(!s.uav_disjoint_check(&[], &[]));

        // Scoped clear removes matched tex and fully-covered buf, NOT partially-covered buf.
        s.uav_clear_matched(&[0x1000], &[(0x2000, 0x2800)]);
        assert!(s.uav_disjoint_check(&[0x1000], &[]));
        assert!(!s.uav_disjoint_check(&[], &[(0x2800, 0x2900)]));
        s.uav_clear_matched(&[], &[(0x2000, 0x3000)]);
        assert!(s.uav_disjoint_check(&[], &[(0x2800, 0x2900)]));

        // Copy op or explicit opaque mark fails closed immediately.
        s.copied();
        assert!(!s.uav_disjoint_check(&[0x9000], &[]));
    }

    #[test]
    fn state_tables_uncacheable_fast_bypass_o1_and_reusable_protection() {
        let mut tracker = super::TableCacheabilityTracker::new();
        let tag_ring = 0x1234_5678u64;
        let tag_static = 0x2234_5678u64;
        let tag_defer = 0x3234_5678u64;

        // 1. Instant deterministic O(1) bypass when Port 5 in-place is off for inline CBVs.
        assert!(tracker.should_bypass(tag_ring, super::TBL_FLAG_HAS_CONSTANT, false, false));
        assert!(tracker.should_bypass(tag_ring, super::TBL_FLAG_HAS_CONSTANT, true, false));
        assert!(!tracker.should_bypass(tag_ring, super::TBL_FLAG_HAS_CONSTANT, true, true));

        // 2. Per-draw changing `<4 GiB` ring CBV enters O(1) bypass after MISS_THRESHOLD misses.
        let ring_flags = super::TBL_FLAG_HAS_CONSTANT | super::TBL_FLAG_HAS_RING_CBV;
        for _ in 0..super::TableCacheabilityTracker::MISS_THRESHOLD {
            assert!(!tracker.should_bypass(tag_ring, ring_flags, true, true));
            tracker.note_miss(tag_ring, true, false);
        }
        for _ in 0..super::TableCacheabilityTracker::COOLDOWN_INITIAL {
            assert!(
                tracker.should_bypass(tag_ring, ring_flags, true, true),
                "ring-CBV miss streak must bypass FrameTableCache during cooldown"
            );
        }
        // Re-probe after cooldown expires: one lookup allowed; a hit resets immediately!
        assert!(!tracker.should_bypass(tag_ring, ring_flags, true, true));
        tracker.note_hit(tag_ring);
        assert!(!tracker.should_bypass(tag_ring, ring_flags, true, true));

        // 3. Deferred-CBV table enters immediate 64-draw O(1) bypass after a single miss.
        assert!(!tracker.should_bypass(tag_defer, super::TBL_FLAG_HAS_CONSTANT, true, true));
        tracker.note_miss(tag_defer, false, true);
        for _ in 0..super::TableCacheabilityTracker::COOLDOWN_MAX {
            assert!(tracker.should_bypass(tag_defer, super::TBL_FLAG_HAS_CONSTANT, true, true));
        }
        assert!(!tracker.should_bypass(tag_defer, super::TBL_FLAG_HAS_CONSTANT, true, true));

        // 4. Static non-ring tables NEVER enter bypass even after repeated misses.
        for _ in 0..32 {
            assert!(!tracker.should_bypass(tag_static, super::TBL_FLAG_HAS_NON_INLINE, true, true));
            tracker.note_miss(tag_static, false, false);
        }
        assert!(!tracker.should_bypass(tag_static, super::TBL_FLAG_HAS_NON_INLINE, true, true));

        // 5. `record_word_flags` accurately classifies <4 GiB ring CBV, >=4 GiB CBV, PLACED, and non-inline views.
        let tag = crate::descriptor::VIEW_TAG;
        let ring_cbv_w = [tag, 0x3500_0100, (crate::descriptor::CONSTANT << crate::descriptor::KIND_SHIFT) | (16 << 15)];
        let high_cbv_w = [tag, 0x1000_0000, (crate::descriptor::CONSTANT << crate::descriptor::KIND_SHIFT) | 0x5];
        let placed_w = [tag, 0x1000, crate::descriptor::PLACED << crate::descriptor::KIND_SHIFT];
        let tex_w = [tag, 42, 7];
        assert_eq!(super::record_word_flags(ring_cbv_w), super::TBL_FLAG_HAS_CONSTANT | super::TBL_FLAG_HAS_RING_CBV);
        assert_eq!(super::record_word_flags(high_cbv_w), super::TBL_FLAG_HAS_CONSTANT);
        assert_eq!(super::record_word_flags(placed_w), 0);
        assert_eq!(super::record_word_flags(tex_w), super::TBL_FLAG_HAS_NON_INLINE);
        assert_eq!(super::record_word_flags([0, 0, 0]), 0);
    }

    #[test]
    fn user_rtas_slot_resolution_and_null_guard() {
        // RtMode::Off -> always 0 (shader skips TraceRayInline).
        assert_eq!(super::resolve_rtas_slot_for_bind(0x5_0000_1000, false, || Some((400_000, 64)), |_| 3), 0);
        // Zero Xbox TLAS VA -> 0.
        assert_eq!(super::resolve_rtas_slot_for_bind(0, true, || Some((400_000, 64)), |_| 3), 0);
        // Unmapped TLAS (lookup returns 0) -> 0.
        assert_eq!(super::resolve_rtas_slot_for_bind(0x5_0000_1000, true, || Some((400_000, 64)), |_| 0), 0);
        // Out-of-bounds relative slot -> 0.
        assert_eq!(super::resolve_rtas_slot_for_bind(0x5_0000_1000, true, || Some((400_000, 64)), |_| 64), 0);
        // Missing heap bank -> 0.
        assert_eq!(super::resolve_rtas_slot_for_bind(0x5_0000_1000, true, || None, |_| 5), 0);
        // Live PC TLAS in permanent 64-slot bank -> base + rel_slot.
        assert_eq!(
            super::resolve_rtas_slot_for_bind(0x5_0000_1000, true, || Some((400_000, 64)), |_| 17),
            400_017
        );
    }

    #[test]
    fn state_bind_unchanged_root_sig_consts_hit_and_table_user_value() {
        use super::{Root, State};
        let mut s = State::default();
        // 1. Unchanged interned root_id fast-path + full-elision `root_consts_hit`.
        assert!(s.should_bind_root_sig(false, 0x101));
        assert!(!s.should_bind_root_sig(false, 0x101));
        // Initial bind misses and caches 0..6.
        assert!(!s.root_consts_hit(false, 0, &[10, 20, 30, 40, 50, 60]));
        // Exact repeat elides SetGraphicsRoot32BitConstants completely.
        assert!(s.root_consts_hit(false, 0, &[10, 20, 30, 40, 50, 60]));
        // Changing any dword misses (uploads full 0..6), then repeats hit.
        assert!(!s.root_consts_hit(false, 0, &[99, 20, 30, 40, 50, 60]));
        assert!(s.root_consts_hit(false, 0, &[99, 20, 30, 40, 50, 60]));
        // Shorter PSO sharing same root_id hits cached prefix without clearing tail.
        assert!(!s.should_bind_root_sig(false, 0x101));
        assert!(s.root_consts_hit(false, 0, &[99, 20, 30, 40]));
        assert!(s.root_consts_hit(false, 0, &[99, 20, 30, 40, 50, 60]));
        // Switching root_id clears cached lengths and forces a re-upload.
        assert!(s.should_bind_root_sig(false, 0x202));
        assert!(!s.root_consts_hit(false, 0, &[99, 20, 30, 40, 50, 60]));

        // 2. Pure heap-bounds `table_user_value_from` classifies view (idx 0) vs sampler (idx 1)
        // without dereferencing `descriptor::Heap`.
        let roots = [Root::Table(0x1000_0040), Root::Table(0x2000_0080), Root::None];
        let bounds = [(0x1000_0000, 0x1010_0000), (0x2000_0000, 0x2001_0000)];
        assert_eq!(State::table_user_value_from(&roots, bounds, 0), (Some(0x40), false));
        assert_eq!(State::table_user_value_from(&roots, bounds, 1), (Some(0x80), true));
        assert_eq!(State::table_user_value_from(&roots, bounds, 2), (None, false));

        // 3. `port_cbv_mode_tag` cleanly isolates native 256B mode (5) from default off (0).
        assert_eq!(super::port_cbv_mode_tag(false, false), 0);
        assert_eq!(super::port_cbv_mode_tag(false, true), 5);
    }

    #[test]
    fn stage_union_direct_handoff_fields_and_merge() {
        use super::{StageTableUnion, mask_for_n, merge_stage_table_union};
        let mut unions = [StageTableUnion::default(); 8];
        let mut len = 0usize;
        merge_stage_table_union(&mut unions, &mut len, 0x1000, 0x5000, 4, mask_for_n(4), 0b0101, true);
        merge_stage_table_union(&mut unions, &mut len, 0x1000, 0x5000, 6, mask_for_n(6), 0b1100, true);
        assert_eq!(len, 1);
        assert!(!unions[0].built_valid);
        assert_eq!(unions[0].built_list_epoch, 0);
        assert_eq!(unions[0].built_wgen, 0);
        assert_eq!(unions[0].stage_count, 2);
        assert_eq!(unions[0].n, 6);
        assert_eq!(unions[0].read_mask, 0b1101);
        // Simulate Stage 0 completing and stamping direct handoff with epoch/wgen guard.
        unions[0].built_first = 42_000;
        unions[0].built_tex_mask = 0b1000;
        unions[0].built_list_epoch = 7;
        unions[0].built_wgen = 13;
        unions[0].built_valid = true;
        assert!(unions[0].built_valid);
        assert_eq!(unions[0].built_first, 42_000);
        assert_eq!(unions[0].built_tex_mask, 0b1000);
        assert_eq!(unions[0].built_list_epoch, 7);
        assert_eq!(unions[0].built_wgen, 13);
    }

    #[test]
    fn table_group_srv_only_mask_and_fresh_table_cross_stage_ready_skip() {
        use super::{FreshReader, FreshTable, TablePlan};
        use victory_shader::native::{ResourceType, RootType, UsedResource};

        let mk = |slot: u8, kind: ResourceType, off_dw: u32| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: off_dw,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        };

        // Group 0: CBV + aligned SRVs under slot 64 -> `srv_only_fast = true`.
        // Group 1: includes a UAV -> `srv_only_fast = false`.
        // Group 2: unaligned SRV dword offset -> `srv_only_fast = false`.
        // Group 3: SRV at slot 64 (>= 64) -> `srv_only_fast = false`.
        let plan = TablePlan::new(
            &[
                mk(0, ResourceType::Cbv, 0),
                mk(0, ResourceType::Srv, 8),
                mk(0, ResourceType::Srv, 24),
                mk(1, ResourceType::Srv, 8),
                mk(1, ResourceType::Uav, 16),
                mk(2, ResourceType::Srv, 12),
                mk(3, ResourceType::Srv, 64 * 8),
            ],
            &[],
        );
        assert!(plan.groups[0].srv_only_fast);
        assert_eq!(plan.groups[0].srv_only_mask, (1u64 << 1) | (1u64 << 3));
        assert!(!plan.groups[1].srv_only_fast);
        assert_eq!(plan.groups[1].srv_only_mask, 0);
        assert!(!plan.groups[2].srv_only_fast);
        assert!(!plan.groups[3].srv_only_fast);

        let mut ft = FreshTable {
            first: 100,
            words_off: 0,
            words_len: 4,
            has_deferred_cbv: false,
            has_rtas: false,
            uses_primary_in_place: true,
            primary_cbv_slot: 0,
            in_place_cbv_mask: 0,
            shadow_cbv_mask: 1u64 << 0,
            tex_epoch: 0,
            tlas_epoch: 0,
            tex_mask: 0,
            cbv_epoch: 1,
            shadow_cbv_wgen: 1,
            ready_len: 0,
            ready_overflow_head: u32::MAX,
            table_va: 0x1000,
            epoch: 0,
            ready0: FreshReader::default(),
            srv_ready_list_epoch: 0,
            srv_ready_write_epoch: 0,
            srv_ready_tested_depth: 0,
            srv_ready_gfx_mask: 0,
            srv_ready_gfx_depth_mask: 0,
            srv_ready_cs_mask: 0,
        };
        // (a) CBV sync guard: list cut (`cbv_epoch != cur_list_epoch`) or `GPU_WRITE_GEN`
        // change always triggers CBV sync BEFORE any SRV fast-path check; even with SRV
        // slots ready, a list cut invalidates SRV readiness too.
        ft.note_srv_ready(10, 5, 0x9000, false, (1 << 1) | (1 << 3), 1 << 3);
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, false, 1 << 1), Some(false));
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, false, (1 << 1) | (1 << 3)), Some(true));
        // CBV sync still needed when `cbv_epoch != 10` or `shadow_cbv_wgen != cur_wgen`.
        assert_ne!(ft.cbv_epoch, 10);
        assert!(ft.uses_primary_in_place && ft.shadow_cbv_mask != 0);

        // (b) Stage isolation: graphics-stage readiness (`compute = false`) MUST NOT skip
        // compute-stage (`compute = true`) SRV transition!
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, true, 1 << 1), None);
        assert_eq!(ft.srv_skip_mask(10, 5, 0x9000, true), 0);
        // Compute stage records its own readiness independently without clobbering graphics.
        ft.note_srv_ready(10, 5, 0x9000, true, 1 << 1, 0);
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, true, 1 << 1), Some(false));
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, true, (1 << 1) | (1 << 3)), None);
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, false, (1 << 1) | (1 << 3)), Some(true));

        // Graphics Stage 1 reading {1, 4} misses full skip, gets gfx skip_mask={1, 3}, merges {4}.
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, false, (1 << 1) | (1 << 4)), None);
        assert_eq!(ft.srv_skip_mask(10, 5, 0x9000, false), (1 << 1) | (1 << 3));
        ft.note_srv_ready(10, 5, 0x9000, false, 1 << 4, 0);
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, false, (1 << 1) | (1 << 4)), Some(false));
        // Compute stage still only has {1} (does NOT see graphics {4}).
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, true, 1 << 4), None);

        // (c) List cut (`list_epoch`), `write_epoch`, or `tested_depth` invalidates immediately.
        assert_eq!(ft.srv_ready_fast(11, 5, 0x9000, false, 1 << 1), None);
        assert_eq!(ft.srv_ready_fast(11, 5, 0x9000, true, 1 << 1), None);
        assert_eq!(ft.srv_ready_fast(10, 6, 0x9000, false, 1 << 1), None);
        assert_eq!(ft.srv_ready_fast(10, 5, 0xA000, false, 1 << 1), None);
        assert_eq!(ft.srv_skip_mask(11, 5, 0x9000, false), 0);
        assert_eq!(ft.srv_skip_mask(10, 6, 0x9000, true), 0);

        // (d) RTAS tables (`has_rtas == true`) NEVER fast-skip or record SRV readiness.
        ft.has_rtas = true;
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, false, 1 << 1), None);
        assert_eq!(ft.srv_ready_fast(10, 5, 0x9000, true, 1 << 1), None);
        assert_eq!(ft.srv_skip_mask(10, 5, 0x9000, false), 0);
        ft.note_srv_ready(12, 7, 0, true, 1 << 2, 0);
        assert_eq!(ft.srv_ready_fast(12, 7, 0, true, 1 << 2), None);

        // `VICTORY_W33_STAGE_SRV_FAST` defaults ON (`1`) with explicit `"0"` rollback.
        assert!(super::parse_w33_stage_srv_fast(None));
        assert!(super::parse_w33_stage_srv_fast(Some(std::ffi::OsStr::new("1"))));
        assert!(!super::parse_w33_stage_srv_fast(Some(std::ffi::OsStr::new("0"))));
        // Legacy `VICTORY_W32_SRV_SKIP` remains default OFF (`0`).
        assert!(!super::parse_w32_srv_skip(None));
        assert!(super::parse_w32_srv_skip(Some(std::ffi::OsStr::new("1"))));
        assert!(!super::parse_w32_srv_skip(Some(std::ffi::OsStr::new("0"))));
    }

    #[test]
    fn srv_readable_1024_and_cacheability_progressive_cooldown() {
        use super::{SRV_READABLE_SLOTS, TableCacheabilityTracker, note_srv_readable_in, srv_readable_hit_in};

        assert_eq!(SRV_READABLE_SLOTS, 1024);
        let mut cache = None;
        let w1 = [crate::descriptor::VIEW_TAG, 0x1000, 1];
        let w2 = [crate::descriptor::VIEW_TAG, 0x2000, 2];
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0x5000, 7, 3, 11, false), None);
        note_srv_readable_in(&mut cache, w1, 1, 0x5000, 7, 3, 11, false, true);
        note_srv_readable_in(&mut cache, w2, 1, 0x5000, 7, 3, 11, false, false);
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0x5000, 7, 3, 11, false), Some(true));
        assert_eq!(srv_readable_hit_in(&cache, w2, 1, 0x5000, 7, 3, 11, false), Some(false));
        // Stage isolation: graphics entry MUST NOT hit compute stage!
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0x5000, 7, 3, 11, true), None);
        note_srv_readable_in(&mut cache, w1, 1, 0, 7, 3, 11, true, false);
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0, 7, 3, 11, true), Some(false));
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0x5000, 7, 3, 11, false), Some(true));
        // Epoch bump invalidates both stages immediately.
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0x5000, 8, 3, 11, false), None);
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0, 8, 3, 11, true), None);
        // `texture_view_epoch` bump invalidates both stages immediately.
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0x5000, 7, 3, 12, false), None);
        assert_eq!(srv_readable_hit_in(&cache, w1, 1, 0, 7, 3, 12, true), None);

        // Progressive cooldown: 32 -> 128 -> 256 on consecutive ring-CBV miss streaks.
        let mut tracker = TableCacheabilityTracker::new();
        let tag = 0xCAFE_BABEu64;
        let ring = super::TBL_FLAG_HAS_CONSTANT | super::TBL_FLAG_HAS_RING_CBV;
        for _ in 0..TableCacheabilityTracker::MISS_THRESHOLD {
            tracker.note_miss(tag, true, false);
        }
        for _ in 0..TableCacheabilityTracker::COOLDOWN_INITIAL {
            assert!(tracker.should_bypass(tag, ring, true, true));
        }
        assert!(!tracker.should_bypass(tag, ring, true, true));
        tracker.note_miss(tag, true, false);
        for _ in 0..TableCacheabilityTracker::COOLDOWN_MID {
            assert!(tracker.should_bypass(tag, ring, true, true));
        }
        assert!(!tracker.should_bypass(tag, ring, true, true));
        tracker.note_miss(tag, true, false);
        for _ in 0..TableCacheabilityTracker::COOLDOWN_MAX {
            assert!(tracker.should_bypass(tag, ring, true, true));
        }
        assert!(!tracker.should_bypass(tag, ring, true, true));
        tracker.note_hit(tag);
        assert!(!tracker.should_bypass(tag, ring, true, true));
    }

    #[test]
    fn shared_frame_shard_read_only_fast_path_misses_and_same_frame_hits() {
        use super::{FrameTableEntry, FrameTableKey, SharedFrameShard, SharedReadOutcome, mask_for_n};
        let slab = crate::descriptor::host::Zone2Slab::new_for_test(9, 1000, 64, 1, None);
        let mut shard = SharedFrameShard::new();
        let mut words = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
        let w = [crate::descriptor::VIEW_TAG, 0x4000, crate::descriptor::PLACED << crate::descriptor::KIND_SHIFT];
        words[0].write(w);
        let key = FrameTableKey::new(9, 0, 1, 2, true, mask_for_n(1), 0x1111_2222);
        let miss_key = FrameTableKey::new(9, 0, 1, 2, true, mask_for_n(1), 0x9999_8888);
        let entry = FrameTableEntry {
            first: 1000,
            words_off: 0,
            words_len: 1,
            slab_idx: 0,
            slot_gen: 0,
            slab_gen: 1,
            checked_fg: 5,
            checked_sg: 7,
            shadows_off: 0,
            shadows_len: 0,
            tex_epoch: 0,
            tex_mask: 0,
            in_place_cbv_mask: 0,
            shadow_cbv_mask: 0,
            table_va: 0x8000,
            uses_primary_in_place: false,
            primary_cbv_slot: u8::MAX,
            has_non_inline_view: false,
            strict_sg: false,
            uses_list_views: false,
            has_rtas: false,
        };
        assert!(shard.insert(key, entry, &slab, &words, 1, 0, &[], 10, 9, 1, (0, 0), 0));

        // Miss resolves completely read-only (no write lock required).
        assert!(matches!(
            shard.lookup_read_only(&miss_key, &words, 1, 0, 10, 9, 1, (0, 0), 0, 5, 7, false, || 0),
            SharedReadOutcome::Miss
        ));
        // Same-frame hit with unchanged sg/fg resolves completely read-only.
        assert!(matches!(
            shard.lookup_read_only(&key, &words, 1, 0, 10, 9, 1, (0, 0), 0, 5, 7, false, || 0),
            SharedReadOutcome::Hit(e, _) if e.first == 1000
        ));
        // Advancing frame or shadow_gen escalates cleanly to NeedWrite to update metadata.
        assert!(matches!(
            shard.lookup_read_only(&key, &words, 1, 0, 11, 9, 1, (0, 0), 0, 5, 7, false, || 0),
            SharedReadOutcome::NeedWrite
        ));

        // Verify per-worker TLS `SharedHitMirror` serves repeat same-frame hits lock-free
        // and invalidates immediately on shadow_gen, frame advance, slab retirement, or clear().
        let mut mirror = super::SharedHitMirror::new();
        assert!(mirror.lookup(&key, &words, 1, 0, 10, 9, 1, (0, 0), 0, 5, 7, || 0).is_none());
        mirror.store(key, entry, &slab, &words, 1, 0, 10, 9, 1, (0, 0), 0);
        assert!(
            mirror
                .lookup(&key, &words, 1, 0, 10, 9, 1, (0, 0), 0, 5, 7, || 0)
                .is_some_and(|(e, _)| e.first == 1000)
        );
        // shadow_gen mismatch invalidates slot.
        assert!(mirror.lookup(&key, &words, 1, 0, 10, 9, 1, (0, 0), 0, 5, 8, || 0).is_none());
        // Re-store then advance frame -> clears mirror.
        mirror.store(key, entry, &slab, &words, 1, 0, 10, 9, 1, (0, 0), 0);
        assert!(mirror.lookup(&key, &words, 1, 0, 11, 9, 1, (0, 0), 0, 5, 7, || 0).is_none());
        // Re-store then retire slab -> invalidates immediately.
        mirror.store(key, entry, &slab, &words, 1, 0, 11, 9, 1, (0, 0), 0);
        slab.mark_retired(1);
        assert!(mirror.lookup(&key, &words, 1, 0, 11, 9, 1, (0, 0), 0, 5, 7, || 0).is_none());
        assert!(matches!(
            shard.lookup_read_only(&key, &words, 1, 0, 10, 9, 1, (0, 0), 0, 5, 8, false, || 0),
            SharedReadOutcome::NeedWrite
        ));
    }

    #[test]
    fn frame_table_cache_o1_slab_gen_invalidation_and_wraparound() {
        use super::{FrameTableCache, FrameTableEntry, FrameTableKey, mask_for_n};
        use crate::descriptor::host::Zone2Slab;

        let mut cache = FrameTableCache::new();
        let host_id = 777u64;
        assert_eq!(cache.sync_epochs(1, 24, host_id, 1, 1, (0, 0, 0), false, || 1), (0, 0));

        let inline_word = (crate::descriptor::CONSTANT << crate::descriptor::KIND_SHIFT) | 3;
        let mk_entry = |first: u32, slab_idx: u8, slab_gen: u64| FrameTableEntry {
            first,
            words_off: 0,
            words_len: 0,
            slab_idx,
            slot_gen: 0,
            slab_gen,
            checked_fg: 1,
            checked_sg: 1,
            shadows_off: 0,
            shadows_len: 0,
            tex_epoch: 0,
            tex_mask: 0,
            in_place_cbv_mask: 0,
            shadow_cbv_mask: 0,
            table_va: 0x10_0000,
            uses_primary_in_place: true,
            primary_cbv_slot: 0,
            has_non_inline_view: false,
            strict_sg: false,
            uses_list_views: false,
            has_rtas: false,
        };

        // 1. Allocate 3 separate slabs (len=1 each) and insert 1 entry per slab.
        let mut keys = Vec::new();
        let mut cws = Vec::new();
        let mut sidxs = Vec::new();
        for i in 0..3u32 {
            let recs = [[crate::descriptor::VIEW_TAG, 100 + i, inline_word]];
            let cw = make_cached_words(&recs);
            let key = FrameTableKey::new(host_id, 1 << 21, 1, 4, true, mask_for_n(1), hash_words_slice(&recs, 0));
            let (first, si, sg, _slab) = cache
                .alloc_slots(1, |_| Some(Zone2Slab::new_for_test(host_id, 10_000 + i * 64, 1, u64::from(i) + 1, None)))
                .unwrap();
            assert!(cache.insert(key, mk_entry(first, si, sg), &cw, 1, 0));
            keys.push(key);
            cws.push(cw);
            sidxs.push(si);
        }
        assert_eq!(cache.live_entries, 3);
        assert_eq!(cache.sweep_count, 0);

        // 2. Selective retirement of slab 1: O(popcount) bumps `slab_gens[1]` with ZERO `HashMap::retain`!
        let gen_before = cache.slab_gens[usize::from(sidxs[1])];
        let retired = cache.retire_slab_mask(1u64 << sidxs[1], || 10);
        assert_eq!(retired, 1);
        assert_eq!(
            cache.sweep_count, 0,
            "selective retire_slab_mask must be O(1) without HashMap::retain"
        );
        assert_eq!(cache.slab_gens[usize::from(sidxs[1])], gen_before.wrapping_add(1));
        assert_eq!(cache.live_entries, 2);

        // Slab 0 & slab 2 stay warm; slab 1 immediately misses in O(1) via `slot_gen != slab_gens[sidx]`.
        let mut sg_ev = false;
        assert!(cache.lookup(&keys[0], &cws[0], 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_some());
        assert!(cache.lookup(&keys[1], &cws[1], 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_none());
        assert!(cache.lookup(&keys[2], &cws[2], 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_some());

        // 3. Reusing slot `sidxs[1]` for a brand-new slab and re-inserting `keys[1]` works cleanly.
        let (first_re, si_re, sg_re, _slab_re) = cache
            .alloc_slots(1, |_| Some(Zone2Slab::new_for_test(host_id, 50_000, 1, 99, None)))
            .unwrap();
        assert_eq!(si_re, sidxs[1]);
        assert!(cache.insert(keys[1], mk_entry(first_re, si_re, sg_re), &cws[1], 1, 0));
        let (hit_re, _) = cache.lookup(&keys[1], &cws[1], 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).unwrap();
        assert_eq!(hit_re.first, 50_000);
        assert_eq!(cache.live_entries, 3);

        // 4. Generation wraparound (`u32::MAX -> 0`) triggers safety sweep so a stale entry
        //    can never falsely alias a wrapped generation counter!
        let idx0 = usize::from(sidxs[0]);
        cache.slab_gens[idx0] = u32::MAX;
        // Re-insert `keys[0]` at `slot_gen == u32::MAX`, then retire slab 0 to force wrap to `0`.
        let (f_wrap, si_wrap, sg_wrap, _) = cache
            .alloc_slots(1, |_| Some(Zone2Slab::new_for_test(host_id, 60_000, 1, 100, None)))
            .unwrap();
        let recs_w = [[crate::descriptor::VIEW_TAG, 999, inline_word]];
        let cw_w = make_cached_words(&recs_w);
        let key_w = FrameTableKey::new(host_id, 1 << 21, 1, 4, true, mask_for_n(1), hash_words_slice(&recs_w, 0));
        cache.slab_gens[usize::from(si_wrap)] = u32::MAX;
        assert!(cache.insert(key_w, mk_entry(f_wrap, si_wrap, sg_wrap), &cw_w, 1, 0));
        let sweeps_before_wrap = cache.sweep_count;
        assert_eq!(cache.retire_slab_mask(1u64 << si_wrap, || 20), 1);
        assert_eq!(cache.slab_gens[usize::from(si_wrap)], 0);
        assert_eq!(
            cache.sweep_count,
            sweeps_before_wrap + 1,
            "u32::MAX -> 0 generation wraparound must trigger safety sweep"
        );
        assert!(cache.lookup(&key_w, &cw_w, 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_none());
        // Sibling slabs 1 & 2 remain warm and valid after the wraparound sweep.
        assert!(cache.lookup(&keys[1], &cws[1], 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_some());
        assert!(cache.lookup(&keys[2], &cws[2], 1, 0, 1, 1, || 0, |_, _| true, &mut sg_ev).is_some());
    }

    #[test]
    fn state_bind_dirty_mask_and_consts_only_transitions() {
        use super::{
            BIND_DIRTY_ALL, BIND_DIRTY_CONSTS, BIND_DIRTY_EXTERNAL, BIND_DIRTY_PSO,
            BIND_DIRTY_TABLES, BIND_DIRTY_VIEWS, State,
        };

        let mut s = State::default();
        assert_eq!(s.bind_dirty, BIND_DIRTY_ALL);

        // Simulate post-bind clean state.
        s.bind_dirty = 0;

        // Setting the exact same pipeline is a no-op (keeps `bind_dirty == 0`).
        s.set_pipeline(std::ptr::null());
        assert_eq!(s.bind_dirty, 0);
        // Changing pipeline sets ONLY `BIND_DIRTY_PSO`.
        s.set_pipeline(0x1234 as crate::object::This);
        assert_eq!(s.bind_dirty, BIND_DIRTY_PSO);

        // Setting root constants sets ONLY `BIND_DIRTY_CONSTS`; repeating identical values leaves `0`.
        s.bind_dirty = 0;
        s.set_constants(false, 2, &[10, 20, 30], 0);
        assert_eq!(s.bind_dirty, BIND_DIRTY_CONSTS);
        s.bind_dirty = 0;
        s.set_constants(false, 2, &[10, 20, 30], 0);
        assert_eq!(s.bind_dirty, 0, "identical root constants must not dirty bind state");
        s.set_constants(false, 2, &[99], 1);
        assert_eq!(s.bind_dirty, BIND_DIRTY_CONSTS);

        // Setting a root view sets `BIND_DIRTY_VIEWS`; repeating same VA leaves `0`.
        s.bind_dirty = 0;
        s.set_view(false, 1, 0x2_0000_0000);
        assert_eq!(s.bind_dirty, BIND_DIRTY_VIEWS);
        s.bind_dirty = 0;
        s.set_view(false, 1, 0x2_0000_0000);
        assert_eq!(s.bind_dirty, 0);

        // Setting a descriptor table ALWAYS sets `BIND_DIRTY_TABLES` (even same handle).
        s.bind_dirty = 0;
        s.set_table(false, 0, 0x3_0000_0000);
        assert_eq!(s.bind_dirty, BIND_DIRTY_TABLES);
        s.bind_dirty = 0;
        s.set_table(false, 0, 0x3_0000_0000);
        assert_eq!(s.bind_dirty, BIND_DIRTY_TABLES);

        // Copy / external / plane pass / reset invalidate bind state cleanly.
        s.bind_dirty = 0;
        s.copied();
        assert_ne!(s.bind_dirty & BIND_DIRTY_EXTERNAL, 0);

        s.bind_dirty = 0;
        s.invalidate_plane_pass_state();
        assert_ne!(s.bind_dirty, 0);

        s.bind_dirty = 0;
        s.reset_preserving_capacity(std::ptr::null());
        assert_eq!(s.bind_dirty, BIND_DIRTY_ALL);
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

    #[test]
    fn fast_hash_words_match_branchless_flags_and_uninit_bind_containers() {
        use super::{
            FlatTables, StageTableUnion, TBL_FLAG_HAS_CONSTANT, TBL_FLAG_HAS_NON_INLINE,
            TBL_FLAG_HAS_RING_CBV, hash_table_records_masked_with_flags,
            hash_table_records_with_flags, merge_stage_table_union_uninit, push_active_words_into,
            record_word_flags, record_word_flags_raw, words_match_slice,
        };

        // 1. Exhaustive branchless `record_word_flags` vs fused `record_word_flags_raw` check.
        let tag = crate::descriptor::VIEW_TAG;
        let kshift = crate::descriptor::KIND_SHIFT;
        let ring_cbv = [tag, 0x1234_0000, (crate::descriptor::CONSTANT << kshift) | (4 << 15)];
        let zero_cbv = [tag, 0, crate::descriptor::CONSTANT << kshift];
        let high_cbv = [tag, 0x1234_0000, (crate::descriptor::CONSTANT << kshift) | 0x0001];
        let placed = [tag, 0xDEAD_BEEF, (crate::descriptor::PLACED << kshift) | 7];
        let other = [tag, 42, (crate::descriptor::CONSTANT.max(crate::descriptor::PLACED) + 1) << kshift];
        let nontag = [0u32, 0x1234_0000, crate::descriptor::CONSTANT << kshift];
        assert_eq!(record_word_flags(ring_cbv), TBL_FLAG_HAS_CONSTANT | TBL_FLAG_HAS_RING_CBV);
        assert_eq!(record_word_flags(zero_cbv), TBL_FLAG_HAS_CONSTANT);
        assert_eq!(record_word_flags(high_cbv), TBL_FLAG_HAS_CONSTANT);
        assert_eq!(record_word_flags(placed), 0);
        assert_eq!(record_word_flags(other), TBL_FLAG_HAS_NON_INLINE);
        assert_eq!(record_word_flags(nontag), 0);
        for &t in &[0u32, tag, tag ^ 1] {
            for &w1 in &[0u32, 1, 0x1234_5678, u32::MAX] {
                for kind in 0..4u32 {
                    for &lo in &[0u32, 1, 0x7FFF, 0x8000, 0x1_0000, 0x3FFF_8000] {
                        let w2 = (kind << kshift) | lo;
                        let ab = u64::from(t) | (u64::from(w1) << 32);
                        assert_eq!(
                            record_word_flags_raw(ab, w2),
                            record_word_flags([t, w1, w2]),
                            "mismatch for t={t:#x} w1={w1:#x} w2={w2:#x}"
                        );
                    }
                }
            }
        }

        // 2. 4-lane SSE4.2 `hash_table_records_with_flags`, `push_active_words_into`,
        //    and AVX2/word-at-a-time `words_match_slice` across odd/even sizes (0..=70).
        let mut table = [[0u32; 8]; 70];
        for (i, slot) in table.iter_mut().enumerate() {
            let w = match i % 4 {
                0 => [tag, (i as u32 + 1) << 8, (crate::descriptor::CONSTANT << kshift) | 1],
                1 => [tag, (i as u32 + 1) << 4, (crate::descriptor::PLACED << kshift) | 3],
                2 => [tag, (i as u32 + 1) << 8, crate::descriptor::CONSTANT << kshift],
                _ => [tag, i as u32, 0],
            };
            slot[0] = w[0];
            slot[1] = w[1];
            slot[2] = w[2];
        }
        let table_va = table.as_ptr() as u64;
        for &n in &[0u32, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 31, 32, 63, 64, 70] {
            let mut cached = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
            let (h1, flags1) = hash_table_records_with_flags(table_va, n, &mut cached);
            let cached_len = (n as usize).min(64);
            let mut arena = Vec::new();
            let (off, len) = push_active_words_into(&mut arena, &cached, cached_len, 0);
            assert_eq!(off, 0);
            assert_eq!(usize::from(len), cached_len);
            assert!(words_match_slice(&arena, &cached, cached_len, 0), "dense match n={n}");
            if cached_len > 0 {
                // Single-bit mismatch at first, middle, and last record must return false.
                for &flip_idx in &[0usize, cached_len / 2, cached_len - 1] {
                    for word_i in 0..3 {
                        arena[flip_idx][word_i] ^= 1;
                        assert!(
                            !words_match_slice(&arena, &cached, cached_len, 0),
                            "mismatch n={n} idx={flip_idx} w={word_i}"
                        );
                        arena[flip_idx][word_i] ^= 1;
                    }
                }
                // Mutating one record in the source table changes the 4-lane hash.
                let mut mutated = table;
                mutated[n as usize - 1][1] ^= 0x8000_0001;
                let mut cached2 = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
                let (h2, _) = hash_table_records_with_flags(mutated.as_ptr() as u64, n, &mut cached2);
                assert_ne!(h1, h2, "single-word flip at tail slot must alter hash for n={n}");
            }
            if n >= 4 {
                assert_eq!(
                    flags1,
                    TBL_FLAG_HAS_CONSTANT | TBL_FLAG_HAS_RING_CBV | TBL_FLAG_HAS_NON_INLINE
                );
            }
        }

        // 3. Sparse masked hash + match roundtrip.
        let mask = 0b1010_0101u64;
        let mut cached_s = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
        let (hs1, _) = hash_table_records_masked_with_flags(table_va, mask, &mut cached_s);
        let mut s_arena = Vec::new();
        let (_, slen) = push_active_words_into(&mut s_arena, &cached_s, 8, mask);
        assert_eq!(slen, 4);
        assert!(words_match_slice(&s_arena, &cached_s, 8, mask));
        s_arena[2][2] ^= 1;
        assert!(!words_match_slice(&s_arena, &cached_s, 8, mask));
        let mut mutated = table;
        mutated[7][2] ^= 1;
        let mut cached_s2 = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
        let (hs2, _) = hash_table_records_masked_with_flags(mutated.as_ptr() as u64, mask, &mut cached_s2);
        assert_ne!(hs1, hs2);

        // 3b. Order sensitivity (`[A, B] != [B, A]`) and trailing-zero length sensitivity (`[A, 0] != [A]`).
        let mut pair_ab = [[0u32; 8]; 2];
        pair_ab[0][..3].copy_from_slice(&[tag, 0x1111, 1]);
        pair_ab[1][..3].copy_from_slice(&[tag, 0x2222, 2]);
        let mut pair_ba = [[0u32; 8]; 2];
        pair_ba[0][..3].copy_from_slice(&[tag, 0x2222, 2]);
        pair_ba[1][..3].copy_from_slice(&[tag, 0x1111, 1]);
        let mut cw_ab = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
        let mut cw_ba = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; 64];
        let (h_ab, _) = hash_table_records_with_flags(pair_ab.as_ptr() as u64, 2, &mut cw_ab);
        let (h_ba, _) = hash_table_records_with_flags(pair_ba.as_ptr() as u64, 2, &mut cw_ba);
        assert_ne!(h_ab, h_ba, "swapped descriptor slots must hash differently");
        let mut zero_tail = [[0u32; 8]; 2];
        zero_tail[0][..3].copy_from_slice(&[tag, 0x1111, 1]);
        let (h_z1, _) = hash_table_records_with_flags(zero_tail.as_ptr() as u64, 1, &mut cw_ab);
        let (h_z2, _) = hash_table_records_with_flags(zero_tail.as_ptr() as u64, 2, &mut cw_ba);
        assert_ne!(h_z1, h_z2, "trailing zero slot must produce distinct hash");

        // 4. `FlatTables` (MaybeUninit inline + spill past 16) and `merge_stage_table_union_uninit`.
        let mut ft = FlatTables::new();
        for i in 0..20u8 {
            ft.push((i, u32::from(i) * 32));
        }
        assert_eq!(ft.len(), 20);
        assert_eq!(ft.slice(0, 3), &[(0, 0), (1, 32), (2, 64)]);
        assert_eq!(ft.slice(17, 20), &[(17, 544), (18, 576), (19, 608)]);

        let mut unions = [const { std::mem::MaybeUninit::<StageTableUnion>::uninit() }; 8];
        let mut ulen = 0usize;
        merge_stage_table_union_uninit(&mut unions, &mut ulen, 0x1000, 0x2000, 4, 0b0011, 0b0001, true);
        merge_stage_table_union_uninit(&mut unions, &mut ulen, 0x1000, 0x2000, 6, 0b1100, 0b0100, true);
        assert_eq!(ulen, 1);
        // SAFETY: `unions[0]` was initialized above.
        let u0 = unsafe { unions[0].assume_init() };
        assert_eq!((u0.n, u0.active_mask, u0.read_mask, u0.stage_count), (6, 0b1111, 0b0101, 2));
    }
}
