//! DXR 1.1 Hardware Ray Tracing (`RayQuery`) traversal-loop lifter for Xbox Series
//! GFX10 compute shaders (`image_bvh_intersect_ray` `0xe6` and `image_bvh64_intersect_ray` `0xe7`).
//!
//! Active ONLY when [`crate::emit::hwrt_shaders_enabled`] is true (`VICTORY_RT_MODE=hw`
//! or `VICTORY_HWRT_SHADERS=1`). When RT is off (default), this module is never invoked
//! and all RT-OFF shaders emit byte-exact identical DXIL with `TRANSLATOR_VERSION == 5`.
//!
//! Supported GTA VI GPURT traversal templates:
//! - **Template A (`image_bvh64_intersect_ray`, `0xe7`)**: per-lane LDS short-stack
//!   (`ds_wrxchg_rtn_b32`), `BvhNodes::Memory` whole-address-space descriptor.
//! - **Template B (`image_bvh_intersect_ray`, `0xe6`)**: 2-level TLAS+BLAS traversal
//!   with wave-coherent scalar stack (`s_bcnt1_i32_b32` / `ds_write2_b32`).
//! - **Static `Table` TLAS (`59/64` shaders)** -> 1-dword `USER_RTAS_SLOT` (`0x107`).
//! - **Dynamic `heap_index` TLAS (`5/64` `CS_TraceShadowRays_*`)** -> direct `HostHeap`
//!   Zone 0+1 RTAS SRV slot via `heap_index` (0 `VIEW_ADDRESSES` reads).
//! - **Post-hit triangle vertex fetch (`6/64` `CS_RaytraceVBuffer_*`, `0x43312210`)** ->
//!   rewritten to resident title VB/IB via `SLOT_RT_GEOM_TABLE` (`t252`), indexed by
//!   `blas_geom_base[CommittedInstanceIndex(207)] + CommittedGeometryIndex(209)`, plus
//!   `CommittedObjectToWorld3x4(188)`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{self, Inst, Program, Reg, Value};
use crate::native::{NativeProgram, ResourceType, RootType};
use crate::resource::{BvhNodes, MEMORY, Resources, Site};
use crate::structure::Structured;

/// Literal nibble map for `TRIANGLE_VERTICES` (`[[0,1,2],[1,3,2],[2,3,4],[2,4,0]]`)
/// emitted in all 6 GTA VI `CS_RaytraceVBuffer_*` post-hit vertex fetch shaders.
pub const TRIANGLE_VERTICES_MAGIC: u32 = 0x4331_2210;

/// Diagnostic env-var switch (`VICTORY_RT_LIFT=0|1`, default `true` when `VICTORY_RT_MODE=hw`).
/// Setting `VICTORY_RT_LIFT=0` disables `bvh_lift` so RT compute shaders fall back to the
/// software BVH path, isolating `bvh_lift` vs `rtas.rs` during live triage.
pub fn parse_rt_lift_enabled(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "false" | "off" | "no"))
}

pub fn rt_lift_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_rt_lift_enabled(std::env::var("VICTORY_RT_LIFT").ok().as_deref())
    })
}

/// Deterministic 64-bit FNV-1a hash of a shader's native GFX10 machine code (for diagnostic
/// bisection via `VICTORY_RT_LIFT_SKIP`).
pub fn code_hash_u64(code: &[u8]) -> u64 {
    code.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Parsed `VICTORY_RT_LIFT_SKIP` filter (`<csv>` of `all`/`*`, hex code-hash prefixes `>= 8` hex
/// chars, `len:<bytes>`, `#<ordinal>`, or `#<a>-<b>` inclusive ordinal ranges).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiftSkipFilter {
    pub skip_all: bool,
    pub hex_prefixes: Vec<String>,
    pub code_lens: Vec<usize>,
    pub ordinal_ranges: Vec<(usize, usize)>,
}

impl LiftSkipFilter {
    pub fn is_empty(&self) -> bool {
        !self.skip_all
            && self.hex_prefixes.is_empty()
            && self.code_lens.is_empty()
            && self.ordinal_ranges.is_empty()
    }

    pub fn matches(&self, code_hash: u64, code_len: usize, ordinal: usize) -> bool {
        self.matches_with_container_hash(None, code_hash, code_len, ordinal)
    }

    /// Like [`Self::matches`], also checking the logged 16-hex-char container BLAKE3 hash
    /// (from `victory-gpu/src/pipeline.rs` / DRED logs, e.g. `"6d7fe7745ab9c6d8"`) against
    /// `VICTORY_RT_LIFT_SKIP` hex prefixes so DRED hashes match directly.
    pub fn matches_with_container_hash(
        &self,
        container_hash: Option<&str>,
        code_hash: u64,
        code_len: usize,
        ordinal: usize,
    ) -> bool {
        if self.skip_all {
            return true;
        }
        if self.code_lens.contains(&code_len) {
            return true;
        }
        if self
            .ordinal_ranges
            .iter()
            .any(|&(lo, hi)| ordinal >= lo && ordinal <= hi)
        {
            return true;
        }
        if !self.hex_prefixes.is_empty() {
            if let Some(ch) = container_hash {
                let ch_lower = ch.trim().to_ascii_lowercase();
                if self
                    .hex_prefixes
                    .iter()
                    .any(|p| ch_lower.starts_with(p.as_str()))
                {
                    return true;
                }
            }
            let hex = format!("{code_hash:016x}");
            if self
                .hex_prefixes
                .iter()
                .any(|p| hex.starts_with(p.as_str()))
            {
                return true;
            }
        }
        false
    }
}

/// Pure parser for `VICTORY_RT_LIFT_SKIP`.
pub fn parse_rt_lift_skip(value: Option<&str>) -> LiftSkipFilter {
    let mut filter = LiftSkipFilter::default();
    let Some(raw) = value else {
        return filter;
    };
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let lower = tok.to_ascii_lowercase();
        if lower == "all" || lower == "*" {
            filter.skip_all = true;
        } else if let Some(rest) = lower.strip_prefix("len:") {
            if let Ok(n) = rest.parse::<usize>() {
                filter.code_lens.push(n);
            }
        } else if let Some(rest) = lower.strip_prefix('#') {
            if let Some((a, b)) = rest.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    filter.ordinal_ranges.push((lo.min(hi), lo.max(hi)));
                }
            } else if let Ok(idx) = rest.parse::<usize>() {
                filter.ordinal_ranges.push((idx, idx));
            }
        } else {
            let hex = lower.strip_prefix("0x").unwrap_or(&lower);
            if hex.len() >= 8 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                filter.hex_prefixes.push(hex.to_owned());
            }
        }
    }
    filter
}

fn lift_skip_filter() -> &'static LiftSkipFilter {
    static FILTER: OnceLock<LiftSkipFilter> = OnceLock::new();
    FILTER.get_or_init(|| {
        parse_rt_lift_skip(std::env::var("VICTORY_RT_LIFT_SKIP").ok().as_deref())
    })
}

thread_local! {
    /// Active logged container hash (first 16 hex chars of BLAKE3 from `victory-gpu`)
    /// during translation so `VICTORY_RT_LIFT_SKIP` matches DRED log hashes directly.
    static CURRENT_SHADER_HASH: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Runs `f` with the current thread's logged shader container hash set (RAII-restored even on panic),
/// allowing `VICTORY_RT_LIFT_SKIP` to match container BLAKE3 hashes from DRED logs directly.
pub fn with_shader_hash<R>(hash_hex: &str, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<String>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CURRENT_SHADER_HASH.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let prev = CURRENT_SHADER_HASH.with(|cell| cell.borrow_mut().replace(hash_hex.to_owned()));
    let _reset = Reset(prev);
    f()
}

/// Pure parser for `VICTORY_RT_MAX_DIST`: returns `Some(dist)` for a strictly positive
/// finite `f32`, and `None` when unset, empty, `"0"`, negative, non-finite (`NaN`/`inf`),
/// or unparseable (default disabled).
pub fn parse_rt_max_dist(value: Option<&str>) -> Option<f32> {
    let trimmed = value?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let dist = trimmed.parse::<f32>().ok()?;
    (dist.is_finite() && dist > 0.0).then_some(dist)
}

/// Canonical cache-key tag for an active `VICTORY_RT_MAX_DIST` (IEEE-754 hex bits so
/// `"120"` and `"120.0"` share one cache entry; returns `None` when disabled so default
/// HWRT and RT-OFF shader caches stay byte-identical).
pub fn rt_max_dist_cache_tag(value: Option<&str>) -> Option<String> {
    parse_rt_max_dist(value).map(|d| format!("{:08x}", d.to_bits()))
}

#[cfg(test)]
thread_local! {
    static TEST_RT_MAX_DIST: std::cell::Cell<Option<Option<f32>>> = const { std::cell::Cell::new(None) };
}

/// Active `VICTORY_RT_MAX_DIST` ray traversal distance cap in world units (`None` = disabled).
pub fn rt_max_dist() -> Option<f32> {
    #[cfg(test)]
    if let Some(ov) = TEST_RT_MAX_DIST.get() {
        return ov;
    }
    static CAP: OnceLock<Option<f32>> = OnceLock::new();
    *CAP.get_or_init(|| parse_rt_max_dist(std::env::var("VICTORY_RT_MAX_DIST").ok().as_deref()))
}

/// Runs `f` on this thread with `VICTORY_RT_MAX_DIST` explicitly overridden.
#[cfg(test)]
pub fn with_rt_max_dist<R>(cap: Option<f32>, f: impl FnOnce() -> R) -> R {
    let prev = TEST_RT_MAX_DIST.replace(Some(cap));
    let out = f();
    TEST_RT_MAX_DIST.set(prev);
    out
}

/// Pure parser for `VICTORY_RT_SKIP_FAR` (`0|1`, default `false`).
/// Enabled on `"1"`, `"true"`, `"yes"`, `"on"` (case-insensitive, trimmed).
pub fn parse_rt_skip_far(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

#[cfg(test)]
thread_local! {
    static TEST_RT_SKIP_FAR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether opt-in `VICTORY_RT_SKIP_FAR=1` skips secondary cascaded Far-TLAS `TraceRayInline`
/// regions in multi-region shaders (default `false`).
pub fn rt_skip_far() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_RT_SKIP_FAR.get() {
        return ov;
    }
    static SKIP: OnceLock<bool> = OnceLock::new();
    *SKIP.get_or_init(|| parse_rt_skip_far(std::env::var("VICTORY_RT_SKIP_FAR").ok().as_deref()))
}

/// Runs `f` on this thread with `VICTORY_RT_SKIP_FAR` explicitly overridden.
#[cfg(test)]
pub fn with_rt_skip_far<R>(skip: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_RT_SKIP_FAR.replace(Some(skip));
    let out = f();
    TEST_RT_SKIP_FAR.set(prev);
    out
}

/// Returns `true` if `VICTORY_RT_LIFT=0` or `VICTORY_RT_LIFT_SKIP` suppresses HWRT lifting for
/// this RT shader (falling back cleanly to the SW BVH path).
pub fn should_skip_lift(native: &NativeProgram) -> bool {
    if !rt_lift_enabled() {
        return true;
    }
    let filter = lift_skip_filter();
    if filter.is_empty() {
        return false;
    }
    static ORDINAL: AtomicUsize = AtomicUsize::new(0);
    let ord = ORDINAL.fetch_add(1, Ordering::Relaxed);
    CURRENT_SHADER_HASH.with(|cell| {
        let ch = cell.borrow();
        filter.matches_with_container_hash(ch.as_deref(), code_hash_u64(&native.code), native.code.len(), ord)
    })
}

/// How a lifted traversal region obtains its PC `HostHeap` RTAS SRV slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlasSource {
    /// Fixed-offset descriptor table entry (`59/64` GTA VI RT shaders):
    /// emitted as 1-dword `RootType::Other(USER_RTAS_SLOT)` (`0x107`).
    StaticTable {
        load_site: Site,
        slot: u8,
        dword: u32,
    },
    /// Dynamically indexed table/heap descriptor (`5/64` `CS_TraceShadowRays_*`):
    /// resolved via `Lower::heap_index(load_site, 0, false)` directly into Zone 0+1 RTAS SRV.
    DynamicHeap {
        load_site: Site,
    },
}

impl TlasSource {
    pub fn load_site(self) -> Site {
        match self {
            TlasSource::StaticTable { load_site, .. } | TlasSource::DynamicHeap { load_site } => {
                load_site
            }
        }
    }

    pub fn is_dynamic(self) -> bool {
        matches!(self, TlasSource::DynamicHeap { .. })
    }

    /// Whether two TLAS sources refer to the same descriptor slot/resource
    /// (treating duplicate static table loads of the same `(slot, dword)` as identical).
    pub fn same_resource(self, other: Self) -> bool {
        match (self, other) {
            (
                TlasSource::StaticTable {
                    slot: s1,
                    dword: d1,
                    ..
                },
                TlasSource::StaticTable {
                    slot: s2,
                    dword: d2,
                    ..
                },
            ) => s1 == s2 && d1 == d2,
            (
                TlasSource::DynamicHeap { load_site: a },
                TlasSource::DynamicHeap { load_site: b },
            ) => a == b,
            _ => false,
        }
    }
}

/// Which GPURT traversal template a lifted region matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateKind {
    /// `image_bvh64_intersect_ray` (`0xe7`).
    TemplateA,
    /// `image_bvh_intersect_ray` (`0xe6`).
    TemplateB,
}

/// Which DXIL 1.6 `RayQuery` committed value supplies a live-out or rewritten post-hit dword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommittedField {
    /// `CommittedStatus(184)`: `0` on miss, `1` (`COMMITTED_TRIANGLE_HIT`) on hit.
    Status,
    /// `select(status != 0, CommittedRayT(200), initial_t_max)`.
    RayT,
    /// `CommittedTriangleBarycentrics(194, comp)` (`0` = u, `1` = v).
    Barycentric(u8),
    /// `CommittedTriangleFrontFace(192)` encoded as Xbox GPURT `0xFE` (front) / `0xFF` (back).
    FrontFaceByte,
    /// `CommittedTriangleFrontFace(192)` as `1` / `0`.
    FrontFaceBool,
    /// `CommittedInstanceIndex(207)`.
    InstanceIndex,
    /// `CommittedInstanceID(208)` (low 24 bits).
    InstanceId,
    /// `CommittedGeometryIndex(209)` (shifted left by 8 when matching Xbox `tri_node+48 >> 8`).
    GeometryIndexShifted8,
    /// `CommittedGeometryIndex(209)`.
    GeometryIndex,
    /// `CommittedPrimitiveIndex(210)`.
    PrimitiveIndex,
    /// `CommittedInstanceContributionToHitGroupIndex(215)`.
    InstanceContribution,
    /// `CommittedObjectToWorld3x4(188, row, col)`.
    ObjectToWorld { row: u32, col: u8 },
    /// `CommittedWorldToObject3x4(189, row, col)`.
    WorldToObject { row: u32, col: u8 },
    /// Resident title VB/IB triangle vertex fetched via `SLOT_RT_GEOM_TABLE` (`t252`),
    /// `vertex` in `0..=2`, `comp` in `0..=2`.
    TriangleVertex { vertex: u8, comp: u8 },
    /// Constant `0` (used to elide Xbox BVH quantization header reads after `t252` unpacks vertices).
    ConstZero,
}

/// How a lifted `TraceRayInline` obtains its 8-bit `InstanceInclusionMask`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskSpec {
    Const(u32),
    Value(Value),
}

/// World-space ray parameters extracted for one lifted traversal region.
#[derive(Debug, Clone)]
pub struct RayInputs {
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub t_max: Value,
    pub t_min: Option<Value>,
    pub const_ray_flags: u32,
    pub dynamic_ray_flags: u32,
    pub instance_mask: MaskSpec,
}

/// One post-hit `MEMORY` load rewritten to committed `RayQuery` state or `t252` vertex fetch.
#[derive(Debug, Clone)]
pub struct PostHitRewrite {
    pub region_idx: usize,
    /// IR block where the multi-region merge PHI is placed (`site.0` when `site.0` itself is
    /// the merge block, or the nearest dominating merge block when `site.0` sits downstream of
    /// a two-TLAS cascade merge like `_WithFar` Near + Far). Ignored when `pred_regions.is_empty()`.
    pub merge_block: usize,
    /// When non-empty, `merge_block` merges post-hit control flow from multiple lifted regions
    /// (e.g. `_WithFar` Near + Far TLAS): maps each predecessor IR block of `merge_block` to the
    /// dominating region supplying its committed state (`None` -> miss default `0`).
    pub pred_regions: Vec<(usize, Option<usize>)>,
    pub site: Site,
    pub fields: Vec<CommittedField>,
}

/// How a lifted traversal region exits back to the surrounding shader CFG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionExit {
    /// Single post-loop exit block reached from `exit_pred`.
    Single { exit_block: usize, exit_pred: usize },
    /// Two distinct post-loop exits (hit vs miss); `merge_blk` branches on
    /// `CommittedStatus == COMMITTED_TRIANGLE_HIT`.
    HitMiss {
        hit_block: usize,
        hit_pred: usize,
        miss_block: usize,
        miss_pred: usize,
    },
    /// Traversal loop terminates directly via `s_endpgm` (zero post-loop exit blocks).
    Return,
}

impl RegionExit {
    pub fn matches_edge(self, pred: usize, target: usize) -> bool {
        match self {
            RegionExit::Single { exit_block, exit_pred } => {
                pred == exit_pred && target == exit_block
            }
            RegionExit::HitMiss {
                hit_block,
                hit_pred,
                miss_block,
                miss_pred,
            } => (pred == hit_pred && target == hit_block) || (pred == miss_pred && target == miss_block),
            RegionExit::Return => false,
        }
    }

    pub fn exit_blocks(self) -> Vec<usize> {
        match self {
            RegionExit::Single { exit_block, .. } => vec![exit_block],
            RegionExit::HitMiss { hit_block, miss_block, .. } => vec![hit_block, miss_block],
            RegionExit::Return => Vec::new(),
        }
    }
}

/// One lifted traversal region replacing an Xbox `image_bvh*` loop with DXIL 1.6 `RayQuery`.
#[derive(Debug, Clone)]
pub struct TraceRegion {
    pub id: usize,
    pub template: TemplateKind,
    pub tlas: TlasSource,
    /// Entry IR block of the traversal loop (where DXIL `RayQuery` is emitted).
    pub header: usize,
    /// All IR blocks belonging to the traversal loop (including inner BLAS loops).
    pub loop_blocks: HashSet<usize>,
    /// Post-loop exit target(s) and canonical predecessor edge(s).
    pub exit: RegionExit,
    /// All `image_bvh*` sites covered by this region.
    pub bvh_sites: Vec<Site>,
    /// World-space ray inputs (all SSA `Value`s defined strictly before `header`).
    pub ray: RayInputs,
    /// Live-out SSA values defined in `loop_blocks` -> committed `RayQuery` fields.
    pub live_outs: HashMap<Value, CommittedField>,
    /// Subset of `live_outs` whose IR register is `Reg::Scc` (`Val::Bit` in `lower.rs`).
    pub scc_live_outs: HashSet<Value>,
    /// Live-out SSA values unchanged across the loop -> pre-header SSA `Value`.
    pub passthroughs: HashMap<Value, Value>,
    /// Whether this region needs `SLOT_RT_GEOM_TABLE` (`t252`) resident triangle vertex fetch.
    pub needs_geom_table: bool,
    /// Whether `Proceed()` loop should commit non-opaque triangle hits (`CandidateType == 0`).
    pub commit_non_opaque: bool,
    /// Proven visibility/shadow-only region: consumes ONLY binary hit/miss (`CommittedStatus`)
    /// or pure boolean comparison on `CommittedRayT` (no world-pos reconstruction, float
    /// arithmetic, barycentrics, front-face, instance/geometry/primitive IDs, transforms, or
    /// `t252` vertex fetches), enabling RDNA2 `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` (`0x04`).
    pub visibility_only: bool,
    /// Secondary cascaded Far-TLAS region in a multi-region shader (strictly dominated by an
    /// earlier region tracing a distinct TLAS, e.g. `_WithFar` Near -> Far cascade).
    /// Skipped immediately as `COMMITTED_NOTHING` only when `VICTORY_RT_SKIP_FAR=1` is set.
    pub is_secondary_far_cascade: bool,
}

/// Complete lifting plan produced by [`analyze`] for one compute program.
#[derive(Debug, Clone, Default)]
pub struct LiftPlan {
    pub regions: Vec<TraceRegion>,
    /// TLAS descriptor loads rewritten to `USER_RTAS_SLOT` (`0x107`) or direct `heap_index`.
    pub tlas_loads: HashMap<Site, TlasSource>,
    /// `TLAS_VA + 0x30` header loads (`global_load_dword` / `s_load_dword`) elided to
    /// `select(tlas_slot != 0, 1, 0)` -> maps `header_load_site -> tlas_load_site`.
    pub elided_header_loads: HashMap<Site, Site>,
    /// Maps `region.header -> region_idx`.
    pub region_by_header: HashMap<usize, usize>,
    /// IR blocks inside lifted traversal loops skipped during lowering (all `loop_blocks` except `header`).
    pub skipped_blocks: HashSet<usize>,
    /// Post-hit `MEMORY` loads rewritten to `RayQuery` committed fields or `t252` vertices.
    pub post_hit_rewrites: HashMap<Site, PostHitRewrite>,
    /// Dead/elided `MEMORY` loads (e.g., `BLAS_hdr + 60`, `tri_node + 60`) producing `0`.
    pub elided_memory_loads: HashSet<Site>,
}

impl LiftPlan {
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }
}

/// Definition site of an SSA `Value`.
#[derive(Debug, Clone, Copy)]
enum Def {
    Input,
    Phi(usize, usize),
    Inst(usize, usize),
}

struct Analyzer<'a> {
    p: &'a Program,
    #[allow(dead_code)]
    st: &'a Structured,
    res: &'a Resources,
    defs: HashMap<Value, Def>,
    rpo: Vec<usize>,
    idom: Vec<usize>,
    /// Candidate TLAS descriptor load sites -> `TlasSource`.
    candidate_tlas: HashMap<Site, TlasSource>,
    /// Forward SSA taint from candidate TLAS descriptor loads -> originating `load_site`.
    tlas_taint: HashMap<Value, Site>,
    /// Blocks whose non-PHI instructions read each SSA value (including lane-guard old values).
    inst_read_blocks: HashMap<Value, Vec<usize>>,
    /// Non-PHI instruction sites reading each SSA value as a true source operand
    /// (via `ir::operand_reads`, excluding lane-guard destination overwrites).
    op_inst_uses: HashMap<Value, Vec<Site>>,
    /// `(pred_block, phi_block)` edges where a PHI in `phi_block` reads each SSA value.
    phi_read_edges: HashMap<Value, Vec<(usize, usize)>>,
    /// `(phi_block, phi_idx)` sites reading each SSA value.
    phi_uses: HashMap<Value, Vec<(usize, usize)>>,
    /// Blocks whose `_f32`/`_f16` instructions read each SSA value as a true source operand.
    float_read_blocks: HashMap<Value, Vec<usize>>,
    /// Blocks where a `v_cmp_*_u32` compares each SSA value against `0xFE` (front-face).
    front_face_cmp_blocks: HashMap<Value, Vec<usize>>,
    /// Blocks containing `TRIANGLE_VERTICES_MAGIC` (`0x43312210`).
    vbuf_magic_blocks: HashSet<usize>,
    /// Per block, instruction indices of `MEMORY`-backed `global_load_*` / `s_load_*`.
    memory_load_insts: HashMap<usize, Vec<usize>>,
}

impl<'a> Analyzer<'a> {
    fn new(
        p: &'a Program,
        st: &'a Structured,
        res: &'a Resources,
        native: &'a NativeProgram,
    ) -> Self {
        let scalar_map: HashMap<Site, crate::resource::Address> =
            res.scalar.iter().copied().collect();
        let mut defs = HashMap::new();
        let mut inst_read_blocks: HashMap<Value, Vec<usize>> = HashMap::new();
        let mut op_inst_uses: HashMap<Value, Vec<Site>> = HashMap::new();
        let mut phi_read_edges: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        let mut float_read_blocks: HashMap<Value, Vec<usize>> = HashMap::new();
        let mut front_face_cmp_blocks: HashMap<Value, Vec<usize>> = HashMap::new();
        let mut vbuf_magic_blocks: HashSet<usize> = HashSet::new();
        let mut memory_load_insts: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(_, v) in &p.inputs {
            defs.insert(v, Def::Input);
        }
        for (b, blk) in p.blocks.iter().enumerate() {
            for (i, phi) in blk.phis.iter().enumerate() {
                defs.insert(phi.value, Def::Phi(b, i));
                for (&pred, &arg) in blk.preds.iter().zip(&phi.args) {
                    phi_read_edges.entry(arg).or_default().push((pred, b));
                    phi_uses.entry(arg).or_default().push((b, i));
                }
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, Def::Inst(b, i));
                }
                let name = inst.name();
                let is_float = name.contains("_f32") || name.contains("_f16");
                let is_ff_cmp = matches!(name, "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32")
                    && matches!(
                        &inst.fields,
                        Fields::Valu(vf) if vf.src.iter().any(|op| inline_or_literal_u32(op) == Some(0xFE))
                    );
                let op_regs = ir::operand_reads(p, inst);
                for &(r, v) in &inst.reads {
                    let rb = inst_read_blocks.entry(v).or_default();
                    if rb.last() != Some(&b) {
                        rb.push(b);
                    }
                    if op_regs.contains(&r) {
                        let ou = op_inst_uses.entry(v).or_default();
                        if ou.last() != Some(&(b, i)) {
                            ou.push((b, i));
                        }
                        if is_float {
                            let fb = float_read_blocks.entry(v).or_default();
                            if fb.last() != Some(&b) {
                                fb.push(b);
                            }
                        }
                        if is_ff_cmp {
                            let cb = front_face_cmp_blocks.entry(v).or_default();
                            if cb.last() != Some(&b) {
                                cb.push(b);
                            }
                        }
                    }
                }
                let has_magic = match &inst.fields {
                    Fields::Sop { src, .. } => src
                        .iter()
                        .any(|op| inline_or_literal_u32(op) == Some(TRIANGLE_VERTICES_MAGIC)),
                    Fields::Valu(vf) => vf
                        .src
                        .iter()
                        .any(|op| inline_or_literal_u32(op) == Some(TRIANGLE_VERTICES_MAGIC)),
                    _ => false,
                };
                if has_magic {
                    vbuf_magic_blocks.insert(b);
                }
                if (name.starts_with("global_load_") || name.starts_with("s_load_"))
                    && scalar_map.get(&(b, i)).is_some_and(|a| a.param == MEMORY)
                {
                    memory_load_insts.entry(b).or_default().push(i);
                }
            }
        }
        let order = ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (n, &b) in order.iter().enumerate() {
            rpo[b] = n;
        }
        let idom = ir::idoms(&p.blocks, &order, &rpo);

        // Identify all candidate TLAS descriptor loads (`s_load_dwordx2`/`x4` on a 32-byte-aligned
        // Table or ResourceHeap slot that is NOT used as a regular buffer/image descriptor).
        let mut used_as_desc = HashSet::new();
        for d in &res.descriptors {
            for leaf in d.source.leaves() {
                if let crate::resource::Source::Loaded { load, .. } = leaf {
                    used_as_desc.insert(*load);
                }
            }
        }
        let mut candidate_tlas = HashMap::new();
        for &(site, addr) in &res.scalar {
            if addr.param >= native.layout.len() || used_as_desc.contains(&site) {
                continue;
            }
            let inst = &p.blocks[site.0].insts[site.1];
            if !matches!(inst.name(), "s_load_dwordx4" | "s_load_dwordx2") {
                continue;
            }
            if addr.offset % 32 != 0 {
                continue;
            }
            let rp = native.layout[addr.param];
            match rp.root {
                RootType::Table if addr.dynamic.is_none() => {
                    let dword = addr.offset / 4;
                    let used = native
                        .used
                        .iter()
                        .filter(|u| {
                            u.root == RootType::Table
                                && u.user_data == rp.user_data
                                && u.table_offset_dwords <= dword
                        })
                        .max_by_key(|u| u.table_offset_dwords);
                    let ok = used.is_none_or(|u| {
                        u.dwords == 4 && matches!(u.kind, ResourceType::Srv | ResourceType::Uav)
                    });
                    if ok {
                        candidate_tlas.insert(
                            site,
                            TlasSource::StaticTable {
                                load_site: site,
                                slot: rp.slot,
                                dword,
                            },
                        );
                    }
                }
                RootType::Table | RootType::ResourceHeap => {
                    candidate_tlas.insert(site, TlasSource::DynamicHeap { load_site: site });
                }
                _ => {}
            }
        }

        // Propagate TLAS taint forward through address-manipulation instructions and PHIs.
        let mut tlas_taint: HashMap<Value, Site> = HashMap::new();
        for &site in candidate_tlas.keys() {
            let inst = &p.blocks[site.0].insts[site.1];
            if let Fields::Smem {
                data: Some(Operand::Scalar { code, .. }),
                ..
            } = inst.fields
            {
                for k in 0..2u8 {
                    if let Some(v) = inst.write(Reg::S(code + k)) {
                        tlas_taint.insert(v, site);
                    }
                }
            }
        }
        for _ in 0..16 {
            let mut changed = false;
            for blk in &p.blocks {
                for phi in &blk.phis {
                    if tlas_taint.contains_key(&phi.value) {
                        continue;
                    }
                    if let Some(src) = phi.args.iter().find_map(|a| tlas_taint.get(a).copied()) {
                        tlas_taint.insert(phi.value, src);
                        changed = true;
                    }
                }
                for inst in &blk.insts {
                    let name = inst.name();
                    let propagates = matches!(
                        name,
                        "s_mov_b32"
                            | "s_mov_b64"
                            | "s_and_b32"
                            | "s_and_b64"
                            | "s_or_b32"
                            | "s_or_b64"
                            | "s_lshr_b32"
                            | "s_lshr_b64"
                            | "s_lshl_b32"
                            | "s_lshl_b64"
                            | "s_add_u32"
                            | "s_addc_u32"
                            | "s_add_i32"
                            | "s_cselect_b32"
                            | "v_mov_b32"
                            | "v_and_b32"
                            | "v_or_b32"
                            | "v_lshrrev_b32"
                            | "v_lshrrev_b64"
                            | "v_lshlrev_b32"
                            | "v_lshlrev_b64"
                            | "v_add_co_u32"
                            | "v_add_co_ci_u32"
                            | "v_add_nc_u32"
                            | "v_cndmask_b32"
                            | "v_readfirstlane_b32"
                            | "v_readlane_b32"
                    );
                    if !propagates {
                        continue;
                    }
                    let src = inst
                        .reads
                        .iter()
                        .filter(|(r, _)| !matches!(r, Reg::S(c) if *c >= 106))
                        .find_map(|(_, v)| tlas_taint.get(v).copied());
                    if let Some(src) = src {
                        for &(r, w) in &inst.writes {
                            if !matches!(r, Reg::Scc | Reg::S(106..=127))
                                && tlas_taint.insert(w, src).is_none()
                            {
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        Self {
            p,
            st,
            res,
            defs,
            rpo,
            idom,
            candidate_tlas,
            tlas_taint,
            inst_read_blocks,
            op_inst_uses,
            phi_read_edges,
            phi_uses,
            float_read_blocks,
            front_face_cmp_blocks,
            vbuf_magic_blocks,
            memory_load_insts,
        }
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.rpo.get(a).copied().unwrap_or(usize::MAX) == usize::MAX
            || self.rpo.get(b).copied().unwrap_or(usize::MAX) == usize::MAX
        {
            return false;
        }
        loop {
            if b == a {
                return true;
            }
            let next = self.idom[b];
            if next == b || next == usize::MAX {
                return false;
            }
            b = next;
        }
    }

    fn def_block(&self, v: Value) -> Option<usize> {
        match self.defs.get(&v).copied()? {
            Def::Input => Some(0),
            Def::Phi(b, _) | Def::Inst(b, _) => Some(b),
        }
    }

    /// Computes all natural loops keyed by loop header block -> set of blocks in the loop.
    fn natural_loops(&self) -> HashMap<usize, HashSet<usize>> {
        let mut loops: HashMap<usize, HashSet<usize>> = HashMap::new();
        for (latch, blk) in self.p.blocks.iter().enumerate() {
            if self.rpo[latch] == usize::MAX {
                continue;
            }
            for succ in blk.exit.successors() {
                if self.dominates(succ, latch) {
                    let body = loops.entry(succ).or_default();
                    body.insert(succ);
                    let mut stack = Vec::new();
                    if body.insert(latch) {
                        stack.push(latch);
                    }
                    while let Some(cur) = stack.pop() {
                        for &pred in &self.p.blocks[cur].preds {
                            if self.rpo[pred] != usize::MAX && body.insert(pred) {
                                stack.push(pred);
                            }
                        }
                    }
                }
            }
        }
        loops
    }

    /// Whether `body` contains any non-LDS side-effecting store/atomic (meaning it is an outer
    /// shading/accumulation loop rather than a pure BVH traversal loop).
    fn has_external_side_effect(&self, body: &HashSet<usize>) -> bool {
        for &b in body {
            for inst in &self.p.blocks[b].insts {
                let n = inst.name();
                if matches!(inst.fields, Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. })
                    && (n.contains("store") || n.contains("atomic"))
                {
                    return true;
                }
                if matches!(inst.fields, Fields::Smem { .. }) && n.contains("store") {
                    return true;
                }
            }
        }
        false
    }

    /// Resolves a value used inside `loop_blocks` back to a value defined strictly before `header`.
    fn resolve_preheader_value(&self, start: Value, loop_blocks: &HashSet<usize>) -> Option<Value> {
        let mut cur = start;
        let mut seen = HashSet::new();
        while seen.insert(cur) {
            let b = self.def_block(cur)?;
            if !loop_blocks.contains(&b) {
                return Some(cur);
            }
            match self.defs.get(&cur).copied()? {
                Def::Input => return Some(cur),
                Def::Phi(pb, pi) => {
                    let phi = &self.p.blocks[pb].phis[pi];
                    // Prefer an incoming value from outside `loop_blocks`.
                    let mut outside: Option<Value> = None;
                    for (&pred, &arg) in self.p.blocks[pb].preds.iter().zip(&phi.args) {
                        if !loop_blocks.contains(&pred) {
                            outside = Some(arg);
                            break;
                        }
                    }
                    if let Some(arg) = outside {
                        cur = arg;
                    } else if let Some(&arg) = phi.args.iter().find(|&&a| a != cur && !seen.contains(&a)) {
                        cur = arg;
                    } else {
                        return None;
                    }
                }
                Def::Inst(ib, ii) => {
                    let inst = &self.p.blocks[ib].insts[ii];
                    match inst.name() {
                        "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                            let next = inst
                                .reads
                                .iter()
                                .find(|(r, v)| {
                                    !matches!(r, Reg::S(106..=127) | Reg::Scc)
                                        && inst.write(*r) != Some(*v)
                                })
                                .map(|(_, v)| *v)?;
                            cur = next;
                        }
                        "v_cndmask_b32" | "s_cselect_b32" => {
                            // Pick the source operand that resolves outside the loop (e.g. world ray restore on `v26 == 4`).
                            let candidates: Vec<Value> = match &inst.fields {
                                Fields::Valu(v) => v
                                    .src
                                    .iter()
                                    .take(2)
                                    .filter_map(|op| operand_value(inst, op))
                                    .collect(),
                                Fields::Sop { src, .. } => src
                                    .iter()
                                    .take(2)
                                    .filter_map(|op| operand_value(inst, op))
                                    .collect(),
                                _ => Vec::new(),
                            };
                            if let Some(ext) = candidates
                                .iter()
                                .copied()
                                .find(|&v| self.def_block(v).is_some_and(|db| !loop_blocks.contains(&db)))
                            {
                                return Some(ext);
                            }
                            if let Some(next) = candidates.into_iter().find(|&v| !seen.contains(&v)) {
                                cur = next;
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
            }
        }
        None
    }

    /// Finds true `TLAS_VA + 0x30` (`root_node_ptr`) header loads (`global_load_dword` or
    /// `s_load_dword`) whose address is computed directly from a candidate TLAS descriptor VA
    /// (`TLAS_VA | 48` / `TLAS_VA + 48` with alignment masks and moves only — NEVER matching
    /// post-hit `inst_node + 48` or `tri_node + 48` loads that add a dynamic node offset).
    fn find_header_loads(&self) -> HashMap<Site, Site> {
        let mut out = HashMap::new();
        for &(site, addr) in &self.res.scalar {
            if addr.param != MEMORY {
                continue;
            }
            let inst = &self.p.blocks[site.0].insts[site.1];
            let name = inst.name();
            if name != "global_load_dword" && name != "s_load_dword" {
                continue;
            }
            let (addr_lo, inst_off) = match &inst.fields {
                Fields::Flat {
                    addr: Some(Operand::Vector { reg, .. }),
                    offset,
                    ..
                } => (inst.read(Reg::V(*reg)), i32::from(*offset)),
                Fields::Smem {
                    base: Operand::Scalar { code, .. },
                    offset,
                    ..
                } => (inst.read(Reg::S(*code)), *offset),
                _ => continue,
            };
            let Some(lo_val) = addr_lo else { continue };
            if let Some(tlas_site) =
                self.direct_tlas_header_source(lo_val, inst_off == 48, 12, &mut HashSet::new())
            {
                out.insert(site, tlas_site);
            }
        }
        out
    }

    /// Walks `v` strictly through direct unary/constant-offset address ops back to a
    /// `candidate_tlas` load, returning `Some(tlas_site)` only when an explicit `+ 48` / `| 48`
    /// offset was applied directly to `TLAS_VA` (rejecting any two-register add such as
    /// `TLAS_VA + inst_ptr` or `BLAS_VA + tri_ptr`).
    fn direct_tlas_header_source(
        &self,
        v: Value,
        saw_48: bool,
        depth: u32,
        seen: &mut HashSet<Value>,
    ) -> Option<Site> {
        if depth == 0 || !seen.insert(v) {
            return None;
        }
        match self.defs.get(&v).copied()? {
            Def::Input => None,
            Def::Phi(pb, pi) => {
                let mut found: Option<Site> = None;
                for &arg in &self.p.blocks[pb].phis[pi].args {
                    if arg == v {
                        continue;
                    }
                    let mut branch_seen = seen.clone();
                    let Some(s) =
                        self.direct_tlas_header_source(arg, saw_48, depth - 1, &mut branch_seen)
                    else {
                        return None;
                    };
                    match found {
                        None => found = Some(s),
                        Some(prev) if prev == s => {}
                        Some(_) => return None,
                    }
                }
                found
            }
            Def::Inst(b, i) => {
                if self.candidate_tlas.contains_key(&(b, i)) {
                    return saw_48.then_some((b, i));
                }
                let inst = &self.p.blocks[b].insts[i];
                let srcs: &[Operand] = match &inst.fields {
                    Fields::Valu(vf) => &vf.src,
                    Fields::Sop { src, .. } => src,
                    _ => return None,
                };
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32" => {
                        let sv = srcs.first().and_then(|op| operand_value(inst, op))?;
                        self.direct_tlas_header_source(sv, saw_48, depth - 1, seen)
                    }
                    "s_and_b32" | "v_and_b32" | "s_and_b64" | "s_lshr_b64" | "s_lshl_b64"
                    | "s_lshr_b32" | "s_lshl_b32" | "v_lshrrev_b64" | "v_lshlrev_b64"
                    | "v_lshrrev_b32" | "v_lshlrev_b32" => {
                        let pair = &srcs[..srcs.len().min(2)];
                        let regs: Vec<Value> = pair
                            .iter()
                            .filter_map(|op| operand_value(inst, op))
                            .collect();
                        if regs.len() != 1 || !pair.iter().any(|op| inline_or_literal_u32(op).is_some())
                        {
                            return None;
                        }
                        self.direct_tlas_header_source(regs[0], saw_48, depth - 1, seen)
                    }
                    "s_or_b32" | "s_add_u32" | "s_add_i32" | "v_or_b32" | "v_add_nc_u32"
                    | "v_add_co_u32" => {
                        let pair = &srcs[..srcs.len().min(2)];
                        let regs: Vec<Value> = pair
                            .iter()
                            .filter_map(|op| operand_value(inst, op))
                            .collect();
                        let imm = pair.iter().find_map(inline_or_literal_u32)?;
                        if regs.len() != 1 {
                            return None;
                        }
                        let next_48 = match imm {
                            48 => true,
                            0 => saw_48,
                            _ => return None,
                        };
                        self.direct_tlas_header_source(regs[0], next_48, depth - 1, seen)
                    }
                    _ => None,
                }
            }
        }
    }

    /// Determines the `TlasSource` used by a traversal region's `bvh_sites` and `loop_blocks`.
    fn find_region_tlas(
        &self,
        bvh_sites: &[Site],
        loop_blocks: &HashSet<usize>,
        header_loads: &HashMap<Site, Site>,
    ) -> Option<TlasSource> {
        // 1. Check `image_bvh*` `rsrc[0]` and `addr[0]` directly via `tlas_taint`.
        for &site in bvh_sites {
            let inst = &self.p.blocks[site.0].insts[site.1];
            if let Fields::Image { rsrc, addr, .. } = &inst.fields {
                if let Operand::Scalar { code, .. } = *rsrc {
                    if let Some(v) = inst.read(Reg::S(code)) {
                        if let Some(&tlas_site) = self.tlas_taint.get(&v) {
                            return self.candidate_tlas.get(&tlas_site).copied();
                        }
                    }
                }
                for a in addr.iter().take(2) {
                    if let Operand::Vector { reg, .. } = *a {
                        if let Some(v) = inst.read(Reg::V(reg)) {
                            if let Some(&tlas_site) = self.tlas_taint.get(&v) {
                                return self.candidate_tlas.get(&tlas_site).copied();
                            }
                        }
                    }
                }
            }
        }
        // 2. Check any instruction inside `loop_blocks` reading a TLAS-tainted value.
        for &b in loop_blocks {
            for inst in &self.p.blocks[b].insts {
                for &(_, v) in &inst.reads {
                    if let Some(&tlas_site) = self.tlas_taint.get(&v) {
                        return self.candidate_tlas.get(&tlas_site).copied();
                    }
                }
            }
        }
        // 3. Fallback: nearest dominating `header_load` (`TLAS_VA + 0x30`) or sole candidate TLAS.
        let header = *loop_blocks.iter().min_by_key(|&&b| self.rpo[b])?;
        let dom_tlas = header_loads
            .iter()
            .filter(|&(&(hb, _), _)| self.dominates(hb, header))
            .max_by_key(|&(&(hb, hi), _)| (self.rpo[hb], hi))
            .and_then(|(_, &ts)| self.candidate_tlas.get(&ts).copied());
        if dom_tlas.is_some() {
            return dom_tlas;
        }
        if self.candidate_tlas.len() == 1 {
            return self.candidate_tlas.values().next().copied();
        }
        None
    }

    /// Extracts any compile-time static DXR triangle cull flag (`CULL_BACK_FACING_TRIANGLES`
    /// `0x10` or `CULL_FRONT_FACING_TRIANGLES` `0x20`) from AMD GPURT's per-instance flag packer
    /// inside `loop_blocks`:
    ///
    /// GPURT encodes the per-instance signed cull multiplier in bits `[3:2]` of the instance-state
    /// word via:
    ///   `v_mul_i32_i24 tmp, Const(K), inst_cull_sign`  (`K = +1` -> cull back, `-1` -> cull front, `0` -> none)
    ///   `v_and_b32 tmp, 3, tmp` (or `v_and_or_b32 tmp, 3, ...`)
    ///   `v_lshlrev_b32 tmp, 2, tmp`
    ///   `v_bfi_b32 state, 0x3C, tmp, prev`
    ///
    /// Returns `0` conservatively if any packer site uses a non-constant multiplier or if multiple
    /// sites inside `loop_blocks` disagree.
    fn detect_static_cull_flag(&self, loop_blocks: &HashSet<usize>) -> u32 {
        use crate::emit::shader::ray_flags;

        let mut detected: Option<u32> = None;
        for &b in loop_blocks {
            let insts = &self.p.blocks[b].insts;
            for inst in insts {
                if inst.name() != "v_bfi_b32" {
                    continue;
                }
                let Fields::Valu(vf) = &inst.fields else {
                    continue;
                };
                if vf.src.len() < 3 || inline_or_literal_u32(&vf.src[0]) != Some(0x3C) {
                    continue;
                }
                let Some(shifted_v) = operand_value(inst, &vf.src[1]) else {
                    return 0;
                };
                let Some(Def::Inst(sb, si)) = self.defs.get(&shifted_v).copied() else {
                    return 0;
                };
                let sh_inst = &self.p.blocks[sb].insts[si];
                if sh_inst.name() != "v_lshlrev_b32" {
                    return 0;
                }
                let Fields::Valu(sh_vf) = &sh_inst.fields else {
                    return 0;
                };
                if sh_vf.src.len() < 2 || inline_or_literal_u32(&sh_vf.src[0]) != Some(2) {
                    return 0;
                }
                let Some(mut cur_v) = operand_value(sh_inst, &sh_vf.src[1]) else {
                    return 0;
                };

                // Unwrap `v_or_b32(opaque_flags, masked)` -> `v_and_b32(3, mul)` OR `v_and_or_b32(mul, 3, opaque_flags)`.
                let mut mul_v: Option<Value> = None;
                for _ in 0..3 {
                    let Some(Def::Inst(db, di)) = self.defs.get(&cur_v).copied() else {
                        break;
                    };
                    let d_inst = &self.p.blocks[db].insts[di];
                    let Fields::Valu(dvf) = &d_inst.fields else {
                        break;
                    };
                    match d_inst.name() {
                        "v_and_or_b32"
                            if dvf.src.len() >= 2
                                && (inline_or_literal_u32(&dvf.src[0]) == Some(3)
                                    || inline_or_literal_u32(&dvf.src[1]) == Some(3)) =>
                        {
                            let other = if inline_or_literal_u32(&dvf.src[0]) == Some(3) {
                                &dvf.src[1]
                            } else {
                                &dvf.src[0]
                            };
                            mul_v = operand_value(d_inst, other);
                            break;
                        }
                        "v_and_b32"
                            if dvf.src.len() >= 2
                                && (inline_or_literal_u32(&dvf.src[0]) == Some(3)
                                    || inline_or_literal_u32(&dvf.src[1]) == Some(3)) =>
                        {
                            let other = if inline_or_literal_u32(&dvf.src[0]) == Some(3) {
                                &dvf.src[1]
                            } else {
                                &dvf.src[0]
                            };
                            mul_v = operand_value(d_inst, other);
                            break;
                        }
                        "v_or_b32" if dvf.src.len() >= 2 => {
                            // Pick the vector operand carrying the masked `v_and_b32(3, _)` value.
                            let next = dvf
                                .src
                                .iter()
                                .filter_map(|op| operand_value(d_inst, op))
                                .find(|&v| {
                                    matches!(
                                        self.defs.get(&v),
                                        Some(Def::Inst(xb, xi))
                                            if self.p.blocks[*xb].insts[*xi].name() == "v_and_b32"
                                    )
                                });
                            if let Some(nv) = next {
                                cur_v = nv;
                                continue;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                let Some(mv) = mul_v else {
                    return 0;
                };
                let Some(Def::Inst(mb, mi)) = self.defs.get(&mv).copied() else {
                    return 0;
                };
                let m_inst = &self.p.blocks[mb].insts[mi];
                if m_inst.name() != "v_mul_i32_i24" {
                    return 0;
                }
                let Fields::Valu(mvf) = &m_inst.fields else {
                    return 0;
                };
                let k = mvf.src.iter().find_map(inline_or_literal_u32);
                let flag = match k {
                    Some(0) => 0,
                    Some(1) => ray_flags::CULL_BACK_FACING_TRIANGLES,
                    Some(u32::MAX) => ray_flags::CULL_FRONT_FACING_TRIANGLES,
                    _ => return 0,
                };
                match detected {
                    None => detected = Some(flag),
                    Some(prev) if prev == flag => {}
                    Some(_) => return 0,
                }
            }
        }
        detected.unwrap_or(0)
    }

    /// Checks whether a traversal loop terminates immediately on first hit (`ACCEPT_FIRST_HIT`),
    /// applies static triangle face culling (`CULL_BACK_FACING` / `CULL_FRONT_FACING`),
    /// uses non-opaque alpha-test inside `loop_blocks`, and extracts any constant `InstanceInclusionMask`.
    fn inspect_loop_flags(&self, loop_blocks: &HashSet<usize>) -> (u32, u32, MaskSpec, bool) {
        use crate::emit::shader::ray_flags;
        let mut has_alpha_test_load = false;
        let mut instance_mask = MaskSpec::Const(0xFF);
        let mut sets_state_zero_on_hit = false;

        for &b in loop_blocks {
            let insts = &self.p.blocks[b].insts;
            let is_tri_hit_block = insts.iter().any(|i| i.name() == "v_rcp_f32")
                && insts
                    .iter()
                    .any(|i| matches!(i.name(), "v_mul_legacy_f32" | "v_mul_f32"))
                && insts.iter().any(|i| i.name() == "v_cmp_lt_f32");

            for (ii, inst) in insts.iter().enumerate() {
                let n = inst.name();
                if matches!(inst.fields, Fields::Image { .. }) && !n.starts_with("image_bvh") {
                    has_alpha_test_load = true;
                }
                // Detect instance mask literal `0x??00_0000` in `s_and_b32` / `v_and_b32` (e.g. `0xd5000000` in tmplB.s:234).
                if n == "s_and_b32" {
                    if let Fields::Sop { src, .. } = &inst.fields {
                        for op in src {
                            if let Some(k) = inline_or_literal_u32(op) {
                                if k != 0 && (k & 0x00FF_FFFF) == 0 && (k >> 24) != 0x80 && (k >> 24) != 0xC0 {
                                    let m = k >> 24;
                                    if m != 0 {
                                        instance_mask = MaskSpec::Const(m);
                                    }
                                }
                            }
                        }
                    }
                }
                // Template A shadow trace sets traversal state `0` on hit (`v_cndmask_b32 v26, 0, 3, vcc_lo`),
                // and Template B first-hit traces set state `0` in the triangle-hit commit block
                // (`v_cndmask_b32 v_state, 3, 0, hit_mask`) sharing the exact hit-commit predicate `hit_mask`.
                if n == "v_cndmask_b32" {
                    if let Fields::Valu(vf) = &inst.fields {
                        if vf.src.len() >= 2
                            && inline_or_literal_u32(&vf.src[0]) == Some(0)
                            && inline_or_literal_u32(&vf.src[1]) == Some(3)
                        {
                            sets_state_zero_on_hit = true;
                        } else if is_tri_hit_block
                            && vf.src.len() >= 3
                            && inline_or_literal_u32(&vf.src[0]) == Some(3)
                            && inline_or_literal_u32(&vf.src[1]) == Some(0)
                        {
                            if let Some(cond_v) = operand_value(inst, &vf.src[2]) {
                                let shares_commit_cond = insts.iter().enumerate().any(|(oj, oinst)| {
                                    oj != ii
                                        && oinst.name() == "v_cndmask_b32"
                                        && matches!(
                                            &oinst.fields,
                                            Fields::Valu(ovf)
                                                if ovf.src.len() >= 3
                                                    && operand_value(oinst, &ovf.src[2]) == Some(cond_v)
                                        )
                                });
                                if shares_commit_cond {
                                    sets_state_zero_on_hit = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Always force opaque triangles and skip procedural AABBs in hardware traversal:
        // our lifted `RayQuery` has no procedural intersection shader and unconditionally commits
        // triangles, so `FORCE_OPAQUE | SKIP_PROCEDURAL_PRIMITIVES` is semantically identical
        // while eliminating 256-iteration shader-side `Proceed()` candidate loops (which caused
        // 2.0s TDRs on `6d7fe7745ab9c6d8`'s 6 non-opaque regions on RX 6800).
        let _ = has_alpha_test_load;
        let mut const_flags = ray_flags::FORCE_OPAQUE
            | ray_flags::SKIP_PROCEDURAL_PRIMITIVES
            | self.detect_static_cull_flag(loop_blocks);
        if sets_state_zero_on_hit {
            const_flags |= ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        }
        (const_flags, const_flags, instance_mask, false)
    }

    /// Extracts world-space ray inputs from the outer `image_bvh*` instruction of a region.
    fn extract_ray_inputs(
        &self,
        outer_bvh: Site,
        loop_blocks: &HashSet<usize>,
    ) -> Result<RayInputs, &'static str> {
        let inst = &self.p.blocks[outer_bvh.0].insts[outer_bvh.1];
        let wide = inst.name() == "image_bvh64_intersect_ray";
        let Fields::Image { addr, .. } = &inst.fields else {
            return Err("bvh_lift: non-image bvh site");
        };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let expected = if wide { 12 } else { 11 };
        if regs.len() != expected {
            return Err("bvh_lift: unexpected image_bvh operand count");
        }
        let base = if wide { 2 } else { 1 };
        let read_pre = |idx: usize| -> Result<Value, &'static str> {
            let v = inst
                .read(Reg::V(regs[idx]))
                .ok_or("bvh_lift: unread ray operand")?;
            self.resolve_preheader_value(v, loop_blocks)
                .ok_or("bvh_lift: ray operand not resolvable before traversal loop")
        };
        let t_max = read_pre(base)?;
        let origin = [read_pre(base + 1)?, read_pre(base + 2)?, read_pre(base + 3)?];
        let direction = [read_pre(base + 4)?, read_pre(base + 5)?, read_pre(base + 6)?];
        let (const_ray_flags, dynamic_ray_flags, instance_mask, _) =
            self.inspect_loop_flags(loop_blocks);
        Ok(RayInputs {
            origin,
            direction,
            t_max,
            t_min: None,
            const_ray_flags,
            dynamic_ray_flags,
            instance_mask,
        })
    }

    /// Classifies live-out SSA values of `loop_blocks` (post-hit `MEMORY` rewrites are assigned
    /// in a separate cross-region pass in [`analyze`] once all regions' loop bodies are known).
    fn classify_outputs(
        &self,
        outer_bvh: Site,
        loop_blocks: &HashSet<usize>,
        exit_blocks: &[usize],
        ray: &RayInputs,
    ) -> (
        HashMap<Value, CommittedField>,
        HashSet<Value>,
        HashMap<Value, Value>,
    ) {
        let mut live_outs = HashMap::new();
        let mut scc_live_outs = HashSet::new();
        let mut passthroughs = HashMap::new();

        // Collect all SSA values defined inside `loop_blocks` that are read outside `loop_blocks`
        // using precomputed use indices (O(|loop_defs|), avoiding full-program rescans on 72-loop shaders).
        let mut used_outside: HashSet<Value> = HashSet::new();
        let mut is_scc_val: HashSet<Value> = HashSet::new();
        for &b in loop_blocks {
            let blk = &self.p.blocks[b];
            for phi in &blk.phis {
                if matches!(phi.reg, Reg::S(c) if c == crate::ir::EXEC || c == crate::ir::EXEC + 1) {
                    continue;
                }
                let v = phi.value;
                if self.is_used_outside(v, loop_blocks) {
                    used_outside.insert(v);
                    if phi.reg == Reg::Scc {
                        is_scc_val.insert(v);
                    }
                }
            }
            for inst in &blk.insts {
                for &(r, v) in &inst.writes {
                    if matches!(r, Reg::S(c) if c == crate::ir::EXEC || c == crate::ir::EXEC + 1) {
                        continue;
                    }
                    if self.is_used_outside(v, loop_blocks) {
                        used_outside.insert(v);
                        if r == Reg::Scc {
                            is_scc_val.insert(v);
                        }
                    }
                }
            }
        }

        // Identify the `t_max` SSA chain (the register/value feeding `image_bvh`'s `extent` operand).
        let outer_inst = &self.p.blocks[outer_bvh.0].insts[outer_bvh.1];
        let wide = outer_inst.name() == "image_bvh64_intersect_ray";
        let mut extent_vals = HashSet::new();
        if let Fields::Image { addr, .. } = &outer_inst.fields {
            let mut regs = Vec::new();
            for a in addr {
                if let Operand::Vector { reg, dwords } = *a {
                    regs.extend((0..dwords).map(|k| reg + k));
                }
            }
            let ext_idx = if wide { 2 } else { 1 };
            if let Some(&ext_reg) = regs.get(ext_idx) {
                if let Some(v) = outer_inst.read(Reg::V(ext_reg)) {
                    extent_vals.insert(v);
                    // Also collect any values written to `ext_reg` inside `loop_blocks`.
                    for &b in loop_blocks {
                        for phi in &self.p.blocks[b].phis {
                            if phi.reg == Reg::V(ext_reg) {
                                extent_vals.insert(phi.value);
                            }
                        }
                        for inst in &self.p.blocks[b].insts {
                            if let Some(w) = inst.write(Reg::V(ext_reg)) {
                                extent_vals.insert(w);
                            }
                        }
                    }
                }
            }
        }

        // Collect values produced by `v_mul_legacy_f32` / `v_mul_f32` of `bvh_res[2]` / `bvh_res[3]`
        // with `rcp(bvh_res[1])` for barycentrics. Raw `bvh_res[2..3]` are also box-node child
        // pointers pushed onto the traversal stack, so only seed barycentric taint after the
        // floating-point multiply by `rcp(denom)` (never taint raw `bvh_res_d2`/`d3` through PHIs).
        let mut bary_u_vals = HashSet::new();
        let mut bary_v_vals = HashSet::new();
        let mut bvh_res_d2 = HashSet::new();
        let mut bvh_res_d3 = HashSet::new();
        for &b in loop_blocks {
            for inst in &self.p.blocks[b].insts {
                if inst.name().starts_with("image_bvh") {
                    if let Fields::Image {
                        data: Operand::Vector { reg, .. },
                        ..
                    } = inst.fields
                    {
                        if let Some(v) = inst.write(Reg::V(reg + 2)) {
                            bvh_res_d2.insert(v);
                        }
                        if let Some(v) = inst.write(Reg::V(reg + 3)) {
                            bvh_res_d3.insert(v);
                        }
                    }
                }
            }
        }
        // Seed barycentric values strictly from triangle `v_mul*_f32(bvh_res[2|3], rcp)`.
        for &b in loop_blocks {
            for inst in &self.p.blocks[b].insts {
                if matches!(inst.name(), "v_mul_legacy_f32" | "v_mul_f32") {
                    let reads_u = inst.reads.iter().any(|(_, v)| bvh_res_d2.contains(v));
                    let reads_v = inst.reads.iter().any(|(_, v)| bvh_res_d3.contains(v));
                    if reads_u && !reads_v {
                        for &(r, w) in &inst.writes {
                            if !matches!(r, Reg::Scc | Reg::S(106..=127)) {
                                bary_u_vals.insert(w);
                            }
                        }
                    } else if reads_v && !reads_u {
                        for &(r, w) in &inst.writes {
                            if !matches!(r, Reg::Scc | Reg::S(106..=127)) {
                                bary_v_vals.insert(w);
                            }
                        }
                    }
                }
            }
        }
        // Propagate only confirmed multiplied barycentrics through PHIs, moves, and cndmasks
        // (checking only value operands, never the condition mask).
        for _ in 0..6 {
            for &b in loop_blocks {
                for phi in &self.p.blocks[b].phis {
                    if phi.args.iter().any(|a| bary_u_vals.contains(a))
                        && !phi.args.iter().any(|a| bary_v_vals.contains(a))
                    {
                        bary_u_vals.insert(phi.value);
                    }
                    if phi.args.iter().any(|a| bary_v_vals.contains(a))
                        && !phi.args.iter().any(|a| bary_u_vals.contains(a))
                    {
                        bary_v_vals.insert(phi.value);
                    }
                }
                for inst in &self.p.blocks[b].insts {
                    let val_reads: Vec<Value> = match (inst.name(), &inst.fields) {
                        ("v_cndmask_b32", Fields::Valu(vf)) => vf
                            .src
                            .iter()
                            .take(2)
                            .filter_map(|op| operand_value(inst, op))
                            .collect(),
                        ("v_mov_b32", _) => inst
                            .reads
                            .iter()
                            .filter(|(r, rv)| {
                                !matches!(r, Reg::S(106..=127) | Reg::Scc)
                                    && inst.write(*r) != Some(*rv)
                            })
                            .map(|(_, rv)| *rv)
                            .collect(),
                        _ => continue,
                    };
                    let reads_u = val_reads.iter().any(|v| bary_u_vals.contains(v));
                    let reads_v = val_reads.iter().any(|v| bary_v_vals.contains(v));
                    if reads_u && !reads_v {
                        for &(r, w) in &inst.writes {
                            if !matches!(r, Reg::Scc | Reg::S(106..=127)) {
                                bary_u_vals.insert(w);
                            }
                        }
                    } else if reads_v && !reads_u {
                        for &(r, w) in &inst.writes {
                            if !matches!(r, Reg::Scc | Reg::S(106..=127)) {
                                bary_v_vals.insert(w);
                            }
                        }
                    }
                }
            }
        }

        // Classify each live-out value.
        let loop_already_afh = (ray.dynamic_ray_flags
            & crate::emit::shader::ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH)
            != 0;
        for &v in &used_outside {
            if let Some(pre) = self.is_loop_passthrough(v, loop_blocks) {
                passthroughs.insert(v, pre);
                continue;
            }
            // Any live-out that only feeds dead PHIs (zero transitive instruction reads outside
            // `loop_blocks`) can be bound to constant 0 with zero `Committed*` getter pressure.
            if self.is_dead_outside(v, loop_blocks) {
                live_outs.insert(v, CommittedField::ConstZero);
                if is_scc_val.contains(&v) {
                    scc_live_outs.insert(v);
                }
                continue;
            }
            let is_front_face = self
                .front_face_cmp_blocks
                .get(&v)
                .is_some_and(|bs| bs.iter().any(|b| !loop_blocks.contains(b)));
            let field = if extent_vals.contains(&v) {
                if loop_already_afh && !self.has_true_operand_read_outside(v, loop_blocks) {
                    CommittedField::ConstZero
                } else {
                    CommittedField::RayT
                }
            } else if bary_u_vals.contains(&v) {
                CommittedField::Barycentric(0)
            } else if bary_v_vals.contains(&v) {
                CommittedField::Barycentric(1)
            } else if is_front_face {
                CommittedField::FrontFaceByte
            } else if self.is_float_used_outside(v, loop_blocks) {
                // Float live-out not in barycentrics -> committed ray T.
                CommittedField::RayT
            } else {
                // Integer hit-status / hit-node-ptr live-out (`0` = miss, non-zero = hit).
                CommittedField::Status
            };
            live_outs.insert(v, field);
            if is_scc_val.contains(&v) {
                scc_live_outs.insert(v);
            }
        }

        // Also check `ray.t_max` if updated directly via a PHI in any exit block where one arm is
        // from `loop_blocks` and the other arm is `ray.t_max`.
        for &exit_block in exit_blocks {
            for phi in &self.p.blocks[exit_block].phis {
                let has_tmax_outside = self.p.blocks[exit_block]
                    .preds
                    .iter()
                    .zip(&phi.args)
                    .any(|(&pred, &arg)| !loop_blocks.contains(&pred) && arg == ray.t_max);
                if has_tmax_outside {
                    for (&pred, &arg) in self.p.blocks[exit_block].preds.iter().zip(&phi.args) {
                        if loop_blocks.contains(&pred)
                            && used_outside.contains(&arg)
                            && !self.is_dead_outside(arg, loop_blocks)
                            && !(loop_already_afh
                                && !self.has_true_operand_read_outside(arg, loop_blocks))
                        {
                            passthroughs.remove(&arg);
                            live_outs.insert(arg, CommittedField::RayT);
                        }
                    }
                }
            }
        }

        (live_outs, scc_live_outs, passthroughs)
    }

    /// Checks whether `v` is purely a loop-invariant pass-through of one pre-header SSA `Value`.
    fn is_loop_passthrough(&self, start: Value, loop_blocks: &HashSet<usize>) -> Option<Value> {
        let mut work = vec![start];
        let mut seen = HashSet::new();
        let mut external: Option<Value> = None;
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            let def = self.defs.get(&v).copied()?;
            let is_external = match def {
                Def::Input => true,
                Def::Phi(b, _) | Def::Inst(b, _) => !loop_blocks.contains(&b),
            };
            if is_external {
                match external {
                    None => external = Some(v),
                    Some(prev) if prev == v => {}
                    Some(_) => return None,
                }
                continue;
            }
            match def {
                Def::Phi(pb, pi) => {
                    for &arg in &self.p.blocks[pb].phis[pi].args {
                        work.push(arg);
                    }
                }
                Def::Inst(ib, ii) => {
                    let inst = &self.p.blocks[ib].insts[ii];
                    if matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                        if let Some(src) = inst
                            .reads
                            .iter()
                            .find(|(r, rv)| {
                                !matches!(r, Reg::S(106..=127) | Reg::Scc) && inst.write(*r) != Some(*rv)
                            })
                            .map(|(_, rv)| *rv)
                        {
                            work.push(src);
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
                Def::Input => unreachable!(),
            }
        }
        external
    }

    /// Whether `v` (defined inside `loop_blocks`) is read outside `loop_blocks`
    /// (including by downstream PHIs whose incoming predecessor is outside `loop_blocks`).
    fn is_used_outside(&self, v: Value, loop_blocks: &HashSet<usize>) -> bool {
        if let Some(bs) = self.inst_read_blocks.get(&v) {
            if bs.iter().any(|b| !loop_blocks.contains(b)) {
                return true;
            }
        }
        if let Some(edges) = self.phi_read_edges.get(&v) {
            if edges
                .iter()
                .any(|&(_pred, phi_b)| !loop_blocks.contains(&phi_b))
            {
                return true;
            }
        }
        false
    }

    /// Whether `v` is consumed by a floating-point instruction outside `loop_blocks`.
    fn is_float_used_outside(&self, v: Value, loop_blocks: &HashSet<usize>) -> bool {
        self.float_read_blocks
            .get(&v)
            .is_some_and(|bs| bs.iter().any(|b| !loop_blocks.contains(b)))
    }

    /// Returns `true` iff `v` has ZERO transitive instruction reads (even lane-guard reads)
    /// outside `loop_blocks` (i.e. only feeds dead PHIs).
    fn is_dead_outside(&self, start: Value, loop_blocks: &HashSet<usize>) -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(bs) = self.inst_read_blocks.get(&v) {
                if bs.iter().any(|b| !loop_blocks.contains(b)) {
                    return false;
                }
            }
            if let Some(pus) = self.phi_uses.get(&v) {
                for &(pb, pi) in pus {
                    if !loop_blocks.contains(&pb) {
                        work.push(self.p.blocks[pb].phis[pi].value);
                    }
                }
            }
        }
        true
    }

    /// Returns `true` iff a post-hit rewritten destination dword `dv` (written by `def_inst`) is
    /// provably dead: either it has zero transitive reads at all, OR it has zero true source-operand
    /// reads and zero PHI uses and every non-PHI read is a lane-guard overwrite under the exact same
    /// `Reg::S(EXEC)` SSA value (`select(G, new, select(G, load, old)) == select(G, new, old)`).
    fn is_dead_post_hit_value(&self, def_inst: &Inst, dv: Value) -> bool {
        let empty = HashSet::new();
        if self.is_dead_outside(dv, &empty) {
            return true;
        }
        if self.op_inst_uses.get(&dv).is_some_and(|v| !v.is_empty())
            || self.phi_uses.get(&dv).is_some_and(|v| !v.is_empty())
        {
            return false;
        }
        let Some(def_exec) = def_inst.read(Reg::S(crate::ir::EXEC)) else {
            return false;
        };
        self.inst_read_blocks.get(&dv).is_none_or(|bs| {
            bs.iter().all(|&rb| {
                self.p.blocks[rb].insts.iter().all(|u| {
                    if !u.reads.iter().any(|&(_, rv)| rv == dv) {
                        return true;
                    }
                    u.read(Reg::S(crate::ir::EXEC)) == Some(def_exec)
                })
            })
        })
    }

    /// Returns `true` iff `v` reaches at least one true source-operand read (`ir::operand_reads`)
    /// outside `loop_blocks` through PHIs and pure register moves.
    fn has_true_operand_read_outside(&self, start: Value, loop_blocks: &HashSet<usize>) -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(ius) = self.op_inst_uses.get(&v) {
                if ius.iter().any(|&(b, _)| !loop_blocks.contains(&b)) {
                    return true;
                }
            }
            if let Some(pus) = self.phi_uses.get(&v) {
                for &(pb, pi) in pus {
                    if !loop_blocks.contains(&pb) {
                        work.push(self.p.blocks[pb].phis[pi].value);
                    }
                }
            }
        }
        false
    }

    /// Returns `true` iff every transitive true source-operand read of `start` outside
    /// `loop_blocks` (through PHIs and pure register moves `v_mov_b32`/`s_mov_b32`/
    /// `v_readfirstlane_b32`) is strictly a comparison instruction (`v_cmp_*`, `s_cmp_*`,
    /// `v_cmpx_*`) — proving `RayT` is used ONLY as a boolean hit/visibility predicate
    /// (never for float arithmetic, world-position reconstruction, or memory/buffer stores).
    fn ray_t_is_boolean_cmp_only(&self, start: Value, loop_blocks: &HashSet<usize>) -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(pus) = self.phi_uses.get(&v) {
                for &(pb, pi) in pus {
                    if !loop_blocks.contains(&pb) {
                        work.push(self.p.blocks[pb].phis[pi].value);
                    }
                }
            }
            if let Some(ius) = self.op_inst_uses.get(&v) {
                for &(ib, ii) in ius {
                    if loop_blocks.contains(&ib) {
                        continue;
                    }
                    let inst = &self.p.blocks[ib].insts[ii];
                    let nm = inst.name();
                    if matches!(nm, "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32") {
                        for &(wr, wv) in &inst.writes {
                            if !matches!(wr, Reg::Scc | Reg::S(106..=127)) {
                                work.push(wv);
                            }
                        }
                        continue;
                    }
                    if !(nm.starts_with("v_cmp") || nm.starts_with("s_cmp")) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Returns `true` iff `plan.regions[region_idx]` consumes ONLY binary hit/miss visibility
    /// (`CommittedField::Status` / `CommittedField::ConstZero`) OR `CommittedField::RayT` values
    /// proven by [`Self::ray_t_is_boolean_cmp_only`] to feed only boolean comparisons (zero
    /// closest-hit attributes, zero `t252` vertex fetches, zero float arithmetic/world-pos uses).
    fn is_boolean_ray_t_visibility_region(&self, plan: &LiftPlan, region_idx: usize) -> bool {
        let region = &plan.regions[region_idx];
        if region.needs_geom_table {
            return false;
        }
        let is_vis_field = |f: CommittedField| {
            matches!(f, CommittedField::Status | CommittedField::ConstZero)
        };
        for rw in plan.post_hit_rewrites.values() {
            let touches = rw.region_idx == region_idx
                || rw
                    .pred_regions
                    .iter()
                    .any(|&(_, r)| r == Some(region_idx));
            if touches && !rw.fields.iter().copied().all(is_vis_field) {
                return false;
            }
        }
        for (&v, &f) in &region.live_outs {
            match f {
                CommittedField::Status | CommittedField::ConstZero => {}
                CommittedField::RayT => {
                    if !self.ray_t_is_boolean_cmp_only(v, &region.loop_blocks) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    /// Classifies a post-hit `MEMORY` load by its constant byte offset (`+0/+16/+32/+48/+52/+56/+60/+64/+80/+96`).
    fn classify_post_hit_memory_load(
        &self,
        b: usize,
        _i: usize,
        inst: &Inst,
    ) -> Option<Vec<CommittedField>> {
        let name = inst.name();
        let n = match name {
            "global_load_dword" | "s_load_dword" => 1usize,
            "global_load_dwordx2" | "s_load_dwordx2" => 2,
            "global_load_dwordx3" => 3,
            "global_load_dwordx4" | "s_load_dwordx4" => 4,
            _ => return None,
        };
        let (addr_lo, inst_off) = match &inst.fields {
            Fields::Flat {
                addr: Some(Operand::Vector { reg, .. }),
                offset,
                ..
            } => (inst.read(Reg::V(*reg)), i32::from(*offset)),
            Fields::Smem {
                base: Operand::Scalar { code, .. },
                offset,
                ..
            } => (inst.read(Reg::S(*code)), *offset),
            _ => return None,
        };
        let off = if inst_off != 0 {
            inst_off as u32
        } else {
            addr_lo.and_then(|v| self.const_byte_offset(v)).unwrap_or(0)
        };
        match (n, off) {
            // `inst_node + 0 / +16 / +32`: `CommittedObjectToWorld3x4(188)` rows 0..2.
            (4, 0) => Some((0..4).map(|col| CommittedField::ObjectToWorld { row: 0, col }).collect()),
            (4, 16) => Some((0..4).map(|col| CommittedField::ObjectToWorld { row: 1, col }).collect()),
            (4, 32) => Some((0..4).map(|col| CommittedField::ObjectToWorld { row: 2, col }).collect()),
            // `inst_node + 64 / +80 / +96`: `CommittedWorldToObject3x4(189)` rows 0..2.
            (4, 64) => Some((0..4).map(|col| CommittedField::WorldToObject { row: 0, col }).collect()),
            (4, 80) => Some((0..4).map(|col| CommittedField::WorldToObject { row: 1, col }).collect()),
            (4, 96) => Some((0..4).map(|col| CommittedField::WorldToObject { row: 2, col }).collect()),
            // `tri_node + 48` (followed by `>> 8`) -> `CommittedGeometryIndex(209)`,
            // else `inst_node + 48` -> `CommittedInstanceID(208)`.
            (1, 48) => {
                let dst = inst.writes.first().map(|w| w.1);
                let shifted8 = dst.is_some_and(|dv| {
                    self.p.blocks[b].insts.iter().any(|u| {
                        u.name() == "v_lshrrev_b32"
                            && u.reads.iter().any(|(_, rv)| *rv == dv)
                            && matches!(&u.fields, Fields::Valu(vf) if vf.src.first().and_then(inline_or_literal_u32) == Some(8))
                    })
                });
                if shifted8 {
                    Some(vec![CommittedField::GeometryIndexShifted8])
                } else {
                    Some(vec![CommittedField::InstanceId])
                }
            }
            (1, 52) => {
                let dst = inst.writes.first().map(|w| w.1);
                let masked_contrib = dst.is_some_and(|dv| {
                    self.p.blocks[b].insts.iter().any(|u| {
                        u.name() == "v_and_b32"
                            && u.reads.iter().any(|(_, rv)| *rv == dv)
                            && matches!(
                                &u.fields,
                                Fields::Valu(vf)
                                    if vf.src.iter().any(|op| matches!(
                                        inline_or_literal_u32(op),
                                        Some(0x00FF_FFFF | 0x3FFF | 0xFFFF)
                                    ))
                            )
                    })
                });
                if masked_contrib {
                    Some(vec![CommittedField::InstanceContribution])
                } else {
                    Some(vec![CommittedField::PrimitiveIndex])
                }
            }
            (1, 56) => Some(vec![CommittedField::PrimitiveIndex]),
            (1, 60) => Some(vec![CommittedField::ConstZero]),
            // AMD GPURT `InstanceNode + 0x70` (`112`): `CommittedInstanceIndex(207)`.
            (1, 112) => Some(vec![CommittedField::InstanceIndex]),
            (2, 48) => Some(vec![
                CommittedField::InstanceId,
                CommittedField::InstanceContribution,
            ]),
            (4, 48) => Some(vec![
                CommittedField::InstanceId,
                CommittedField::InstanceContribution,
                CommittedField::PrimitiveIndex,
                CommittedField::ConstZero,
            ]),
            _ => None,
        }
    }

    /// Extracts a non-zero GPURT struct byte offset (`| K` or `+ K`) applied to a 64-bit node address,
    /// tracing up to 4 hops through 64-bit address additions (`v_add_co_u32` / `v_add_nc_u32` /
    /// `v_cndmask_b32` / `v_lshl_add_u32` / `s_or_b32` / `s_add_u32` / moves).
    fn const_byte_offset(&self, v: Value) -> Option<u32> {
        self.const_byte_offset_rec(v, 4, &mut HashSet::new())
    }

    fn const_byte_offset_rec(&self, v: Value, depth: u32, seen: &mut HashSet<Value>) -> Option<u32> {
        if depth == 0 || !seen.insert(v) {
            return None;
        }
        let Some(Def::Inst(b, i)) = self.defs.get(&v).copied() else {
            return None;
        };
        let inst = &self.p.blocks[b].insts[i];
        let is_gpur_off = |k: u32| matches!(k, 16 | 32 | 48 | 52 | 56 | 60 | 64 | 80 | 96 | 112);
        match inst.name() {
            "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32" | "v_cndmask_b32" => {
                if let Fields::Valu(vf) = &inst.fields {
                    let srcs = if inst.name() == "v_cndmask_b32" {
                        &vf.src[..vf.src.len().min(2)]
                    } else {
                        &vf.src[..]
                    };
                    if let Some(k) = srcs.iter().filter_map(inline_or_literal_u32).find(|&k| is_gpur_off(k)) {
                        return Some(k);
                    }
                    for op in srcs {
                        if let Some(sv) = operand_value(inst, op) {
                            if let Some(k) = self.const_byte_offset_rec(sv, depth - 1, seen) {
                                return Some(k);
                            }
                        }
                    }
                }
            }
            "v_lshl_add_u32" => {
                if let Fields::Valu(vf) = &inst.fields {
                    if let Some(k) = vf.src.get(2).and_then(inline_or_literal_u32).filter(|&k| is_gpur_off(k)) {
                        return Some(k);
                    }
                }
            }
            "s_or_b32" | "s_add_u32" | "s_add_i32" => {
                if let Fields::Sop { src, .. } = &inst.fields {
                    if let Some(k) = src.iter().filter_map(inline_or_literal_u32).find(|&k| is_gpur_off(k)) {
                        return Some(k);
                    }
                    for op in src {
                        if let Some(sv) = operand_value(inst, op) {
                            if let Some(k) = self.const_byte_offset_rec(sv, depth - 1, seen) {
                                return Some(k);
                            }
                        }
                    }
                }
            }
            "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                let next = inst
                    .reads
                    .iter()
                    .find(|(r, rv)| !matches!(r, Reg::S(106..=127) | Reg::Scc) && inst.write(*r) != Some(*rv))
                    .map(|(_, rv)| *rv);
                if let Some(sv) = next {
                    return self.const_byte_offset_rec(sv, depth - 1, seen);
                }
            }
            _ => {}
        }
        None
    }
}

fn operand_value(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
        _ => None,
    }
}

fn inline_or_literal_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(k) => Some(k),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c) - 192)) as u32),
        _ => None,
    }
}

/// Analyzes `p` for Xbox GFX10 BVH traversal regions and builds a [`LiftPlan`] to emit
/// native DXIL 1.6 `RayQuery` instructions in `VICTORY_RT_MODE=hw`.
///
/// Returns `Ok(LiftPlan::default())` when the program has no `image_bvh*` instructions.
/// Returns `Err(reason)` if `p` contains `image_bvh*` instructions that cannot be safely lifted
/// (fail-closed in `VICTORY_RT_MODE=hw` so no shader silently falls back to dead `SLOT_MEMORY`).
pub fn analyze(
    p: &Program,
    st: &Structured,
    res: &Resources,
    native: &NativeProgram,
) -> Result<LiftPlan, &'static str> {
    if res.bvh.is_empty() {
        return Ok(LiftPlan::default());
    }
    // Only lift `BvhNodes::Memory` traversals (all 64 GTA VI RT shaders).
    // `BvhNodes::Resource` is used exclusively by standalone synthetic node-test fixtures.
    if res.bvh.iter().all(|&(_, kind)| matches!(kind, BvhNodes::Resource)) {
        return Ok(LiftPlan::default());
    }

    let az = Analyzer::new(p, st, res, native);
    let loops = az.natural_loops();
    let all_header_loads = az.find_header_loads();

    let mem_bvh_sites: Vec<Site> = res
        .bvh
        .iter()
        .filter_map(|&(site, kind)| matches!(kind, BvhNodes::Memory { .. }).then_some(site))
        .collect();

    // Group `image_bvh*` sites by their outermost pure traversal loop whose outer `image_bvh*`
    // ray inputs are resolvable strictly before the loop header (avoiding accidentally grabbing
    // an enclosing multi-ray / path-tracing outer loop that generates rays inside its body).
    let mut grouped: HashMap<usize, (HashSet<usize>, Vec<Site>)> = HashMap::new();
    for &site in &mem_bvh_sites {
        let mut enclosing: Vec<(usize, &HashSet<usize>)> = loops
            .iter()
            .filter(|(_, body)| body.contains(&site.0) && !az.has_external_side_effect(body))
            .map(|(&h, body)| (h, body))
            .collect();
        // Try outermost-to-innermost so 2-level TLAS+BLAS loops group under the TLAS header,
        // while an outer ray-generation loop without stores steps inward to the traversal loop.
        enclosing.sort_by_key(|&(h, body)| (std::cmp::Reverse(body.len()), az.rpo[h]));

        let chosen = enclosing
            .iter()
            .find(|&&(_, body)| {
                let Some(outer_bvh) = mem_bvh_sites
                    .iter()
                    .copied()
                    .filter(|s| body.contains(&s.0))
                    .min_by_key(|&(b, i)| (az.rpo[b], i))
                else {
                    return false;
                };
                az.extract_ray_inputs(outer_bvh, body).is_ok()
            })
            .or_else(|| enclosing.first());

        let (header, body) = match chosen {
            Some(&(h, b)) => (h, b.clone()),
            None => {
                // Single-block synthetic traversal (no back-edge): lift just `site.0` if it has a clean successor.
                let mut single = HashSet::new();
                single.insert(site.0);
                (site.0, single)
            }
        };
        let entry = grouped.entry(header).or_insert_with(|| (body, Vec::new()));
        entry.1.push(site);
    }

    if grouped.is_empty() {
        return Err("bvh_lift: no liftable traversal loop found");
    }

    // Order regions by RPO of their header for deterministic emission.
    let mut ordered_groups: Vec<(usize, HashSet<usize>, Vec<Site>)> = grouped
        .into_iter()
        .map(|(h, (body, sites))| (h, body, sites))
        .collect();
    ordered_groups.sort_by_key(|(h, _, _)| az.rpo[*h]);

    let mut plan = LiftPlan::default();
    let mut covered_sites: HashSet<Site> = HashSet::new();

    for (header, mut loop_blocks, bvh_sites) in ordered_groups {
        // Skip if already absorbed into an enclosing region.
        if bvh_sites.iter().all(|s| covered_sites.contains(s)) {
            continue;
        }
        // Compute exit targets outside `loop_blocks`.
        let collect_exits = |lb: &HashSet<usize>| -> (Vec<(usize, usize)>, Vec<usize>) {
            let mut edges = Vec::new();
            for &b in lb {
                for succ in p.blocks[b].exit.successors() {
                    if !lb.contains(&succ) {
                        edges.push((b, succ));
                    }
                }
            }
            let mut uniq: Vec<usize> = edges.iter().map(|&(_, s)| s).collect();
            uniq.sort_unstable();
            uniq.dedup();
            (edges, uniq)
        };
        let (mut exit_edges, mut unique_exits) = collect_exits(&loop_blocks);

        // Absorb trivial exit trampoline blocks (unconditional `Exit::Jump(target)`, no external
        // side effects, all predecessors inside `loop_blocks`) when they jump to another exit
        // block OR when 2+ exit trampolines converge onto the same common merge block!
        while unique_exits.len() > 1 {
            let cur_exits = unique_exits.clone();
            let mut forward_of: HashMap<usize, usize> = HashMap::new();
            for &ex in &cur_exits {
                if let ir::Exit::Jump(target) = p.blocks[ex].exit {
                    if !loop_blocks.contains(&target)
                        && !az.has_external_side_effect(&HashSet::from([ex]))
                        && p.blocks[ex].preds.iter().all(|pr| loop_blocks.contains(pr))
                    {
                        forward_of.insert(ex, target);
                    }
                }
            }
            let mut absorbed = false;
            for (&ex, &target) in &forward_of {
                if cur_exits.contains(&target) {
                    loop_blocks.insert(ex);
                    absorbed = true;
                }
            }
            if !absorbed {
                let mut target_counts: HashMap<usize, usize> = HashMap::new();
                for &ex in &cur_exits {
                    let eff = forward_of.get(&ex).copied().unwrap_or(ex);
                    *target_counts.entry(eff).or_default() += 1;
                }
                for (&ex, &target) in &forward_of {
                    if target_counts.get(&target).copied().unwrap_or(0) >= 2 {
                        loop_blocks.insert(ex);
                        absorbed = true;
                    }
                }
            }
            if !absorbed {
                break;
            }
            let (e, u) = collect_exits(&loop_blocks);
            exit_edges = e;
            unique_exits = u;
        }
        // Also step past a single pure `s_branch` exit trampoline (`phis == 0`, `insts <= 1`,
        // all preds inside `loop_blocks`) so `exit_block` lands on the true post-loop merge block,
        // or absorb a bare `s_endpgm`-only exit block so zero-exit return loops emit `Term::Ret`.
        while let [ex] = unique_exits.as_slice() {
            let ex = *ex;
            let blk = &p.blocks[ex];
            if blk.phis.is_empty()
                && blk.insts.len() <= 1
                && !az.has_external_side_effect(&HashSet::from([ex]))
                && blk.preds.iter().all(|pr| loop_blocks.contains(pr))
            {
                let absorb = match blk.exit {
                    ir::Exit::Jump(target) => !loop_blocks.contains(&target),
                    ir::Exit::End => true,
                    _ => false,
                };
                if absorb {
                    loop_blocks.insert(ex);
                    let (e, u) = collect_exits(&loop_blocks);
                    exit_edges = e;
                    unique_exits = u;
                    continue;
                }
            }
            break;
        }

        // Pick the outermost `image_bvh*` site in this region (smallest RPO / shallowest nesting).
        let outer_bvh = *bvh_sites
            .iter()
            .min_by_key(|&&(b, i)| (az.rpo[b], i))
            .ok_or("bvh_lift: empty bvh_sites")?;
        let template = if p.blocks[outer_bvh.0].insts[outer_bvh.1].name()
            == "image_bvh64_intersect_ray"
        {
            TemplateKind::TemplateA
        } else {
            TemplateKind::TemplateB
        };

        let tlas = az
            .find_region_tlas(&bvh_sites, &loop_blocks, &all_header_loads)
            .ok_or("bvh_lift: unable to trace TLAS descriptor load")?;
        let ray = az.extract_ray_inputs(outer_bvh, &loop_blocks)?;
        let (_, _, _, commit_non_opaque) = az.inspect_loop_flags(&loop_blocks);

        let region_idx = plan.regions.len();
        let (live_outs, scc_live_outs, passthroughs) =
            az.classify_outputs(outer_bvh, &loop_blocks, &unique_exits, &ray);

        // Helper to select the canonical exit predecessor into `ex_blk`: prefer the predecessor
        // supplying the most loop-computed `live_outs` to `ex_blk`'s PHIs (tie-break: highest RPO,
        // which is the full-traversal completion edge rather than an early-miss exit).
        let pick_exit_pred = |ex_blk: usize| -> Option<usize> {
            let preds_in_loop: Vec<usize> = exit_edges
                .iter()
                .filter(|&&(_, s)| s == ex_blk)
                .map(|&(b, _)| b)
                .collect();
            let blk = &p.blocks[ex_blk];
            preds_in_loop.into_iter().max_by_key(|&pred| {
                let score: usize = blk
                    .preds
                    .iter()
                    .enumerate()
                    .filter(|&(_, &pr)| pr == pred)
                    .map(|(pi, _)| {
                        blk.phis
                            .iter()
                            .filter(|phi| {
                                phi.args
                                    .get(pi)
                                    .is_some_and(|a| live_outs.contains_key(a))
                            })
                            .count()
                    })
                    .sum();
                (score, az.rpo[pred])
            })
        };

        let exit = match unique_exits.as_slice() {
            [exit_block] => {
                let exit_pred = pick_exit_pred(*exit_block)
                    .ok_or("bvh_lift: missing exit predecessor")?;
                RegionExit::Single {
                    exit_block: *exit_block,
                    exit_pred,
                }
            }
            [ex_a, ex_b] => {
                // Two distinct exits (e.g., early-exit hit vs miss): classify whichever exit
                // has post-hit memory loads / higher live-out score as `hit_block`.
                let hit_score = |ex_blk: usize| -> (usize, usize) {
                    let mem = usize::from(az.memory_load_insts.contains_key(&ex_blk));
                    let lo: usize = p.blocks[ex_blk]
                        .phis
                        .iter()
                        .filter(|phi| phi.args.iter().any(|a| live_outs.contains_key(a)))
                        .count();
                    (mem, lo)
                };
                let (hit_block, miss_block) = if hit_score(*ex_a) >= hit_score(*ex_b) {
                    (*ex_a, *ex_b)
                } else {
                    (*ex_b, *ex_a)
                };
                let hit_pred = pick_exit_pred(hit_block)
                    .ok_or("bvh_lift: missing hit exit predecessor")?;
                let miss_pred = pick_exit_pred(miss_block)
                    .ok_or("bvh_lift: missing miss exit predecessor")?;
                RegionExit::HitMiss {
                    hit_block,
                    hit_pred,
                    miss_block,
                    miss_pred,
                }
            }
            [] if loop_blocks
                .iter()
                .any(|&b| matches!(p.blocks[b].exit, ir::Exit::End)) =>
            {
                RegionExit::Return
            }
            _ => {
                return Err("bvh_lift: traversal loop has multiple or zero exit blocks");
            }
        };

        plan.tlas_loads.insert(tlas.load_site(), tlas);
        for (&hl_site, &tl_site) in &all_header_loads {
            if tl_site == tlas.load_site() {
                plan.elided_header_loads.insert(hl_site, tl_site);
            }
        }
        for &b in &loop_blocks {
            if b != header {
                plan.skipped_blocks.insert(b);
            }
        }
        for &s in &bvh_sites {
            covered_sites.insert(s);
        }
        plan.region_by_header.insert(header, region_idx);
        plan.regions.push(TraceRegion {
            id: region_idx,
            template,
            tlas,
            header,
            loop_blocks,
            exit,
            bvh_sites,
            ray,
            live_outs,
            scc_live_outs,
            passthroughs,
            needs_geom_table: false,
            commit_non_opaque,
            visibility_only: false,
            is_secondary_far_cascade: false,
        });
    }

    // Phase B & C: Assign post-hit `MEMORY` rewrites (single-region & multi-region `_WithFar`
    // cascades, including `0x43312210` `t252` triangle vertex fetches) AFTER all regions' loop
    // bodies are finalized. Stopping each region's post-hit reachability at ANY other region's
    // header/loop_blocks prevents upstream regions from stealing downstream regions' post-hit
    // blocks or writing rewrites inside another region's `skipped_blocks`.
    if !az.memory_load_insts.is_empty() && !plan.regions.is_empty() {
        let mut all_region_blocks: HashSet<usize> = HashSet::new();
        for r in &plan.regions {
            all_region_blocks.extend(&r.loop_blocks);
            all_region_blocks.insert(r.header);
        }

        // Per-region direct reachability from its exit block(s) WITHOUT crossing any lifted region.
        let direct_reach: Vec<HashSet<usize>> = plan
            .regions
            .iter()
            .map(|r| {
                let mut reach = HashSet::new();
                let mut work: Vec<usize> = r.exit.exit_blocks();
                while let Some(b) = work.pop() {
                    if all_region_blocks.contains(&b) || !reach.insert(b) {
                        continue;
                    }
                    for s in p.blocks[b].exit.successors() {
                        if !all_region_blocks.contains(&s) && az.rpo[s] > az.rpo[r.header] {
                            work.push(s);
                        }
                    }
                }
                reach
            })
            .collect();

        let region_dominates = |ri: usize, target: usize| -> bool {
            let r = &plan.regions[ri];
            if az.rpo[r.header] >= az.rpo[target] {
                return false;
            }
            az.dominates(r.header, target)
                || r.exit
                    .exit_blocks()
                    .iter()
                    .any(|&ex| az.dominates(ex, target))
        };

        // Maps an incoming edge `(pred -> merge_blk)` to the closest dominating region whose hit
        // reaches `pred` without crossing a subsequent lifted region.
        let region_for_edge = |pred: usize, merge_blk: usize| -> Option<usize> {
            // Direct region-exit edge (`pred` is inside `r.loop_blocks` and exits to `merge_blk`).
            if let Some(ri) = plan
                .regions
                .iter()
                .position(|r| r.exit.matches_edge(pred, merge_blk))
            {
                return Some(ri);
            }
            // Post-exit edge strictly dominated by a region that reaches `pred` directly.
            plan.regions
                .iter()
                .enumerate()
                .filter(|&(ri, _)| direct_reach[ri].contains(&pred) && region_dominates(ri, pred))
                .max_by_key(|&(_, r)| az.rpo[r.header])
                .map(|(ri, _)| ri)
        };

        let mut mem_blocks: Vec<usize> = az.memory_load_insts.keys().copied().collect();
        mem_blocks.sort_by_key(|&b| az.rpo[b]);
        let mut geom_table_regions: Vec<usize> = Vec::new();

        for b in mem_blocks {
            if all_region_blocks.contains(&b) {
                continue;
            }
            let Some(mem_idxs) = az.memory_load_insts.get(&b) else {
                continue;
            };
            let reaching: Vec<usize> = (0..plan.regions.len())
                .filter(|&ri| direct_reach[ri].contains(&b))
                .collect();

            // Determine ownership: either one unique dominating region, OR a multi-region merge
            // at the nearest dominating merge block `m` (`preds >= 2`).
            let single_owner = if reaching.len() == 1 && region_dominates(reaching[0], b) {
                Some(reaching[0])
            } else {
                None
            };

            let merge_owner: Option<(usize, usize, Vec<(usize, Option<usize>)>)> =
                if single_owner.is_some() {
                    None
                } else {
                    // Walk up the dominator tree from `b` to find the nearest multi-pred merge
                    // block whose predecessors map to distinct regions (e.g., `b554` for `r1+r2`).
                    let mut cur = b;
                    let mut found = None;
                    for _ in 0..64 {
                        if all_region_blocks.contains(&cur) {
                            break;
                        }
                        if p.blocks[cur].preds.len() >= 2 {
                            let mut pred_regions = Vec::with_capacity(p.blocks[cur].preds.len());
                            let mut first_r = None;
                            let mut distinct: HashSet<Option<usize>> = HashSet::new();
                            for &pred in &p.blocks[cur].preds {
                                let dom_r = region_for_edge(pred, cur);
                                if first_r.is_none() {
                                    first_r = dom_r;
                                }
                                distinct.insert(dom_r);
                                pred_regions.push((pred, dom_r));
                            }
                            if let Some(fr) = first_r {
                                if distinct.len() >= 2 {
                                    found = Some((fr, cur, pred_regions));
                                    break;
                                }
                                // All predecessors mapped to the exact same region `fr`; if `fr`
                                // strictly dominates `cur`, keep walking only if `cur != b` or just
                                // use `fr` directly when no other region reaches `b`.
                                if reaching.len() == 1 && region_dominates(fr, b) {
                                    found = Some((fr, cur, Vec::new()));
                                    break;
                                }
                            }
                        }
                        let parent = az.idom[cur];
                        if parent == cur {
                            break;
                        }
                        cur = parent;
                    }
                    // Fallback: check `b`'s direct predecessors via dominance (legacy `_WithFar`).
                    if found.is_none() && !p.blocks[b].preds.is_empty() {
                        let mut pred_regions = Vec::with_capacity(p.blocks[b].preds.len());
                        let mut first_r = None;
                        for &pred in &p.blocks[b].preds {
                            let dom_r = plan
                                .regions
                                .iter()
                                .enumerate()
                                .filter(|&(ri, _)| region_dominates(ri, pred))
                                .max_by_key(|&(_, r)| az.rpo[r.header])
                                .map(|(ri, _)| ri);
                            if first_r.is_none() {
                                first_r = dom_r;
                            }
                            pred_regions.push((pred, dom_r));
                        }
                        if let Some(fr) = first_r {
                            found = Some((fr, b, pred_regions));
                        }
                    }
                    found
                };

            let Some((owner_region, merge_block, pred_regions)) =
                single_owner.map(|ri| (ri, b, Vec::new())).or(merge_owner)
            else {
                continue;
            };

            let blk = &p.blocks[b];
            // Detect `0x43312210` (`CS_RaytraceVBuffer_*`) triangle vertex fetch block!
            if az.vbuf_magic_blocks.contains(&b) {
                let tri_loads: Vec<usize> = mem_idxs
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !plan.elided_header_loads.contains_key(&(b, i))
                            && blk.insts[i].name() == "global_load_dwordx3"
                    })
                    .collect();
                if tri_loads.len() == 3 {
                    if pred_regions.is_empty() {
                        geom_table_regions.push(owner_region);
                    } else {
                        for &(_, r_opt) in &pred_regions {
                            if let Some(ri) = r_opt {
                                geom_table_regions.push(ri);
                            }
                        }
                    }
                    // Order in `CS_RaytraceVBuffer_*` (`vbuf.s:3156-3159`):
                    // load 0 -> v1 (`v[41:43]`), load 1 -> v0 (`v[28:30]`), load 2 -> v2 (`v[44:46]`).
                    let order = [1u8, 0u8, 2u8];
                    for (&i, &vtx) in tri_loads.iter().zip(&order) {
                        plan.post_hit_rewrites.insert(
                            (b, i),
                            PostHitRewrite {
                                region_idx: owner_region,
                                merge_block,
                                pred_regions: pred_regions.clone(),
                                site: (b, i),
                                fields: vec![
                                    CommittedField::TriangleVertex { vertex: vtx, comp: 0 },
                                    CommittedField::TriangleVertex { vertex: vtx, comp: 1 },
                                    CommittedField::TriangleVertex { vertex: vtx, comp: 2 },
                                ],
                            },
                        );
                    }
                    // Elide `BLAS_hdr + 60` (`v25` quant header) and `tri_node + 60` (`v28` id dword)
                    // loads in the same block so `v25 == 0` skips Xbox quantization cleanly!
                    for &i in mem_idxs {
                        if !plan.elided_header_loads.contains_key(&(b, i))
                            && blk.insts[i].name() == "global_load_dword"
                        {
                            plan.elided_memory_loads.insert((b, i));
                        }
                    }
                    continue;
                }
            }

            // General post-hit `MEMORY` loads (`inst_node + 0/16/32/48/52/60/64/80/96`,
            // `tri_node + 48/52/56/60`), skipping true `TLAS_VA + 0x30` header loads.
            for &i in mem_idxs {
                let site = (b, i);
                if plan.elided_header_loads.contains_key(&site)
                    || plan.post_hit_rewrites.contains_key(&site)
                    || plan.elided_memory_loads.contains(&site)
                {
                    continue;
                }
                let inst = &blk.insts[i];
                if let Some(mut fields) = az.classify_post_hit_memory_load(b, i, inst) {
                    // Demand-driven pruning: drop any destination dword with zero transitive reads
                    // so `emit_lifted_region` never emits unused `Committed*` getters.
                    let dst_vals: Vec<Option<Value>> = match &inst.fields {
                        Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } => (0..fields.len())
                            .map(|k| inst.write(Reg::V(*reg + k as u8)))
                            .collect(),
                        Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. } => (0..fields.len())
                            .map(|k| inst.write(Reg::S(*code + k as u8)))
                            .collect(),
                        _ => vec![None; fields.len()],
                    };
                    for (k, field) in fields.iter_mut().enumerate() {
                        if !matches!(*field, CommittedField::ConstZero)
                            && dst_vals[k].is_some_and(|dv| az.is_dead_post_hit_value(inst, dv))
                        {
                            *field = CommittedField::ConstZero;
                        }
                    }
                    plan.post_hit_rewrites.insert(
                        site,
                        PostHitRewrite {
                            region_idx: owner_region,
                            merge_block,
                            pred_regions: pred_regions.clone(),
                            site,
                            fields,
                        },
                    );
                }
            }
        }
        for ri in geom_table_regions {
            plan.regions[ri].needs_geom_table = true;
        }
    }

    // Phase D: RDNA2 visibility / shadow-only fast path (`RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`).
    // Now that all live-outs, cross-region `post_hit_rewrites`, and `needs_geom_table` flags are
    // finalized, any region proven to consume ONLY binary hit/miss visibility (`CommittedStatus` /
    // `ConstZero`) OR boolean-comparison-only `CommittedRayT` sets `ACCEPT_FIRST_HIT_AND_END_SEARCH`
    // (`0x04`) in both `dynamic_ray_flags` and `const_ray_flags` (`0x201 | 0x04 = 0x205`).
    let num_regions = plan.regions.len();
    for ri in 0..num_regions {
        if is_visibility_only_region(&plan, ri) || az.is_boolean_ray_t_visibility_region(&plan, ri)
        {
            let r = &mut plan.regions[ri];
            r.visibility_only = true;
            r.ray.dynamic_ray_flags |= crate::emit::shader::ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH;
            r.ray.const_ray_flags |= crate::emit::shader::ray_flags::FORCE_OPAQUE
                | crate::emit::shader::ray_flags::SKIP_PROCEDURAL_PRIMITIVES
                | crate::emit::shader::ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        }
    }

    // Phase E: Identify secondary cascaded Far-TLAS regions in multi-region shaders (e.g., `_WithFar`
    // Near -> Far cascades) for opt-in `VICTORY_RT_SKIP_FAR=1`: a region `ri` is a secondary Far
    // cascade iff an earlier region `prev < ri` targeting a distinct TLAS resource dominates `ri`'s
    // header (directly or via its exit block).
    for ri in 1..num_regions {
        let cur_header = plan.regions[ri].header;
        let cur_tlas = plan.regions[ri].tlas;
        let is_far = (0..ri).any(|prev| {
            let pr = &plan.regions[prev];
            !pr.tlas.same_resource(cur_tlas)
                && (az.dominates(pr.header, cur_header)
                    || pr
                        .exit
                        .exit_blocks()
                        .iter()
                        .any(|&ex| az.dominates(ex, cur_header)))
        });
        plan.regions[ri].is_secondary_far_cascade = is_far;
    }

    // Fail-closed check: every `BvhNodes::Memory` site must be covered by a lifted region.
    let all_covered = res
        .bvh
        .iter()
        .filter(|&&(_, k)| matches!(k, BvhNodes::Memory { .. }))
        .all(|(site, _)| covered_sites.contains(site));
    if !all_covered {
        return Err("bvh_lift: unlifted image_bvh site remains in hw mode");
    }

    Ok(plan)
}

/// Returns `true` iff `plan.regions[region_idx]` consumes ONLY binary hit/miss visibility
/// (`CommittedField::Status` / `CommittedField::ConstZero`), with zero closest-hit attributes
/// (`RayT`, `Barycentric`, `FrontFace*`, `Instance*`, `Geometry*`, `Primitive*`, `ObjectToWorld`,
/// `WorldToObject`, or `TriangleVertex`) and `!needs_geom_table`.
pub fn is_visibility_only_region(plan: &LiftPlan, region_idx: usize) -> bool {
    let region = &plan.regions[region_idx];
    if region.needs_geom_table {
        return false;
    }
    let is_vis_field = |f: CommittedField| {
        matches!(f, CommittedField::Status | CommittedField::ConstZero)
    };
    if !region.live_outs.values().copied().all(is_vis_field) {
        return false;
    }
    for rw in plan.post_hit_rewrites.values() {
        let touches = rw.region_idx == region_idx
            || rw
                .pred_regions
                .iter()
                .any(|&(_, r)| r == Some(region_idx));
        if touches && !rw.fields.iter().copied().all(is_vis_field) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};
    use crate::emit::shader::{Shader, ray_flags, ray_query_status};
    use crate::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, USER_RTAS_SLOT, with_hwrt_shaders};
    use crate::native::{ComputeIo, HwStage, RootParam, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    #[cfg(windows)]
    use crate::emit::validator::Validator;

    /// Builds a standalone `cs_6_6` DXIL `RayQuery` compute shader directly via `Shader` helpers:
    /// - User data `b0, space0` (12 dwords):
    ///   `[0] tlas_slot`, `[1..4] origin.xyz`, `[4..7] dir.xyz`, `[7] t_min`, `[8] t_max`,
    ///   `[9] ray_flags`, `[10] instance_mask`, `[11] gate_null` (`1` = gate `tlas_slot != 0`, `0` = direct trace)
    /// - Output root UAV `u0, space1` (16 dwords):
    ///   `[0] status`, `[1] ray_t`, `[2] bary_u`, `[3] bary_v`, `[4] inst_idx`, `[5] inst_id`,
    ///   `[6] geom_idx`, `[7] prim_idx`, `[8] front_face`, `[9] o2w_0_3`, `[10] o2w_1_3`, `[11] o2w_2_3`,
    ///   `[12] o2w_0_0`, `[13] o2w_1_1`, `[14] o2w_2_2`, `[15] contrib`
    fn emit_direct_rayquery_cs() -> Vec<u8> {
        use crate::emit::bitcode::{Attr, Bin, Cast, Term, pred};
        let mut s = Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 12;

        let entry = s.entry;
        let ud = s.user_data_handle();
        let uav = s.root_uav_handle(0);

        let load_cb = |s: &mut Shader, blk: usize, reg: u32| -> [crate::emit::bitcode::V; 4] {
            let r = s.m.i32(reg);
            let ret = s.t.cbuf_ret;
            let v = s.op(blk, "cbufferLoadLegacy.i32", Attr::ReadOnly, ret, 59, &[ud, r]);
            [
                s.m.extract(blk, v, 0),
                s.m.extract(blk, v, 1),
                s.m.extract(blk, v, 2),
                s.m.extract(blk, v, 3),
            ]
        };
        let r0 = load_cb(&mut s, entry, 0);
        let r1 = load_cb(&mut s, entry, 1);
        let r2 = load_cb(&mut s, entry, 2);

        let f32t = s.t.f32;
        let i32t = s.t.i32;
        let tlas_slot = r0[0];
        let origin = [
            s.m.cast(entry, Cast::Bitcast, r0[1], f32t),
            s.m.cast(entry, Cast::Bitcast, r0[2], f32t),
            s.m.cast(entry, Cast::Bitcast, r0[3], f32t),
        ];
        let dir = [
            s.m.cast(entry, Cast::Bitcast, r1[0], f32t),
            s.m.cast(entry, Cast::Bitcast, r1[1], f32t),
            s.m.cast(entry, Cast::Bitcast, r1[2], f32t),
        ];
        let t_min = s.m.cast(entry, Cast::Bitcast, r1[3], f32t);
        let t_max = s.m.cast(entry, Cast::Bitcast, r2[0], f32t);
        let flags_v = r2[1];
        let mask_v = r2[2];
        let gate_null = r2[3];

        let rq = s.allocate_ray_query(entry, ray_flags::NONE);
        let zero = s.m.i32(0);
        let slot_nz = s.m.cmp(entry, pred::NE, tlas_slot, zero);
        let no_gate = s.m.cmp(entry, pred::EQ, gate_null, zero);
        let should_trace = s.m.bin(entry, Bin::Or, slot_nz, no_gate);

        let trace_blk = s.m.new_block();
        let proceed_blk = s.m.new_block();
        let cand_blk = s.m.new_block();
        let commit_blk = s.m.new_block();
        let cand_cont = s.m.new_block();
        let done_blk = s.m.new_block();
        let merge_blk = s.m.new_block();

        s.m.terminate(entry, Term::CondBr(should_trace, trace_blk, merge_blk));

        // trace_blk: createHandleFromHeap(218) + annotateHandle(216,{16,0}) + TraceRayInline(179)
        let tlas_h = s.rtas_heap_handle(trace_blk, tlas_slot, false);
        s.ray_query_trace_ray_inline(
            trace_blk, rq, tlas_h, flags_v, mask_v, origin, t_min, dir, t_max,
        );
        s.m.terminate(trace_blk, Term::Br(proceed_blk));

        // proceed_blk: while (Proceed(180)) { if (CandidateType(185) == 0) CommitNonOpaqueTriangleHit(182); }
        let more = s.ray_query_proceed(proceed_blk, rq);
        s.m.terminate(proceed_blk, Term::CondBr(more, cand_blk, done_blk));

        let ctype = s.ray_query_candidate_type(cand_blk, rq);
        let cand_tri = s.m.i32(ray_query_status::CANDIDATE_NON_OPAQUE_TRIANGLE);
        let is_tri = s.m.cmp(cand_blk, pred::EQ, ctype, cand_tri);
        s.m.terminate(cand_blk, Term::CondBr(is_tri, commit_blk, cand_cont));

        s.ray_query_commit_non_opaque_triangle_hit(commit_blk, rq);
        s.m.terminate(commit_blk, Term::Br(cand_cont));

        s.m.terminate(cand_cont, Term::Br(proceed_blk));

        // done_blk: check CommittedStatus(184) FIRST and branch to hit_blk before reading any
        // hit-only Committed* getters (DXR 1.1 spec + AMD RDNA2 GPURT faults on miss/empty TLAS
        // if CommittedObjectToWorld/Instance* are called when CommittedStatus != TRIANGLE_HIT!).
        let status = s.ray_query_committed_status(done_blk, rq);
        let k_hit = s.m.i32(ray_query_status::COMMITTED_TRIANGLE_HIT);
        let is_hit = s.m.cmp(done_blk, pred::EQ, status, k_hit);
        let hit_blk = s.m.new_block();
        s.m.terminate(done_blk, Term::CondBr(is_hit, hit_blk, merge_blk));

        // hit_blk: only executed when CommittedStatus == COMMITTED_TRIANGLE_HIT.
        let rt_f = s.ray_query_committed_ray_t(hit_blk, rq);
        let rt_i = s.m.cast(hit_blk, Cast::Bitcast, rt_f, i32t);
        let bu_f = s.ray_query_committed_triangle_barycentric(hit_blk, rq, 0);
        let bv_f = s.ray_query_committed_triangle_barycentric(hit_blk, rq, 1);
        let bu_i = s.m.cast(hit_blk, Cast::Bitcast, bu_f, i32t);
        let bv_i = s.m.cast(hit_blk, Cast::Bitcast, bv_f, i32t);
        let inst_idx = s.ray_query_committed_instance_index(hit_blk, rq);
        let inst_id = s.ray_query_committed_instance_id(hit_blk, rq);
        let geom_idx = s.ray_query_committed_geometry_index(hit_blk, rq);
        let prim_idx = s.ray_query_committed_primitive_index(hit_blk, rq);
        let ff_b = s.ray_query_committed_triangle_front_face(hit_blk, rq);
        let ff_i = s.m.cast(hit_blk, Cast::ZExt, ff_b, i32t);
        let o2w_03 = s.ray_query_committed_object_to_world_3x4(hit_blk, rq, 0, 3);
        let o2w_13 = s.ray_query_committed_object_to_world_3x4(hit_blk, rq, 1, 3);
        let o2w_23 = s.ray_query_committed_object_to_world_3x4(hit_blk, rq, 2, 3);
        let o2w_00 = s.ray_query_committed_object_to_world_3x4(hit_blk, rq, 0, 0);
        let o2w_11 = s.ray_query_committed_object_to_world_3x4(hit_blk, rq, 1, 1);
        let o2w_22 = s.ray_query_committed_object_to_world_3x4(hit_blk, rq, 2, 2);
        let o2w_03_i = s.m.cast(hit_blk, Cast::Bitcast, o2w_03, i32t);
        let o2w_13_i = s.m.cast(hit_blk, Cast::Bitcast, o2w_13, i32t);
        let o2w_23_i = s.m.cast(hit_blk, Cast::Bitcast, o2w_23, i32t);
        let o2w_00_i = s.m.cast(hit_blk, Cast::Bitcast, o2w_00, i32t);
        let o2w_11_i = s.m.cast(hit_blk, Cast::Bitcast, o2w_11, i32t);
        let o2w_22_i = s.m.cast(hit_blk, Cast::Bitcast, o2w_22, i32t);
        let contrib = s.ray_query_committed_instance_contribution(hit_blk, rq);
        s.m.terminate(hit_blk, Term::Br(merge_blk));

        let status_phi = s.m.phi(merge_blk, i32t);
        s.m.set_phi(
            status_phi,
            vec![(status, hit_blk), (status, done_blk), (zero, entry)],
        );
        let hit_vals = [
            rt_i, bu_i, bv_i, inst_idx, inst_id, geom_idx, prim_idx, ff_i, o2w_03_i, o2w_13_i,
            o2w_23_i, o2w_00_i, o2w_11_i, o2w_22_i, contrib,
        ];
        let mut merged = Vec::with_capacity(16);
        merged.push(status_phi);
        for &hv in &hit_vals {
            let p = s.m.phi(merge_blk, i32t);
            s.m.set_phi(p, vec![(hv, hit_blk), (zero, done_blk), (zero, entry)]);
            merged.push(p);
        }

        let undef = s.m.undef(i32t);
        let mask4 = s.m.i8(0xF);
        let align = s.m.i32(4);
        let void = s.t.void;
        for chunk in 0..4u32 {
            let off = s.m.i32(chunk * 16);
            let b = (chunk * 4) as usize;
            s.op(
                merge_blk,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[
                    uav,
                    off,
                    undef,
                    merged[b],
                    merged[b + 1],
                    merged[b + 2],
                    merged[b + 3],
                    mask4,
                    align,
                ],
            );
        }
        s.m.terminate(merge_blk, Term::Ret);
        s.finish()
    }

    #[test]
    fn dxil_1_6_rayquery_validator_and_live_rx6800_gpu_hit_miss_null_rtas() {
        let mut dxil = emit_direct_rayquery_cs();
        let parsed = Container::parse(&dxil).expect("valid DXBC container");
        let sfi0 = parsed.part(FourCC::SFI0).expect("SFI0 part");
        let features = u64::from_le_bytes(sfi0.data[..8].try_into().unwrap());
        assert_ne!(
            features & 0x0010_0000,
            0,
            "SFI0 must set D3D_SHADER_REQUIRES_RAYTRACING_TIER_1_1 (0x100000), got {features:#x}"
        );
        assert_ne!(
            features & 0x0200_0000,
            0,
            "SFI0 must set RESOURCE_HEAP (0x2000000), got {features:#x}"
        );

        #[cfg(windows)]
        {
            if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
                v.validate(&mut dxil)
                    .expect("dxil.dll rejected emitted cs_6_6 RayQuery shader");
            }
            run_live_gpu_rayquery_test(&dxil);
        }
    }

    #[cfg(windows)]
    fn run_live_gpu_rayquery_test(dxil: &[u8]) {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::core::Interface;

        let Ok(host) = crate::emit::host::Host::new(false) else {
            eprintln!("no hardware SM 6.6 D3D12 adapter; skipping live RX 6800 RayQuery test");
            return;
        };
        let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut opts5).cast(),
                size_of_val(&opts5) as u32,
            )
        }
        .is_ok();
        if !ok || opts5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
            eprintln!(
                "adapter lacks DXR Tier 1.1 (tier={}); skipping live RayQuery execution",
                opts5.RaytracingTier.0
            );
            return;
        }
        let device5: ID3D12Device5 = host.device.cast().expect("ID3D12Device5");

        let queue: ID3D12CommandQueue = unsafe {
            host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .expect("CreateCommandQueue");
        let alloc: ID3D12CommandAllocator = unsafe {
            host.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
        .expect("CreateCommandAllocator");
        let list: ID3D12GraphicsCommandList = unsafe {
            host.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &alloc,
                None,
            )
        }
        .expect("CreateCommandList");
        let list4: ID3D12GraphicsCommandList4 = list.cast().expect("ID3D12GraphicsCommandList4");
        let fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .expect("CreateFence");
        let mut fence_val = 0u64;

        let make_buf = |heap: D3D12_HEAP_TYPE,
                        size: u64,
                        flags: D3D12_RESOURCE_FLAGS,
                        state: D3D12_RESOURCE_STATES|
         -> ID3D12Resource {
            let props = D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                host.device
                    .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
                    .expect("CreateCommittedResource");
            }
            res.unwrap()
        };

        let upload = |bytes: &[u8]| -> ID3D12Resource {
            let buf = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                bytes.len().max(256) as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            unsafe {
                let mut ptr = std::ptr::null_mut();
                buf.Map(0, None, Some(&mut ptr)).expect("Map");
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
                buf.Unmap(0, None);
            }
            buf
        };

        // 1. Build 1-triangle BLAS: v0=(0,0,0), v1=(2,0,0), v2=(0,2,0).
        let verts: [f32; 9] = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let vb_bytes = unsafe {
            std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), size_of_val(&verts))
        };
        let vb = upload(vb_bytes);

        let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: 3,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: unsafe { vb.GetGPUVirtualAddress() },
                        StrideInBytes: 12,
                    },
                },
            },
        };
        let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: &geom,
            },
        };
        let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe {
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info);
        }
        let blas_buf = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );
        let blas_scratch = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_info.ScratchDataSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        // 2. Build 1-instance TLAS translated by (1, 2, 5), InstanceID=0x1234, InstanceMask=0xFF.
        let inst = D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: [
                1.0, 0.0, 0.0, 1.0,
                0.0, 1.0, 0.0, 2.0,
                0.0, 0.0, 1.0, 5.0,
            ],
            _bitfield1: 0xFF00_1234,
            _bitfield2: 0x0000_0007, // HitGroupContribution = 7
            AccelerationStructure: unsafe { blas_buf.GetGPUVirtualAddress() },
        };
        let inst_bytes = unsafe {
            std::slice::from_raw_parts((&raw const inst).cast::<u8>(), size_of_val(&inst))
        };
        let inst_buf = upload(inst_bytes);
        let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: unsafe { inst_buf.GetGPUVirtualAddress() },
            },
        };
        let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe {
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_info);
        }
        let tlas_buf = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );
        let tlas_scratch = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_info.ScratchDataSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        // 2b. Build a real empty 0-instance PC TLAS for safe ungated null-RTAS tracing.
        //     (On RX 6800 RDNA2, ungated TraceRayInline on raw Location=0 causes DXGI_ERROR_DEVICE_HUNG,
        //      so runtime binds this permanent 0-instance TLAS for empty/unmapped RTAS slots!)
        let empty_tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut empty_tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe {
            device5.GetRaytracingAccelerationStructurePrebuildInfo(
                &empty_tlas_inputs,
                &mut empty_tlas_info,
            );
        }
        let empty_tlas_buf = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            empty_tlas_info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );
        let empty_tlas_scratch = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            empty_tlas_info.ScratchDataSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        let uav_barrier = || D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        unsafe {
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: blas_buf.GetGPUVirtualAddress(),
                    Inputs: blas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: blas_scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.ResourceBarrier(&[uav_barrier()]);
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: tlas_buf.GetGPUVirtualAddress(),
                    Inputs: tlas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: tlas_scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: empty_tlas_buf.GetGPUVirtualAddress(),
                    Inputs: empty_tlas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: empty_tlas_scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.ResourceBarrier(&[uav_barrier()]);
        }

        // 3. Create shader-visible CBV_SRV_UAV descriptor heap:
        //    slot 0 = null RTAS SRV (Location = 0, tested with gate_null=1 -> tlas_slot!=0 gate)
        //    slot 1 = live 1-triangle TLAS SRV (Location = tlas_buf.GetGPUVirtualAddress())
        //    slot 2 = empty 0-instance TLAS SRV (tested with gate_null=0 -> ungated TraceRayInline miss!)
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
        }
        .expect("CreateDescriptorHeap");
        let inc = unsafe {
            host.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        } as usize;
        let base_cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let write_rtas_srv = |slot: usize, gpuva: u64| {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                        Location: gpuva,
                    },
                },
            };
            let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base_cpu.ptr + slot * inc,
            };
            unsafe {
                host.device.CreateShaderResourceView(None, Some(&desc), at);
            }
        };
        write_rtas_srv(0, 0);
        write_rtas_srv(1, unsafe { tlas_buf.GetGPUVirtualAddress() });
        write_rtas_srv(2, unsafe { empty_tlas_buf.GetGPUVirtualAddress() });

        // 4. Root signature (12 root constants at b0,space0 + root UAV u0,space1 + heap directly indexed) + PSO.
        let params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 12,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: 1,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        let rs: ID3D12RootSignature = unsafe {
            let mut blob = None;
            let mut err = None;
            D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, Some(&mut err))
                .expect("D3D12SerializeVersionedRootSignature");
            let blob = blob.unwrap();
            let slice = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            host.device
                .CreateRootSignature(0, slice)
                .expect("CreateRootSignature")
        };
        let pso = host
            .compute_pipeline_with(&rs, dxil)
            .expect("RX 6800 CreateComputePipelineState for cs_6_6 RayQuery");

        let out_uav = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let out_rb = make_buf(
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        let mut run_case = |consts: [u32; 12], first: bool| -> [u32; 16] {
            unsafe {
                if !first {
                    alloc.Reset().expect("alloc Reset");
                    list.Reset(&alloc, None).expect("list Reset");
                    let to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::transmute_copy(&out_uav),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                },
                            ),
                        },
                    };
                    list.ResourceBarrier(&[to_uav]);
                }
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&rs);
                list.SetPipelineState(&pso);
                list.SetComputeRoot32BitConstants(0, 12, consts.as_ptr().cast(), 0);
                list.SetComputeRootUnorderedAccessView(1, out_uav.GetGPUVirtualAddress());
                list.Dispatch(1, 1, 1);
                let to_copy = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(
                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::transmute_copy(&out_uav),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            },
                        ),
                    },
                };
                list.ResourceBarrier(&[to_copy]);
                list.CopyBufferRegion(&out_rb, 0, &out_uav, 0, 64);
                list.Close().expect("Close");
                let cmd: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
                queue.ExecuteCommandLists(&[Some(cmd)]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).expect("Signal");
                while fence.GetCompletedValue() < fence_val {
                    if let Err(e) = host.device.GetDeviceRemovedReason() {
                        panic!("RX 6800 device removed during RayQuery dispatch: {e:?}");
                    }
                    std::thread::yield_now();
                }
                if let Err(e) = host.device.GetDeviceRemovedReason() {
                    panic!("RX 6800 device removed after RayQuery dispatch: {e:?}");
                }
                let mut ptr = std::ptr::null_mut();
                out_rb.Map(0, None, Some(&mut ptr)).expect("Map readback");
                let mut res = [0u32; 16];
                std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), res.as_mut_ptr(), 16);
                out_rb.Unmap(0, None);
                res
            }
        };

        // Case 1: Exact hit at world (1.5, 2.5, 5.0) => local (0.5, 0.5, 0.0) => t=4.0, bary=(0.25, 0.25).
        let hit = run_case(
            [
                1,
                1.5f32.to_bits(),
                2.5f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.001f32.to_bits(),
                100.0f32.to_bits(),
                ray_flags::FORCE_OPAQUE,
                0xFF,
                1,
            ],
            true,
        );
        assert_eq!(hit[0], ray_query_status::COMMITTED_TRIANGLE_HIT, "expected hit: {hit:?}");
        let got_t = f32::from_bits(hit[1]);
        let got_u = f32::from_bits(hit[2]);
        let got_v = f32::from_bits(hit[3]);
        assert!((got_t - 4.0).abs() < 1e-4, "expected t=4.0, got {got_t}");
        assert!((got_u - 0.25).abs() < 1e-4, "expected bary.u=0.25, got {got_u}");
        assert!((got_v - 0.25).abs() < 1e-4, "expected bary.v=0.25, got {got_v}");
        assert_eq!(hit[4], 0, "CommittedInstanceIndex");
        assert_eq!(hit[5], 0x1234, "CommittedInstanceID");
        assert_eq!(hit[6], 0, "CommittedGeometryIndex");
        assert_eq!(hit[7], 0, "CommittedPrimitiveIndex");
        assert!((f32::from_bits(hit[9]) - 1.0).abs() < 1e-4, "o2w[0][3]");
        assert!((f32::from_bits(hit[10]) - 2.0).abs() < 1e-4, "o2w[1][3]");
        assert!((f32::from_bits(hit[11]) - 5.0).abs() < 1e-4, "o2w[2][3]");
        assert!((f32::from_bits(hit[12]) - 1.0).abs() < 1e-4, "o2w[0][0]");
        assert!((f32::from_bits(hit[13]) - 1.0).abs() < 1e-4, "o2w[1][1]");
        assert!((f32::from_bits(hit[14]) - 1.0).abs() < 1e-4, "o2w[2][2]");
        assert_eq!(hit[15], 7, "CommittedInstanceContributionToHitGroupIndex");

        // Case 2: Miss (ray outside triangle).
        let miss = run_case(
            [
                1,
                10.0f32.to_bits(),
                10.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.001f32.to_bits(),
                100.0f32.to_bits(),
                ray_flags::FORCE_OPAQUE,
                0xFF,
                1,
            ],
            false,
        );
        assert_eq!(miss[0], ray_query_status::COMMITTED_NOTHING, "expected miss: {miss:?}");

        // Case 3a: Gated null RTAS (tlas_slot == 0, gate_null == 1) -> COMMITTED_NOTHING.
        let null_gated = run_case(
            [
                0,
                1.5f32.to_bits(),
                2.5f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.001f32.to_bits(),
                100.0f32.to_bits(),
                ray_flags::FORCE_OPAQUE,
                0xFF,
                1,
            ],
            false,
        );
        assert_eq!(
            null_gated[0],
            ray_query_status::COMMITTED_NOTHING,
            "expected null-gated miss: {null_gated:?}"
        );

        // Case 3b: Ungated empty 0-instance TLAS SRV (slot 2, gate_null == 0) -> COMMITTED_NOTHING
        //          with 0 TDR and 0 D3D12 errors (mirrors runtime `null_tlas_gpuva()`).
        let empty_tlas_miss = run_case(
            [
                2,
                1.5f32.to_bits(),
                2.5f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.001f32.to_bits(),
                100.0f32.to_bits(),
                ray_flags::FORCE_OPAQUE,
                0xFF,
                0,
            ],
            false,
        );
        assert_eq!(
            empty_tlas_miss[0],
            ray_query_status::COMMITTED_NOTHING,
            "expected empty 0-instance TLAS miss: {empty_tlas_miss:?}"
        );

        // Assert 0 D3D12 debug layer errors when info queue is present.
        if let Ok(iq) = host.device.cast::<ID3D12InfoQueue>() {
            let n = unsafe { iq.GetNumStoredMessages() };
            let mut errs = Vec::new();
            for i in 0..n {
                let mut len = 0usize;
                unsafe {
                    let _ = iq.GetMessage(i, None, &mut len);
                    let mut buf = vec![0u64; len.div_ceil(8)];
                    let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if iq.GetMessage(i, Some(msg), &mut len).is_ok() {
                        let m = &*msg;
                        if matches!(
                            m.Severity,
                            D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR
                        ) {
                            let bytes = std::slice::from_raw_parts(
                                m.pDescription,
                                m.DescriptionByteLength.saturating_sub(1),
                            );
                            errs.push(String::from_utf8_lossy(bytes).into_owned());
                        }
                    }
                }
            }
            assert!(errs.is_empty(), "D3D12 debug errors during RayQuery: {errs:?}");
        }
    }

    /// Synthesizes a minimal GFX10 compute program matching GTA VI's RT traversal pattern:
    /// - loads TLAS descriptor from `Table slot=1` (fixed offset `0x00` or dynamic `s0 << 5`),
    /// - masks 40-bit VA + `| 48` -> `global_load_dword(VA+0x30)` (`root_node_ptr`),
    /// - empty-root guard (`v_cmpx_gt_i32` / `s_cmp_gt_i32`),
    /// - traversal loop with `image_bvh64_intersect_ray` (`wide=true`) or `image_bvh_intersect_ray` (`wide=false`),
    /// - stores hit status (`v10`) and committed `t` (`v3`) to UAV at `Table slot=1, offset=0x20`.
    fn synthetic_rt_program(wide: bool, dynamic_tlas: bool) -> NativeProgram {
        let mut w: Vec<u32> = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
        ];
        if dynamic_tlas {
            // Dynamic heap_index TLAS (CS_TraceShadowRays_* style): offset = s0 << 5.
            w.extend([
                0x8F06_8500, // s_lshl_b32 s6, s0, 5
                0xF408_0202,
                0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6
            ]);
        } else {
            // Static Table slot=1 offset 0x00 (59/64 GTA VI RT shaders).
            w.extend([
                0xF408_0202,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            ]);
        }
        w.extend([
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (output UAV)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            // Extract 40-bit TLAS VA + 0x30 header load:
            0x8712_FF08,
            0xFFFF_FF00, // s_and_b32 s18, s8, 0xffffff00
            0x8713_FF09,
            0x0000_00FF, // s_and_b32 s19, s9, 0x000000ff
            0x8814_B012, // s_or_b32 s20, s18, 48
            0x7E04_0214, // v_mov_b32 v2, s20
            0x7E06_0213, // v_mov_b32 v3, s19
            0xDC30_8000,
            0x027D_0002, // global_load_dword v2, v[2:3], off  (TLAS_VA + 0x30!)
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            // World-space ray setup:
            // v1 = node_ptr (0), v2 = root_node_ptr, v3 = t_max (100.0), v[4:6] = origin (0,0,0),
            // v[7:9] = dir (0,0,1), v[10] = hit_status (0), v[11:13] = inv_dir (1,1,1)
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E06_02FF,
            0x42C8_0000, // v_mov_b32 v3, 100.0f
            0x7E08_0280, // v_mov_b32 v4, 0.0
            0x7E0A_0280, // v_mov_b32 v5, 0.0
            0x7E0C_0280, // v_mov_b32 v6, 0.0
            0x7E0E_0280, // v_mov_b32 v7, 0.0
            0x7E10_0280, // v_mov_b32 v8, 0.0
            0x7E12_02F2, // v_mov_b32 v9, 1.0
            0x7E14_0280, // v_mov_b32 v10, 0 (hit status)
            0x7E16_02F2, // v_mov_b32 v11, 1.0
            0x7E18_02F2, // v_mov_b32 v12, 1.0
            0x7E1A_02F2, // v_mov_b32 v13, 1.0
            // Empty-root guard: if v2 == 0, skip loop!
            0xBE96_037E, // s_mov_b32 s22, exec_lo
            0x7DAA_0480, // v_cmpx_ne_u32 exec_lo, 0, v2
        ]);
        let guard_branch_idx = w.len();
        w.push(0xBF88_0000); // s_cbranch_execz -> exit (patched below)

        let loop_header_idx = w.len();
        // Traversal loop body: synthesize BvhNodes::Memory descriptor in s[24:27].
        w.extend([
            0xBE98_0312, // s_mov_b32 s24, s18 (base)
            0xBE99_0B81, // s_brev_b32 s25, 1 (BOX_SORT)
            0xBE9A_03C1, // s_mov_b32 s26, -1
            0xBE9B_03FF,
            0x8900_03FF, // s_mov_b32 s27, 0x890003ff
        ]);
        let rsrc_field = (24u32 >> 2) << 16;
        if wide {
            // image_bvh64_intersect_ray v[14:17], [v2,v1,v3,v4,v5,v6,v7,v8,v9,v11,v12,v13], s[24:27]
            w.extend([
                0xF19C_9F07,
                0x0000_0E02 | rsrc_field,
                0x0504_0301,
                0x0908_0706,
                0x000D_0C0B,
            ]);
        } else {
            // image_bvh_intersect_ray v[14:17], [v2,v3,v4,v5,v6,v7,v8,v9,v11,v12,v13], s[24:27]
            w.extend([
                0xF198_9F07,
                0x0000_0E02 | rsrc_field,
                0x0605_0403,
                0x0B09_0807,
                0x0000_0D0C,
            ]);
        }
        w.extend([
            // Simple hit update: t = v14 * rcp(v15), update v3 and v10
            0x7E24_550F, // v_rcp_f32 v18, v15
            0x0E24_1D12, // v_mul_legacy_f32 v18, v18, v14
            0x7C02_0712, // v_cmp_lt_f32 vcc_lo, v18, v3
            0x0206_2503, // v_cndmask_b32 v3, v3, v18, vcc_lo
            0xD501_000A,
            0x01A9_030A, // v_cndmask_b32 v10, v10, 1, vcc_lo
            0x4A04_04C1, // v_add_nc_u32 v2, -1, v2
            0x7DAA_0480, // v_cmpx_ne_u32 exec_lo, 0, v2
        ]);
        let back_branch_idx = w.len();
        let back_delta = (loop_header_idx as i32) - (back_branch_idx as i32) - 1;
        w.push(0xBF89_0000 | ((back_delta as u16) as u32)); // s_cbranch_execnz -> loop_header

        let exit_idx = w.len();
        let fwd_delta = (exit_idx as i32) - (guard_branch_idx as i32) - 1;
        w[guard_branch_idx] = 0xBF88_0000 | ((fwd_delta as u16) as u32);

        w.extend([
            0xBEFE_0316, // s_mov_b32 exec_lo, s22
            0x7E26_030A, // v_mov_b32 v19, v10 (hit status)
            0x7E28_0303, // v_mov_b32 v20, v3  (hit t)
            0x342A_0083, // v_lshlrev_b32 v21, 3, v0
            0xE074_1000,
            0x8003_1315, // buffer_store_dwordx2 v[19:20], v21, s[12:15], 0 offen
            0xBF81_0000, // s_endpgm
        ]);

        let table = |kind, at| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 24,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [32, 1, 1],
            }),
            code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    fn lower_synthetic(native: &NativeProgram) -> crate::emit::HostShader {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, native).expect("io::raise");
        let c = Container {
            digest: [0; 16],
            version: (1, 0),
            parts: Vec::new(),
        };
        crate::emit::emit(&c, native, &p, &st, &io, &res).expect("emit")
    }

    #[test]
    fn bvh_lift_synthetic_template_a_b_dynamic_and_rt_off_byte_identical() {
        assert_eq!(crate::TRANSLATOR_VERSION, 5, "TRANSLATOR_VERSION must stay 5 for RT-OFF cache preservation");

        for (label, wide, dynamic) in [
            ("TemplateA_static", true, false),
            ("TemplateB_static", false, false),
            ("TemplateA_dynamic_heap", true, true),
        ] {
            let native = synthetic_rt_program(wide, dynamic);

            // 1. Verify RT-OFF emits byte-identical DXIL and retains SW SLOT_MEMORY path.
            let off_a = with_hwrt_shaders(false, || lower_synthetic(&native));
            let off_b = with_hwrt_shaders(false, || lower_synthetic(&native));
            assert_eq!(off_a.dxil, off_b.dxil, "{label}: RT-OFF must be byte-exact deterministic");
            assert!(
                off_a.root_srvs.contains(&SLOT_MEMORY),
                "{label}: RT-OFF should keep SW SLOT_MEMORY path"
            );
            assert!(
                !off_a.user_data.iter().any(|u| u.root == RootType::Other(USER_RTAS_SLOT)),
                "{label}: RT-OFF must not emit USER_RTAS_SLOT"
            );

            // 2. Verify analyze() plan structure directly.
            let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let plan = analyze(&p, &st, &res, &native)
                .unwrap_or_else(|e| panic!("{label}: analyze failed: {e}"));
            assert_eq!(plan.regions.len(), 1, "{label}: expected 1 lifted region");
            assert_eq!(
                plan.elided_header_loads.len(),
                1,
                "{label}: expected TLAS_VA+0x30 header load elided"
            );
            assert_eq!(plan.regions[0].tlas.is_dynamic(), dynamic, "{label}: TLAS source mismatch");

            // 3. Verify HWRT mode emits DXIL 1.6 RayQuery with 0 SLOT_MEMORY / 0 SLOT_FAULTS and passes dxil.dll!
            let mut hw = with_hwrt_shaders(true, || lower_synthetic(&native));
            assert!(
                !hw.root_srvs.contains(&SLOT_MEMORY),
                "{label}: HWRT must drop SLOT_MEMORY (t254), got {:?}",
                hw.root_srvs
            );
            assert!(
                !hw.root_uavs.contains(&SLOT_FAULTS),
                "{label}: HWRT must drop SLOT_FAULTS (u253), got {:?}",
                hw.root_uavs
            );
            if dynamic {
                assert!(
                    !hw.user_data.iter().any(|u| u.root == RootType::Other(USER_RTAS_SLOT)),
                    "{label}: dynamic TLAS should use heap_index directly, not USER_RTAS_SLOT"
                );
                assert!(
                    !hw.root_srvs.contains(&SLOT_STRIDES),
                    "{label}: dynamic TLAS must not read VIEW_ADDRESSES (SLOT_STRIDES)"
                );
            } else {
                assert!(
                    hw.user_data.iter().any(|u| u.root == RootType::Other(USER_RTAS_SLOT)),
                    "{label}: static Table TLAS must request USER_RTAS_SLOT (0x107), got {:?}",
                    hw.user_data
                );
            }
            let c = Container::parse(&hw.dxil).expect("valid HWRT DXBC");
            let sfi0 = u64::from_le_bytes(c.part(FourCC::SFI0).unwrap().data[..8].try_into().unwrap());
            assert_ne!(
                sfi0 & 0x0010_0000,
                0,
                "{label}: HWRT SFI0 must set D3D_SHADER_REQUIRES_RAYTRACING_TIER_1_1"
            );
            #[cfg(windows)]
            if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
                v.validate(&mut hw.dxil)
                    .unwrap_or_else(|e| panic!("{label}: dxil.dll validation failed: {e}"));
            }
        }
    }

    #[test]
    fn bvh_lift_real_gtavi_cached_rt_shaders_validate() {
        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else {
            eprintln!("known-shaders.bin not present; skipping real GTA VI RT shader scan");
            return;
        };

        #[cfg(windows)]
        let mut validator = Validator::load(Validator::default_path().as_deref()).ok();

        let mut pos = 0usize;
        let mut total_rt = 0usize;
        let mut analyzed_ok = 0usize;
        let mut lifted_and_validated = 0usize;
        let mut zero_memory_refs = 0usize;
        let mut failures: Vec<(String, String)> = Vec::new();

        while pos + 37 <= data.len() {
            let stage = data[pos];
            let hash_hex: String = data[pos + 1..pos + 9]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let blob = &data[pos..pos + len];
            pos += len;
            if stage != 5 {
                continue;
            }
            let Ok(c) = Container::parse(blob) else { continue };
            let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
                continue;
            };
            let Ok(progs) = crate::native_programs(dxil.data) else {
                continue;
            };
            let Some(native) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else {
                continue;
            };
            // Pre-filter raw GFX10 dwords for MIMG `image_bvh_intersect_ray` (0xE6) or
            // `image_bvh64_intersect_ray` (0xE7) before running IR/structure/resource passes
            // so we skip ~2,670 non-RT compute shaders in <5 ms.
            let maybe_bvh = native.code.chunks_exact(4).any(|b| {
                let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                (w >> 26) == 0x3C && matches!(((w >> 18) & 0x7F) | ((w & 1) << 7), 0xE6 | 0xE7)
            });
            if !maybe_bvh {
                continue;
            }
            let Ok(p) = crate::spill::build(&native) else { continue };
            let Ok(st) = structure::structure(&p) else { continue };
            let Ok(res) = resource::track(&p, &native.layout, native.stage, Some(&st)) else {
                continue;
            };
            if res.bvh.is_empty() {
                continue;
            }
            let Ok(io) = crate::io::raise(&p, &native) else { continue };
            total_rt += 1;
            match analyze(&p, &st, &res, &native) {
                Ok(plan) if !plan.is_empty() => analyzed_ok += 1,
                Ok(_) => {
                    failures.push((hash_hex, "empty lift plan".into()));
                    continue;
                }
                Err(why) => {
                    failures.push((hash_hex, format!("analyze: {why}")));
                    continue;
                }
            }
            match with_hwrt_shaders(true, || {
                crate::emit::emit_with_retries(&c, &native, &p, &st, &io, &res)
            }) {
                Ok(mut hw) => {
                    let mem_free =
                        !hw.root_srvs.contains(&SLOT_MEMORY) && !hw.root_uavs.contains(&SLOT_FAULTS);
                    if mem_free {
                        zero_memory_refs += 1;
                    }
                    #[cfg(windows)]
                    if let Some(v) = validator.as_mut() {
                        if let Err(err) = v.validate(&mut hw.dxil) {
                            failures.push((hash_hex, format!("dxil.dll: {err}")));
                            continue;
                        }
                    }
                    lifted_and_validated += 1;
                }
                Err(err) => {
                    failures.push((hash_hex, format!("emit: {err}")));
                }
            }
        }

        eprintln!(
            "GTA VI known-shaders.bin RT scan: total_rt={total_rt}, analyzed_ok={analyzed_ok}, lifted_and_validated={lifted_and_validated}, zero_memory_refs={zero_memory_refs}, failures={}",
            failures.len()
        );
        for (h, msg) in failures.iter().take(12) {
            eprintln!("  RT lift note {h}: {msg}");
        }
        assert!(total_rt > 0, "expected GTA VI RT shaders in known-shaders.bin");
        assert!(
            lifted_and_validated >= 60.min(total_rt),
            "expected >=60/64 real GTA VI RT shaders lifted & dxil.dll-validated, got {lifted_and_validated}/{total_rt}; failures: {:?}",
            &failures[..failures.len().min(8)]
        );
        assert_eq!(
            zero_memory_refs, lifted_and_validated,
            "all lifted RT shaders must have 0 SLOT_MEMORY/SLOT_FAULTS refs (got {zero_memory_refs}/{lifted_and_validated})"
        );
    }

    /// Synthesizes a minimal GFX10 RT compute shader whose traversal loop has:
    /// - `mode == 0`: two `s_branch` exit trampolines converging to a single merge block (GTA VI's 38 multi-exit shaders)
    /// - `mode == 1`: two distinct non-converging exits (`hit_blk` vs `miss_blk`, `RegionExit::HitMiss`)
    /// - `mode == 2`: zero post-loop exits (`s_endpgm` inside traversal loop, `RegionExit::Return`)
    fn synthetic_multi_or_zero_exit_rt_program(mode: u8) -> NativeProgram {
        let mut w: Vec<u32> = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (TLAS)
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (output UAV)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x8712_FF08,
            0xFFFF_FF00, // s_and_b32 s18, s8, 0xffffff00
            0x8713_FF09,
            0x0000_00FF, // s_and_b32 s19, s9, 0x000000ff
            0x8814_B012, // s_or_b32 s20, s18, 48
            0x7E04_0214, // v_mov_b32 v2, s20
            0x7E06_0213, // v_mov_b32 v3, s19
            0xDC30_8000,
            0x027D_0002, // global_load_dword v2, v[2:3], off (TLAS_VA + 0x30)
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E06_02FF,
            0x42C8_0000, // v_mov_b32 v3, 100.0f
            0x7E08_0280, // v_mov_b32 v4, 0.0
            0x7E0A_0280, // v_mov_b32 v5, 0.0
            0x7E0C_0280, // v_mov_b32 v6, 0.0
            0x7E0E_0280, // v_mov_b32 v7, 0.0
            0x7E10_0280, // v_mov_b32 v8, 0.0
            0x7E12_02F2, // v_mov_b32 v9, 1.0
            0x7E14_0280, // v_mov_b32 v10, 0
            0x7E16_02F2, // v_mov_b32 v11, 1.0
            0x7E18_02F2, // v_mov_b32 v12, 1.0
            0x7E1A_02F2, // v_mov_b32 v13, 1.0
        ];
        let loop_header_idx = w.len();
        let rsrc_field = (24u32 >> 2) << 16;
        w.extend([
            0xBE98_0312, // s_mov_b32 s24, s18
            0xBE99_0B81, // s_brev_b32 s25, 1
            0xBE9A_03C1, // s_mov_b32 s26, -1
            0xBE9B_03FF,
            0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            0xF19C_9F07,
            0x0000_0E02 | rsrc_field,
            0x0504_0301,
            0x0908_0706,
            0x000D_0C0B, // image_bvh64_intersect_ray
            0x7E24_550F, // v_rcp_f32 v18, v15
            0x0E24_1D12, // v_mul_legacy_f32 v18, v18, v14
            0x7C02_0712, // v_cmp_lt_f32 vcc_lo, v18, v3
            0x0206_2503, // v_cndmask_b32 v3, v3, v18, vcc_lo
            0xD501_000A,
            0x01A9_030A, // v_cndmask_b32 v10, v10, 1, vcc_lo
        ]);
        let patch_branch = |w: &mut Vec<u32>, at: usize, op_hi: u32, dst: usize| {
            let delta = (dst as i32) - (at as i32) - 1;
            w[at] = op_hi | ((delta as u16) as u32);
        };
        match mode {
            0 => {
                // Two `s_branch` exit trampolines both targeting the same merge block.
                let br_exit1 = w.len();
                w.push(0xBF87_0000); // s_cbranch_vccnz -> tramp1
                w.push(0x4A04_04C1); // v_add_nc_u32 v2, -1, v2
                w.push(0x7DAA_0480); // v_cmpx_ne_u32 exec_lo, 0, v2
                let br_back = w.len();
                w.push(0xBF89_0000); // s_cbranch_execnz -> loop_header
                let tramp2 = w.len();
                w.push(0xBF82_0000); // s_branch -> merge
                let tramp1 = w.len();
                w.push(0xBF82_0000); // s_branch -> merge
                let merge = w.len();
                patch_branch(&mut w, br_exit1, 0xBF87_0000, tramp1);
                patch_branch(&mut w, br_back, 0xBF89_0000, loop_header_idx);
                patch_branch(&mut w, tramp2, 0xBF82_0000, merge);
                patch_branch(&mut w, tramp1, 0xBF82_0000, merge);
                w.extend([
                    0x7E26_030A, // v_mov_b32 v19, v10
                    0x7E28_0303, // v_mov_b32 v20, v3
                    0x342A_0083, // v_lshlrev_b32 v21, 3, v0
                    0xE074_1000,
                    0x8003_1315, // buffer_store_dwordx2
                    0xBF81_0000, // s_endpgm
                ]);
            }
            1 => {
                // Two distinct non-converging exits (`hit_exit` vs `miss_exit`), each storing & ending.
                let br_hit = w.len();
                w.push(0xBF87_0000); // s_cbranch_vccnz -> hit_exit
                w.push(0x4A04_04C1); // v_add_nc_u32 v2, -1, v2
                w.push(0x7DAA_0480); // v_cmpx_ne_u32 exec_lo, 0, v2
                let br_back = w.len();
                w.push(0xBF89_0000); // s_cbranch_execnz -> loop_header
                // miss_exit
                w.extend([
                    0x7E26_0280, // v_mov_b32 v19, 0
                    0x7E28_0303, // v_mov_b32 v20, v3
                    0x342A_0083, // v_lshlrev_b32 v21, 3, v0
                    0xE074_1000,
                    0x8003_1315, // buffer_store_dwordx2
                    0xBF81_0000, // s_endpgm
                ]);
                let hit_exit = w.len();
                w.extend([
                    0x7E26_0281, // v_mov_b32 v19, 1
                    0x7E28_0303, // v_mov_b32 v20, v3
                    0x342A_0083, // v_lshlrev_b32 v21, 3, v0
                    0xE074_1000,
                    0x8003_1315, // buffer_store_dwordx2
                    0xBF81_0000, // s_endpgm
                ]);
                patch_branch(&mut w, br_hit, 0xBF87_0000, hit_exit);
                patch_branch(&mut w, br_back, 0xBF89_0000, loop_header_idx);
            }
            _ => {
                // Zero post-loop exit blocks: loop exits directly via `s_endpgm`.
                w.push(0x4A04_04C1); // v_add_nc_u32 v2, -1, v2
                w.push(0x7DAA_0480); // v_cmpx_ne_u32 exec_lo, 0, v2
                let br_back = w.len();
                w.push(0xBF89_0000); // s_cbranch_execnz -> loop_header
                w.push(0xBF81_0000); // s_endpgm
                patch_branch(&mut w, br_back, 0xBF89_0000, loop_header_idx);
            }
        }
        let table = |kind, at| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 24,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [32, 1, 1],
            }),
            code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn bvh_lift_multi_exit_trampoline_hit_miss_and_zero_exit_return_validate() {
        for (label, mode) in [
            ("converging_trampolines", 0u8),
            ("distinct_hit_miss_exits", 1u8),
            ("zero_exit_direct_return", 2u8),
        ] {
            let native = synthetic_multi_or_zero_exit_rt_program(mode);
            let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let plan = analyze(&p, &st, &res, &native)
                .unwrap_or_else(|e| panic!("{label}: analyze failed: {e}"));
            assert_eq!(plan.regions.len(), 1, "{label}: expected 1 region");
            match mode {
                0 => assert!(matches!(plan.regions[0].exit, RegionExit::Single { .. }), "{label}"),
                1 => assert!(matches!(plan.regions[0].exit, RegionExit::HitMiss { .. }), "{label}"),
                _ => assert!(matches!(plan.regions[0].exit, RegionExit::Return), "{label}"),
            }
            let mut hw = with_hwrt_shaders(true, || lower_synthetic(&native));
            assert!(
                !hw.root_srvs.contains(&SLOT_MEMORY) && !hw.root_uavs.contains(&SLOT_FAULTS),
                "{label}: HWRT must drop SLOT_MEMORY/SLOT_FAULTS"
            );
            #[cfg(windows)]
            if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
                v.validate(&mut hw.dxil)
                    .unwrap_or_else(|e| panic!("{label}: dxil.dll validation failed: {e}"));
            }
            #[cfg(windows)]
            if let Ok(host) = crate::emit::host::Host::new(false) {
                host.compute_pipeline(&hw)
                    .unwrap_or_else(|e| panic!("{label}: RX 6800 CreateComputePipelineState failed: {e}"));
            }
        }
    }

    #[test]
    fn rt_lift_env_and_skip_filter_parsing() {
        // `VICTORY_RT_LIFT` parser (default ON when unset or "1"; disabled on "0"/"false"/"off"/"no").
        assert!(parse_rt_lift_enabled(None));
        assert!(parse_rt_lift_enabled(Some("1")));
        assert!(parse_rt_lift_enabled(Some("true")));
        assert!(!parse_rt_lift_enabled(Some("0")));
        assert!(!parse_rt_lift_enabled(Some(" 0 ")));
        assert!(!parse_rt_lift_enabled(Some("false")));
        assert!(!parse_rt_lift_enabled(Some("off")));
        assert!(!parse_rt_lift_enabled(Some("no")));

        // `VICTORY_RT_LIFT_SKIP` parser (empty, `all`/`*`, hex hash prefix, `len:`, `#n`, `#a-b`).
        let empty = parse_rt_lift_skip(None);
        assert!(empty.is_empty());
        assert!(!empty.matches(0x0123_4567_89ab_cdef, 4096, 0));

        let all = parse_rt_lift_skip(Some("all"));
        assert!(all.matches(0, 0, 0));
        assert!(parse_rt_lift_skip(Some("*")).matches(1, 2, 3));

        let code = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let h = code_hash_u64(&code);
        let hex_prefix = format!("{h:016x}")[..10].to_owned();
        let filt = parse_rt_lift_skip(Some(&format!("{hex_prefix}, len:1234, #2, #5-7")));
        assert!(filt.matches(h, 8, 99), "hex prefix match");
        assert!(!filt.matches(h ^ 0xFF00_0000_0000_0000, 8, 99), "mismatched hash");
        assert!(filt.matches(0, 1234, 99), "len match");
        assert!(filt.matches(0, 8, 2), "ordinal single match");
        assert!(filt.matches(0, 8, 5), "ordinal range lo");
        assert!(filt.matches(0, 8, 6), "ordinal range mid");
        assert!(filt.matches(0, 8, 7), "ordinal range hi");
        assert!(!filt.matches(0, 8, 4), "ordinal outside range");
        assert!(!filt.matches(0, 8, 8), "ordinal outside range");
    }

    #[cfg(windows)]
    #[test]
    fn bvh_lift_live_gtavi_rt_shaders_compile_on_rx6800() {
        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let Ok(host) = crate::emit::host::Host::new(false) else {
            return;
        };
        let mut validator = Validator::load(Validator::default_path().as_deref()).ok();
        let live12: HashSet<&str> = [
            "32ed072b9f845048",
            "f607780aa8e502d0",
            "36f04a4ed0ad1d9b",
            "559d9f0184e15fe3",
            "0873f80dd84a3c5c",
            "caf96a3229145fa6",
            "3592426e3e9142d8",
            "b58eb3ca6ee46427",
            "17829ac71aab4e8d",
            "a1b20bc47e3c9597",
            "e8c962358d862e3f",
            "afeea48bbb9913ad",
        ]
        .into_iter()
        .collect();

        let mut compiled = 0usize;
        let mut pos = 0usize;
        while pos + 37 <= data.len() {
            let stage = data[pos];
            let hash_hex: String = data[pos + 1..pos + 9]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let blob = &data[pos..pos + len];
            pos += len;
            if stage != 5 || !live12.contains(hash_hex.as_str()) {
                continue;
            }
            let c = Container::parse(blob).unwrap();
            let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).unwrap();
            let native = crate::native_programs(dxil.data)
                .unwrap()
                .into_iter()
                .find(|p| p.stage == HwStage::Cs)
                .unwrap();
            let p = crate::spill::build(&native).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let mut hw = with_hwrt_shaders(true, || {
                crate::emit::emit_with_retries(&c, &native, &p, &st, &io, &res)
            })
            .unwrap_or_else(|e| panic!("{hash_hex}: emit failed: {e}"));
            assert!(
                !hw.root_srvs.contains(&SLOT_MEMORY) && !hw.root_uavs.contains(&SLOT_FAULTS),
                "{hash_hex}: must have 0 SLOT_MEMORY/SLOT_FAULTS refs"
            );
            if let Some(v) = validator.as_mut() {
                v.validate(&mut hw.dxil)
                    .unwrap_or_else(|e| panic!("{hash_hex}: dxil.dll validate failed: {e}"));
            }
            let t0 = std::time::Instant::now();
            host.compute_pipeline(&hw)
                .unwrap_or_else(|e| panic!("{hash_hex}: RX 6800 CreateComputePipelineState failed: {e}"));
            let dt = t0.elapsed();
            assert!(
                dt.as_secs() < 3,
                "{hash_hex}: RX 6800 compile took {dt:?} (limit 3s)"
            );
            compiled += 1;
        }
        assert_eq!(compiled, live12.len(), "expected all 12 live GTA VI RT shaders compiled on RX 6800");
    }

    #[cfg(windows)]
    #[test]
    fn bvh_lift_live_gtavi_list513_rt_shaders_dispatch_on_rx6800() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::core::Interface;

        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let Ok(host) = crate::emit::host::Host::new(false) else {
            return;
        };
        let mut validator = Validator::load(Validator::default_path().as_deref()).ok();
        let targets: HashSet<&str> = [
            "32ed072b9f845048",
            "f22a76fcb967ee59",
            "3592426e3e9142d8",
            "6d7fe7745ab9c6d8",
        ]
        .into_iter()
        .collect();

        // Build a real 1-triangle BLAS + 1-instance TLAS and dispatch all 4 lifted RT shaders
        // from `victory host list 513` on live RX 6800 against null and populated TLASes.
        unsafe {
            let dev = &host.device;
            let Ok(dev5) = dev.cast::<ID3D12Device5>() else {
                return;
            };
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("queue");
            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("alloc");
            let list: ID3D12GraphicsCommandList4 = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("list");
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let mut fence_val = 0u64;
            let wait_gpu = |q: &ID3D12CommandQueue, f: &ID3D12Fence, val: &mut u64| -> std::time::Duration {
                *val += 1;
                q.Signal(f, *val).unwrap();
                let t0 = std::time::Instant::now();
                while f.GetCompletedValue() < *val {
                    if dev.GetDeviceRemovedReason().is_err() || t0.elapsed().as_secs() >= 5 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                t0.elapsed()
            };

            let make_buf = |heap_ty: D3D12_HEAP_TYPE,
                            size: u64,
                            flags: D3D12_RESOURCE_FLAGS,
                            state: D3D12_RESOURCE_STATES|
             -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap_ty,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: size,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .expect("CreateCommittedResource");
                r.unwrap()
            };

            let tri: [f32; 9] = [-10.0, -10.0, 1.0, 10.0, -10.0, 1.0, 0.0, 10.0, 1.0];
            let vb = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut p = std::ptr::null_mut();
            vb.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(tri.as_ptr(), p.cast::<f32>(), 9);
            vb.Unmap(0, None);

            let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vb.GetGPUVirtualAddress(),
                            StrideInBytes: 12,
                        },
                    },
                },
            };
            let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: &geom,
                },
            };
            let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            dev5.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info);
            let blas = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                blas_info.ResultDataMaxSizeInBytes.max(256),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            );
            let scratch = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                blas_info.ScratchDataSizeInBytes.max(65536),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            );

            #[repr(C)]
            struct InstDesc {
                xform: [[f32; 4]; 3],
                id_mask: u32,
                contrib_flags: u32,
                blas_va: u64,
            }
            let inst_buf = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            inst_buf.Map(0, None, Some(&mut p)).unwrap();
            *(p.cast::<InstDesc>()) = InstDesc {
                xform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                id_mask: (0xFF << 24) | 1,
                contrib_flags: 0,
                blas_va: blas.GetGPUVirtualAddress(),
            };
            inst_buf.Unmap(0, None);

            let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: inst_buf.GetGPUVirtualAddress(),
                },
            };
            let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            dev5.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_info);
            let tlas = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                tlas_info.ResultDataMaxSizeInBytes.max(256),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            );
            let tlas_scratch = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                tlas_info.ScratchDataSizeInBytes.max(65536),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            );

            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: blas.GetGPUVirtualAddress(),
                    Inputs: blas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            let uav_bar = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::transmute_copy(&blas),
                    }),
                },
            };
            list.ResourceBarrier(&[uav_bar]);
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: tlas.GetGPUVirtualAddress(),
                    Inputs: tlas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: tlas_scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close().unwrap();
            let raw_list: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(raw_list)]);
            let _ = wait_gpu(&queue, &fence, &mut fence_val);
            assert!(dev.GetDeviceRemovedReason().is_ok(), "TLAS build failed");

            let zero_buf = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                65536,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            zero_buf.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p.cast::<u8>(), 0, 65536);
            zero_buf.Unmap(0, None);

            let nonzero_buf = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                65536,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            nonzero_buf.Map(0, None, Some(&mut p)).unwrap();
            let slice = std::slice::from_raw_parts_mut(p.cast::<u32>(), 65536 / 4);
            for (idx, w) in slice.iter_mut().enumerate() {
                *w = match idx % 4 {
                    0 => 0.5f32.to_bits(),
                    1 => 0.0f32.to_bits(),
                    2 => 1.0f32.to_bits(),
                    _ => 10.0f32.to_bits(),
                };
            }
            nonzero_buf.Unmap(0, None);

            let uav_buf = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                65536,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let geom_table = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                2112 * 1024,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            geom_table.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p.cast::<u8>(), 0, 2112 * 1024);
            *(p.cast::<u32>()) = 1;
            let rec1 = p.cast::<u8>().add(0x10000 + 32).cast::<u32>();
            *rec1.add(0) = 2;
            *rec1.add(4) = 12;
            *rec1.add(5) = 6;
            geom_table.Unmap(0, None);

            let view_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 256,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let samp_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let vstep = dev
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let sstep = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
                as usize;
            let vstart = view_heap.GetCPUDescriptorHandleForHeapStart();
            let raw_srv_desc = |bytes: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: bytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            for i in 0..256usize {
                let mut h = vstart;
                h.ptr += i * vstep;
                if i == 1 {
                    let tdesc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_UNKNOWN,
                        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            RaytracingAccelerationStructure:
                                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                                    Location: tlas.GetGPUVirtualAddress(),
                                },
                        },
                    };
                    dev.CreateShaderResourceView(None, Some(&tdesc), h);
                } else if i == 2 {
                    dev.CreateShaderResourceView(&vb, Some(&raw_srv_desc(256)), h);
                } else if i >= 128 {
                    dev.CreateShaderResourceView(&nonzero_buf, Some(&raw_srv_desc(65536)), h);
                } else {
                    dev.CreateShaderResourceView(&zero_buf, Some(&raw_srv_desc(65536)), h);
                }
            }
            for i in 0..16usize {
                let mut h = samp_heap.GetCPUDescriptorHandleForHeapStart();
                h.ptr += i * sstep;
                dev.CreateSampler(
                    &D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxAnisotropy: 1,
                        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    },
                    h,
                );
            }

            let prev_limit = crate::emit::view_heap_limit();
            crate::emit::set_view_heap_limit(255);
            let mut dispatched = 0usize;
            let mut pos = 0usize;
            while pos + 37 <= data.len() {
                let stage = data[pos];
                let hash_hex: String = data[pos + 1..pos + 9]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
                pos += 37;
                if pos + len > data.len() {
                    break;
                }
                let blob = &data[pos..pos + len];
                pos += len;
                if stage != 5 || !targets.contains(hash_hex.as_str()) {
                    continue;
                }
                let c = Container::parse(blob).unwrap();
                let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).unwrap();
                let native = crate::native_programs(dxil.data)
                    .unwrap()
                    .into_iter()
                    .find(|p| p.stage == HwStage::Cs)
                    .unwrap();
                let p_ir = crate::spill::build(&native).unwrap();
                let st = structure::structure(&p_ir).unwrap();
                let res = resource::track(&p_ir, &native.layout, native.stage, Some(&st)).unwrap();
                let io = crate::io::raise(&p_ir, &native).unwrap();
                for skip_far in [false, true] {
                    let sf_tag = if skip_far { "skip_far=1" } else { "skip_far=0" };
                    let mut hw = with_hwrt_shaders(true, || {
                        with_rt_skip_far(skip_far, || {
                            crate::emit::emit_with_retries(&c, &native, &p_ir, &st, &io, &res)
                        })
                    })
                    .unwrap_or_else(|e| panic!("{hash_hex} ({sf_tag}): emit failed: {e}"));
                    if let Some(v) = validator.as_mut() {
                        v.validate(&mut hw.dxil).unwrap_or_else(|e| {
                            panic!("{hash_hex} ({sf_tag}): dxil.dll validate failed: {e}")
                        });
                    }
                    let root = host
                        .root_signature_for(&[(&hw, D3D12_SHADER_VISIBILITY_ALL)])
                        .unwrap();
                    let pso = host.compute_pipeline_with(&root, &hw.dxil).unwrap();

                    for (mode_name, tlas_slot_val, tbl_base) in [
                        ("null_tlas", 0u32, 0u32),
                        ("live_tlas_zero", 1u32, 0u32),
                        ("live_tlas_nonzero", 1u32, 128u32),
                    ] {
                        alloc.Reset().unwrap();
                        list.Reset(&alloc, &pso).unwrap();
                        list.SetDescriptorHeaps(&[Some(view_heap.clone()), Some(samp_heap.clone())]);
                        list.SetComputeRootSignature(&root);
                        let mut consts = vec![0u32; hw.user_data_dwords().max(1) as usize];
                        for ud in &hw.user_data {
                            let idx = ud.index as usize;
                            if idx >= consts.len() {
                                continue;
                            }
                            match ud.root {
                                crate::RootType::Other(k) if k == crate::emit::USER_RTAS_SLOT => {
                                    consts[idx] = tlas_slot_val;
                                }
                                crate::RootType::Table => {
                                    consts[idx] = tbl_base;
                                }
                                crate::RootType::Constants => {
                                    consts[idx] = if tbl_base != 0 { 16 } else { 0 };
                                }
                                _ => {}
                            }
                        }
                        list.SetComputeRoot32BitConstants(
                            0,
                            consts.len() as u32,
                            consts.as_ptr().cast(),
                            0,
                        );
                        let mut views: Vec<(u8, u8)> = Vec::new();
                        views.extend(hw.root_cbvs.iter().map(|&r| (r, 0)));
                        views.extend(hw.root_srvs.iter().map(|&r| (r, 1)));
                        views.extend(hw.root_uavs.iter().map(|&r| (r, 2)));
                        views.sort_unstable();
                        views.dedup();
                        for (pi, (slot, kind)) in views.iter().enumerate() {
                            let param = (pi + 1) as u32;
                            match kind {
                                0 => list.SetComputeRootConstantBufferView(
                                    param,
                                    if tbl_base != 0 {
                                        nonzero_buf.GetGPUVirtualAddress()
                                    } else {
                                        zero_buf.GetGPUVirtualAddress()
                                    },
                                ),
                                1 => {
                                    let va = if *slot == crate::emit::SLOT_RT_GEOM_TABLE {
                                        geom_table.GetGPUVirtualAddress()
                                    } else if tbl_base != 0 {
                                        nonzero_buf.GetGPUVirtualAddress()
                                    } else {
                                        zero_buf.GetGPUVirtualAddress()
                                    };
                                    list.SetComputeRootShaderResourceView(param, va);
                                }
                                _ => list.SetComputeRootUnorderedAccessView(
                                    param,
                                    uav_buf.GetGPUVirtualAddress(),
                                ),
                            }
                        }
                        list.Dispatch(4, 4, 1);
                        list.Close().unwrap();
                        let raw_list: ID3D12CommandList = list.cast().unwrap();
                        queue.ExecuteCommandLists(&[Some(raw_list)]);
                        let dt = wait_gpu(&queue, &fence, &mut fence_val);
                        assert!(
                            fence.GetCompletedValue() >= fence_val,
                            "{hash_hex} ({sf_tag}) {mode_name} timed out after {dt:?}"
                        );
                        assert!(
                            dev.GetDeviceRemovedReason().is_ok(),
                            "{hash_hex} ({sf_tag}) {mode_name} triggered device removal"
                        );
                    }
                }
                dispatched += 1;
            }
            crate::emit::set_view_heap_limit(prev_limit);
            assert_eq!(
                dispatched,
                targets.len(),
                "expected all 4 list-513 RT shaders dispatched on RX 6800"
            );
        }
    }

    #[test]
    fn bvh_lift_r4_post_hit_disjoint_and_skip_container_hash() {
        // 1. Verify container BLAKE3 hash matching via `with_shader_hash` + `VICTORY_RT_LIFT_SKIP`
        //    so DRED hashes like `6d7fe7745ab9c6d8` skip lifting directly (in addition to FNV-1a).
        let skip_exact = parse_rt_lift_skip(Some("6d7fe7745ab9c6d8"));
        let skip_prefix = parse_rt_lift_skip(Some("6d7fe774"));
        let dummy_code_hash = 0x1122_3344_5566_7788u64;
        assert!(skip_exact.matches_with_container_hash(
            Some("6d7fe7745ab9c6d8"),
            dummy_code_hash,
            29740,
            0
        ));
        assert!(skip_prefix.matches_with_container_hash(
            Some("6d7fe7745ab9c6d8"),
            dummy_code_hash,
            29740,
            0
        ));
        assert!(!skip_exact.matches_with_container_hash(
            Some("32ed072b9f845048"),
            dummy_code_hash,
            29740,
            0
        ));
        let seen_inside = with_shader_hash("6d7fe7745ab9c6d8", || {
            CURRENT_SHADER_HASH.with(|c| {
                let h = c.borrow();
                skip_exact.matches_with_container_hash(h.as_deref(), dummy_code_hash, 29740, 0)
            })
        });
        assert!(seen_inside, "with_shader_hash must expose container hash inside closure");
        let cleared_after = CURRENT_SHADER_HASH.with(|c| c.borrow().is_none());
        assert!(cleared_after, "with_shader_hash must restore None on exit");

        // 2. Verify across all 64 real GTA VI cached RT compute shaders (when present):
        //    - 0 overlap between `elided_header_loads` and `post_hit_rewrites`
        //    - 0 `post_hit_rewrites` inside `skipped_blocks`
        //    - On `6d7fe7745ab9c6d8`: all 7 regions have `FORCE_OPAQUE | SKIP_PROCEDURAL_PRIMITIVES`,
        //      `commit_non_opaque == false`, `r0..=r5` all have `needs_geom_table == true`,
        //      `b127i11`/`b556i11`/`b661i11` are `GeometryIndexShifted8` (never header-elided),
        //      and `b561` (`r1+r2`) / `b666` (`r4+r5`) merge across BOTH cascade regions!
        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else { return };
        let mut pos = 0usize;
        let mut checked = 0usize;
        let mut checked_6d7fe774 = false;
        while pos + 37 <= data.len() {
            let stage = data[pos];
            let hash_hex: String = data[pos + 1..pos + 9]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let blob = &data[pos..pos + len];
            pos += len;
            if stage != 5 {
                continue;
            }
            let Ok(c) = Container::parse(blob) else { continue };
            let Some(dx) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
                continue;
            };
            let Ok(progs) = crate::native_programs(dx.data) else {
                continue;
            };
            let Some(nat) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else {
                continue;
            };
            let has_bvh = nat.code.chunks_exact(4).any(|b| {
                let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                (w >> 26) == 0x3C && matches!(((w >> 18) & 0x7F) | ((w & 1) << 7), 0xE6 | 0xE7)
            });
            if !has_bvh {
                continue;
            }
            let p = crate::spill::build(&nat).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &nat.layout, nat.stage, Some(&st)).unwrap();
            if res.bvh.is_empty() {
                continue;
            }
            let plan = analyze(&p, &st, &res, &nat).unwrap();
            checked += 1;

            let overlap: Vec<Site> = plan
                .post_hit_rewrites
                .keys()
                .copied()
                .filter(|k| plan.elided_header_loads.contains_key(k))
                .collect();
            assert!(
                overlap.is_empty(),
                "shader {hash_hex}: elided_header_loads overlaps post_hit_rewrites at {overlap:?}"
            );
            let in_skipped: Vec<Site> = plan
                .post_hit_rewrites
                .keys()
                .copied()
                .filter(|(b, _)| plan.skipped_blocks.contains(b) || plan.region_by_header.contains_key(b))
                .collect();
            assert!(
                in_skipped.is_empty(),
                "shader {hash_hex}: post_hit_rewrites landed inside lifted loop blocks {in_skipped:?}"
            );

            let unhandled: Vec<(usize, usize, &str)> = res
                .scalar
                .iter()
                .filter(|&&(site, addr)| {
                    addr.param == MEMORY
                        && !plan.skipped_blocks.contains(&site.0)
                        && !plan.region_by_header.contains_key(&site.0)
                        && !plan.elided_header_loads.contains_key(&site)
                        && !plan.post_hit_rewrites.contains_key(&site)
                        && !plan.elided_memory_loads.contains(&site)
                })
                .map(|&(site, _)| (site.0, site.1, p.blocks[site.0].insts[site.1].name()))
                .collect();
            assert!(
                unhandled.is_empty(),
                "shader {hash_hex}: unhandled MEMORY sites remain: {unhandled:?}"
            );
            if hash_hex == "6d7fe7745ab9c6d8" {
                checked_6d7fe774 = true;
                assert_eq!(plan.regions.len(), 7);
                let want_flags = ray_flags::FORCE_OPAQUE | ray_flags::SKIP_PROCEDURAL_PRIMITIVES;
                for (ri, r) in plan.regions.iter().enumerate() {
                    assert!(!r.commit_non_opaque, "6d7fe774 r{ri} must not use software Proceed loop");
                    assert_eq!(
                        r.ray.dynamic_ray_flags & want_flags,
                        want_flags,
                        "6d7fe774 r{ri} must set FORCE_OPAQUE | SKIP_PROCEDURAL_PRIMITIVES"
                    );
                }
                for ri in 0..6 {
                    assert!(
                        plan.regions[ri].needs_geom_table,
                        "6d7fe774 r{ri} must enable t252 triangle vertex fetch (r1/r4 must not steal r2/r5)"
                    );
                }
                for site in [(127, 11), (129, 11), (556, 11), (558, 11), (661, 11), (663, 11)] {
                    assert!(
                        !plan.elided_header_loads.contains_key(&site),
                        "6d7fe774 {site:?} must not be header-elided"
                    );
                    assert_eq!(
                        plan.post_hit_rewrites.get(&site).map(|rw| rw.fields.as_slice()),
                        Some(&[CommittedField::GeometryIndexShifted8][..]),
                        "6d7fe774 {site:?} must be rewritten as GeometryIndexShifted8"
                    );
                }
                // True `TLAS_VA + 0x30` header loads before r2 / r5 must be header-elided, not InstanceId!
                for site in [(254, 12), (464, 12)] {
                    assert!(
                        plan.elided_header_loads.contains_key(&site),
                        "6d7fe774 {site:?} must stay elided as TLAS_VA + 0x30 header load"
                    );
                }
                // `b561` (`r1+r2` cascade) and `b666` (`r4+r5` cascade) must merge across BOTH regions!
                let rw561 = plan.post_hit_rewrites.get(&(561, 48)).expect("b561i48 TriangleVertex");
                assert!(
                    rw561.pred_regions.iter().any(|&(_, r)| r == Some(1))
                        && rw561.pred_regions.iter().any(|&(_, r)| r == Some(2)),
                    "b561 must merge r1 + r2, got {:?}",
                    rw561.pred_regions
                );
                let rw666 = plan.post_hit_rewrites.get(&(666, 49)).expect("b666i49 TriangleVertex");
                assert!(
                    rw666.pred_regions.iter().any(|&(_, r)| r == Some(4))
                        && rw666.pred_regions.iter().any(|&(_, r)| r == Some(5)),
                    "b666 must merge r4 + r5, got {:?}",
                    rw666.pred_regions
                );
                // Confirm `6d7fe7745ab9c6d8` matches `should_skip_lift` via container hash!
                assert!(skip_exact.matches_with_container_hash(
                    Some(&hash_hex),
                    code_hash_u64(&nat.code),
                    nat.code.len(),
                    0
                ));
            }
        }
        assert!(checked >= 64, "expected >=64 cached GTA VI RT shaders, got {checked}");
        assert!(checked_6d7fe774, "expected 6d7fe7745ab9c6d8 in known-shaders.bin");
    }

    #[test]
    fn bvh_lift_visibility_only_accept_first_hit_and_rt_max_dist() {
        // 1. Verify `VICTORY_RT_MAX_DIST` parser & canonical cache tag.
        assert_eq!(parse_rt_max_dist(None), None);
        assert_eq!(parse_rt_max_dist(Some("")), None);
        assert_eq!(parse_rt_max_dist(Some("   ")), None);
        assert_eq!(parse_rt_max_dist(Some("0")), None);
        assert_eq!(parse_rt_max_dist(Some("0.0")), None);
        assert_eq!(parse_rt_max_dist(Some("-5.0")), None);
        assert_eq!(parse_rt_max_dist(Some("NaN")), None);
        assert_eq!(parse_rt_max_dist(Some("inf")), None);
        assert_eq!(parse_rt_max_dist(Some("garbage")), None);
        assert_eq!(parse_rt_max_dist(Some("120")), Some(120.0));
        assert_eq!(parse_rt_max_dist(Some(" 120.0 ")), Some(120.0));
        assert_eq!(rt_max_dist_cache_tag(Some("0")), None);
        assert_eq!(
            rt_max_dist_cache_tag(Some("120")),
            rt_max_dist_cache_tag(Some("120.0"))
        );
        assert_ne!(
            rt_max_dist_cache_tag(Some("120.0")),
            rt_max_dist_cache_tag(Some("60.0"))
        );

        // 2. Verify synthetic visibility-only region (`mode == 2`, zero post-loop closest-hit reads)
        //    vs closest-hit region (`mode == 0`, reads `RayT` via `v3`).
        let vis_native = synthetic_multi_or_zero_exit_rt_program(2);
        let vis_p = ir::build(&vis_native.code, vis_native.wave64, vis_native.vgprs).unwrap();
        let vis_st = structure::structure(&vis_p).unwrap();
        let vis_res = resource::track(&vis_p, &vis_native.layout, vis_native.stage, Some(&vis_st)).unwrap();
        let vis_plan = analyze(&vis_p, &vis_st, &vis_res, &vis_native).unwrap();
        assert_eq!(vis_plan.regions.len(), 1);
        assert!(
            vis_plan.regions[0].visibility_only,
            "zero-attribute synthetic region must be marked visibility_only"
        );
        let vis_flags = ray_flags::FORCE_OPAQUE
            | ray_flags::SKIP_PROCEDURAL_PRIMITIVES
            | ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        assert_eq!(vis_flags, 0x205);
        assert_eq!(vis_plan.regions[0].ray.dynamic_ray_flags & vis_flags, vis_flags);
        assert_eq!(vis_plan.regions[0].ray.const_ray_flags & vis_flags, vis_flags);

        let hit_native = synthetic_multi_or_zero_exit_rt_program(0);
        let hit_p = ir::build(&hit_native.code, hit_native.wave64, hit_native.vgprs).unwrap();
        let hit_st = structure::structure(&hit_p).unwrap();
        let hit_res = resource::track(&hit_p, &hit_native.layout, hit_native.stage, Some(&hit_st)).unwrap();
        let hit_plan = analyze(&hit_p, &hit_st, &hit_res, &hit_native).unwrap();
        assert_eq!(hit_plan.regions.len(), 1);
        assert!(
            !hit_plan.regions[0].visibility_only,
            "closest-hit region consuming RayT must NOT be marked visibility_only"
        );
        assert_eq!(
            hit_plan.regions[0].ray.const_ray_flags & ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            0
        );

        // 3. Verify `VICTORY_RT_MAX_DIST` DXIL emission: `None` is byte-identical to default;
        //    `Some(120.0)` emits valid DXIL with `fmin` clamp and 0 SLOT_MEMORY refs.
        let base_hw = with_hwrt_shaders(true, || with_rt_max_dist(None, || lower_synthetic(&hit_native)));
        let def_hw = with_hwrt_shaders(true, || lower_synthetic(&hit_native));
        assert_eq!(base_hw.dxil, def_hw.dxil, "RT_MAX_DIST=None must stay byte-identical");
        let mut capped_hw =
            with_hwrt_shaders(true, || with_rt_max_dist(Some(120.0), || lower_synthetic(&hit_native)));
        assert_ne!(capped_hw.dxil, base_hw.dxil, "RT_MAX_DIST=120.0 must emit t_max clamp");
        assert!(
            !capped_hw.root_srvs.contains(&SLOT_MEMORY) && !capped_hw.root_uavs.contains(&SLOT_FAULTS)
        );
        #[cfg(windows)]
        if let Ok(mut validator) = Validator::load(Validator::default_path().as_deref()) {
            validator
                .validate(&mut capped_hw.dxil)
                .expect("RT_MAX_DIST=120.0 DXIL must pass dxil.dll validation");
        }

        // 4. Audit all 64 real GTA VI RT shaders in `known-shaders.bin` for visibility-only
        //    `ACCEPT_FIRST_HIT_AND_END_SEARCH` qualification & soundness invariants.
        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let mut pos = 0usize;
        let mut total_shaders = 0usize;
        let mut shaders_with_vis = 0usize;
        let mut shaders_all_vis = 0usize;
        let mut total_regions = 0usize;
        let mut vis_regions = 0usize;
        let mut vis_zero_attr = 0usize;
        let mut vis_bool_ray_t = 0usize;
        let mut newly_vis_regions = 0usize;
        let mut already_afh_regions = 0usize;
        let mut far_cascade_regions = 0usize;
        let mut far_cascade_shaders = 0usize;
        let mut reason_geom = 0usize;
        let mut reason_post_hit = 0usize;
        let mut reason_ray_t_only = 0usize;
        let mut reason_bary_or_ff = 0usize;
        let mut dynamic_tlas_shaders = 0usize;
        let mut dynamic_tlas_regions = 0usize;
        let mut dynamic_tlas_vis = 0usize;
        while pos + 37 <= data.len() {
            let stage = data[pos];
            let hash_hex: String = data[pos + 1..pos + 9]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let blob = &data[pos..pos + len];
            pos += len;
            if stage != 5 {
                continue;
            }
            let Ok(c) = Container::parse(blob) else { continue };
            let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
                continue;
            };
            let Ok(progs) = crate::native_programs(dxil.data) else {
                continue;
            };
            let Some(nat) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else {
                continue;
            };
            let maybe_bvh = nat.code.chunks_exact(4).any(|b| {
                let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                (w >> 26) == 0x3C && matches!(((w >> 18) & 0x7F) | ((w & 1) << 7), 0xE6 | 0xE7)
            });
            if !maybe_bvh {
                continue;
            }
            let Ok(p) = crate::spill::build(&nat) else { continue };
            let Ok(st) = structure::structure(&p) else { continue };
            let Ok(res) = resource::track(&p, &nat.layout, nat.stage, Some(&st)) else {
                continue;
            };
            if res.bvh.is_empty() {
                continue;
            }
            let plan = analyze(&p, &st, &res, &nat)
                .unwrap_or_else(|e| panic!("shader {hash_hex}: analyze failed: {e}"));
            let az = Analyzer::new(&p, &st, &res, &nat);
            total_shaders += 1;
            let mut shader_vis_count = 0usize;
            let mut shader_far_count = 0usize;
            let mut has_dyn_tlas = false;
            for (ri, r) in plan.regions.iter().enumerate() {
                total_regions += 1;
                if r.is_secondary_far_cascade {
                    far_cascade_regions += 1;
                    shader_far_count += 1;
                }
                if r.tlas.is_dynamic() {
                    has_dyn_tlas = true;
                    dynamic_tlas_regions += 1;
                }
                let (_, orig_dyn, _, _) = az.inspect_loop_flags(&r.loop_blocks);
                let had_afh = (orig_dyn & ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0;
                if had_afh {
                    already_afh_regions += 1;
                }
                let zero_attr_vis = is_visibility_only_region(&plan, ri);
                let bool_ray_t_vis = !zero_attr_vis && az.is_boolean_ray_t_visibility_region(&plan, ri);
                let proven_vis = zero_attr_vis || bool_ray_t_vis;
                assert_eq!(r.visibility_only, proven_vis, "shader {hash_hex} r{ri}");
                if r.visibility_only {
                    shader_vis_count += 1;
                    vis_regions += 1;
                    if zero_attr_vis {
                        vis_zero_attr += 1;
                    } else {
                        vis_bool_ray_t += 1;
                    }
                    if r.tlas.is_dynamic() {
                        dynamic_tlas_vis += 1;
                    }
                    assert!(!r.needs_geom_table, "shader {hash_hex} r{ri}");
                    assert_eq!(r.ray.dynamic_ray_flags & vis_flags, vis_flags, "shader {hash_hex} r{ri}");
                    assert_eq!(r.ray.const_ray_flags & vis_flags, vis_flags, "shader {hash_hex} r{ri}");
                    if !had_afh {
                        newly_vis_regions += 1;
                    }
                } else {
                    let touches_post = plan.post_hit_rewrites.values().any(|rw| {
                        let t = rw.region_idx == ri
                            || rw.pred_regions.iter().any(|&(_, x)| x == Some(ri));
                        t && rw.fields.iter().any(|f| !matches!(f, CommittedField::Status | CommittedField::ConstZero))
                    });
                    let has_bary_ff = r.live_outs.values().any(|f| {
                        matches!(f, CommittedField::Barycentric(_) | CommittedField::FrontFaceByte | CommittedField::FrontFaceBool)
                    });
                    if r.needs_geom_table {
                        reason_geom += 1;
                    } else if touches_post {
                        reason_post_hit += 1;
                    } else if has_bary_ff {
                        reason_bary_or_ff += 1;
                    } else {
                        reason_ray_t_only += 1;
                    }
                }
            }
            if has_dyn_tlas {
                dynamic_tlas_shaders += 1;
            }
            if shader_vis_count > 0 {
                shaders_with_vis += 1;
            }
            if shader_far_count > 0 {
                far_cascade_shaders += 1;
            }
            if shader_vis_count == plan.regions.len() && !plan.regions.is_empty() {
                shaders_all_vis += 1;
            }
        }
        eprintln!(
            "GTA VI visibility-only audit: shaders={total_shaders}, shaders_with_vis={shaders_with_vis}, shaders_all_vis={shaders_all_vis}, regions={total_regions}, vis_regions={vis_regions} (zero_attr={vis_zero_attr}, bool_ray_t={vis_bool_ray_t}), newly_promoted_vis={newly_vis_regions}, already_afh={already_afh_regions}, far_cascade(shaders={far_cascade_shaders}, regions={far_cascade_regions}), non_vis(geom={reason_geom}, post_hit={reason_post_hit}, bary_ff={reason_bary_or_ff}, ray_t_only={reason_ray_t_only}), dyn_tlas(shaders={dynamic_tlas_shaders}, regions={dynamic_tlas_regions}, vis={dynamic_tlas_vis})"
        );
        assert!(total_shaders >= 64, "expected >=64 GTA VI RT shaders, got {total_shaders}");
        assert!(
            vis_regions >= 35,
            "expected boolean-RayT promotion to expand visibility-only ACCEPT_FIRST_HIT to >=35 regions, got {vis_regions}"
        );
    }

    #[test]
    fn bvh_lift_boolean_ray_t_promotion_live14_audit_and_rt_skip_far() {
        // 1. Verify `VICTORY_RT_SKIP_FAR` parser (default OFF = false).
        for raw in [None, Some(""), Some("   "), Some("0"), Some("false"), Some("off"), Some("NO")] {
            assert!(!parse_rt_skip_far(raw), "parse_rt_skip_far({raw:?}) must be false");
        }
        for raw in [Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("on"), Some("yes")] {
            assert!(parse_rt_skip_far(raw), "parse_rt_skip_far({raw:?}) must be true");
        }

        // 2. Synthetic boolean-`RayT` shadow test: `v3` (`RayT`) is ONLY compared with `t_max`
        //    (`v_cmp_lt_f32`) to build a boolean 0/1 mask, never used in float arithmetic or
        //    stored directly -> MUST promote to `visibility_only == true` and `0x205`.
        let mut bool_rt = synthetic_rt_program(true, false);
        let mut words: Vec<u32> = bool_rt
            .code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Replace trailing epilogue (`v_mov_b32 v20, v3` at len-5) with `v_cmp_lt_f32 vcc_lo, v3, 100.0; v_cndmask_b32 v20, 0, 1, vcc_lo`.
        let epi = words.len() - 6;
        assert_eq!(words[epi], 0x7E26_030A); // v_mov_b32 v19, v10
        assert_eq!(words[epi + 1], 0x7E28_0303); // v_mov_b32 v20, v3
        words.splice(
            epi + 1..epi + 2,
            [
                0x7C02_06FF,
                0x42C8_0000, // v_cmp_lt_f32 vcc_lo, 100.0f, v3 (true iff v3 > 100.0f)
                0xD501_0014,
                0x01A9_0380, // v_cndmask_b32 v20, 0, 1, vcc_lo
            ],
        );
        bool_rt.code = words.iter().flat_map(|x| x.to_le_bytes()).collect();

        let p_bool = ir::build(&bool_rt.code, bool_rt.wave64, bool_rt.vgprs).unwrap();
        let st_bool = structure::structure(&p_bool).unwrap();
        let res_bool = resource::track(&p_bool, &bool_rt.layout, bool_rt.stage, Some(&st_bool)).unwrap();
        let plan_bool = analyze(&p_bool, &st_bool, &res_bool, &bool_rt).unwrap();
        assert_eq!(plan_bool.regions.len(), 1);
        assert!(
            plan_bool.regions[0].visibility_only,
            "synthetic boolean-RayT comparison region must promote to visibility_only"
        );
        assert_eq!(
            plan_bool.regions[0].ray.const_ray_flags,
            ray_flags::FORCE_OPAQUE
                | ray_flags::SKIP_PROCEDURAL_PRIMITIVES
                | ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH
        );
        // Contrast: raw `synthetic_rt_program(true, false)` stores `v3` directly -> MUST NOT promote!
        let raw_rt = synthetic_rt_program(true, false);
        let p_raw = ir::build(&raw_rt.code, raw_rt.wave64, raw_rt.vgprs).unwrap();
        let st_raw = structure::structure(&p_raw).unwrap();
        let res_raw = resource::track(&p_raw, &raw_rt.layout, raw_rt.stage, Some(&st_raw)).unwrap();
        let plan_raw = analyze(&p_raw, &st_raw, &res_raw, &raw_rt).unwrap();
        assert!(!plan_raw.regions[0].visibility_only);
        assert_eq!(
            plan_raw.regions[0].ray.const_ray_flags,
            ray_flags::FORCE_OPAQUE | ray_flags::SKIP_PROCEDURAL_PRIMITIVES
        );

        let mut bool_hw = with_hwrt_shaders(true, || lower_synthetic(&bool_rt));
        assert!(!bool_hw.root_srvs.contains(&SLOT_MEMORY) && !bool_hw.root_uavs.contains(&SLOT_FAULTS));
        #[cfg(windows)]
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut bool_hw.dxil)
                .expect("synthetic boolean-RayT promoted DXIL must pass dxil.dll");
        }

        // 3. Audit all 14 live open-world GTA VI HWRT shaders (metrics + dxil.dll validation)
        //    AND validate `VICTORY_RT_SKIP_FAR=1` across all 64 real GTA VI RT shaders.
        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let live14: HashSet<&str> = [
            "32ed072b9f845048",
            "f607780aa8e502d0",
            "36f04a4ed0ad1d9b",
            "559d9f0184e15fe3",
            "0873f80dd84a3c5c",
            "caf96a3229145fa6",
            "3592426e3e9142d8",
            "b58eb3ca6ee46427",
            "17829ac71aab4e8d",
            "a1b20bc47e3c9597",
            "e8c962358d862e3f",
            "afeea48bbb9913ad",
            "6d7fe7745ab9c6d8",
            "f22a76fcb967ee59",
        ]
        .into_iter()
        .collect();

        #[cfg(windows)]
        let mut validator = Validator::load(Validator::default_path().as_deref()).ok();

        let mut pos = 0usize;
        let mut live14_seen = 0usize;
        let mut skip_far_validated = 0usize;
        let mut skip_far_changed_shaders = 0usize;
        while pos + 37 <= data.len() {
            let stage = data[pos];
            let hash_hex: String = data[pos + 1..pos + 9]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let blob = &data[pos..pos + len];
            pos += len;
            if stage != 5 {
                continue;
            }
            let Ok(c) = Container::parse(blob) else { continue };
            let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
                continue;
            };
            let Ok(progs) = crate::native_programs(dxil.data) else {
                continue;
            };
            let Some(nat) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else {
                continue;
            };
            let maybe_bvh = nat.code.chunks_exact(4).any(|b| {
                let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                (w >> 26) == 0x3C && matches!(((w >> 18) & 0x7F) | ((w & 1) << 7), 0xE6 | 0xE7)
            });
            if !maybe_bvh {
                continue;
            }
            let p = crate::spill::build(&nat).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &nat.layout, nat.stage, Some(&st)).unwrap();
            if res.bvh.is_empty() {
                continue;
            }
            let plan = analyze(&p, &st, &res, &nat).unwrap();
            let far_cnt = plan.regions.iter().filter(|r| r.is_secondary_far_cascade).count();

            if live14.contains(hash_hex.as_str()) {
                live14_seen += 1;
                let vis_cnt = plan.regions.iter().filter(|r| r.visibility_only).count();
                let t252_cnt = plan.regions.iter().filter(|r| r.needs_geom_table).count();
                let post_cnt = plan
                    .regions
                    .iter()
                    .enumerate()
                    .filter(|&(ri, r)| {
                        !r.visibility_only
                            && !r.needs_geom_table
                            && plan.post_hit_rewrites.values().any(|rw| {
                                (rw.region_idx == ri
                                    || rw.pred_regions.iter().any(|&(_, x)| x == Some(ri)))
                                    && rw
                                        .fields
                                        .iter()
                                        .any(|f| !matches!(f, CommittedField::Status | CommittedField::ConstZero))
                            })
                    })
                    .count();
                let ray_t_cnt = plan.regions.len() - vis_cnt - t252_cnt - post_cnt;

                let mut hw = with_hwrt_shaders(true, || {
                    with_rt_skip_far(false, || crate::emit::translate(blob).unwrap())
                });
                let m = crate::emit::bitcode::opt::take_last_hwrt_metrics()
                    .expect("HWRT metrics recorded");
                assert!(
                    !hw.root_srvs.contains(&SLOT_MEMORY) && !hw.root_uavs.contains(&SLOT_FAULTS),
                    "{hash_hex}: HWRT must have 0 SLOT_MEMORY/SLOT_FAULTS"
                );
                assert!(
                    m.alloc_rqs <= 2,
                    "{hash_hex}: pooled allocateRayQuery should be <=2, got {}",
                    m.alloc_rqs
                );
                assert_eq!(
                    m.proceed_calls, m.trace_calls,
                    "{hash_hex}: straight-line opaque Proceed should equal TraceRayInline count"
                );
                #[cfg(windows)]
                if let Some(v) = validator.as_mut() {
                    v.validate(&mut hw.dxil)
                        .unwrap_or_else(|e| panic!("{hash_hex} default HWRT dxil.dll failed: {e}"));
                }

                let mut far_note = String::from("no-far");
                if far_cnt > 0 {
                    let mut hw_sf = with_hwrt_shaders(true, || {
                        with_rt_skip_far(true, || crate::emit::translate(blob).unwrap())
                    });
                    let msf = crate::emit::bitcode::opt::take_last_hwrt_metrics()
                        .expect("HWRT skip-far metrics recorded");
                    assert_eq!(
                        msf.trace_calls,
                        m.trace_calls - far_cnt,
                        "{hash_hex}: VICTORY_RT_SKIP_FAR=1 must skip {far_cnt} Far traces"
                    );
                    assert!(
                        !hw_sf.root_srvs.contains(&SLOT_MEMORY)
                            && !hw_sf.root_uavs.contains(&SLOT_FAULTS),
                        "{hash_hex}: skip-far must have 0 SLOT_MEMORY/SLOT_FAULTS"
                    );
                    #[cfg(windows)]
                    if let Some(v) = validator.as_mut() {
                        v.validate(&mut hw_sf.dxil)
                            .unwrap_or_else(|e| panic!("{hash_hex} skip-far dxil.dll failed: {e}"));
                    }
                    far_note = format!(
                        "skip_far(dxil={}B insts={} tr={} comm={} live_tr={}/{})",
                        hw_sf.dxil.len(),
                        msf.total_insts,
                        msf.trace_calls,
                        msf.committed_calls,
                        msf.max_live_across_trace,
                        msf.avg_live_across_trace,
                    );
                }
                eprintln!(
                    "W33 LIVE14 {hash_hex}: regs={} (vis={vis_cnt}, ray_t={ray_t_cnt}, post={post_cnt}, t252={t252_cnt}, far={far_cnt}) | dxil={}B insts={} phis={} rq={} tr={} proc={} comm={} live_tr(max={},avg={}) | {far_note}",
                    plan.regions.len(),
                    hw.dxil.len(),
                    m.total_insts,
                    m.total_phis,
                    m.alloc_rqs,
                    m.trace_calls,
                    m.proceed_calls,
                    m.committed_calls,
                    m.max_live_across_trace,
                    m.avg_live_across_trace,
                );
            }

            // Validate `VICTORY_RT_SKIP_FAR=1` across all 64 real GTA VI RT shaders.
            let mut hw_sf = with_hwrt_shaders(true, || {
                with_rt_skip_far(true, || crate::emit::translate(blob).unwrap())
            });
            assert!(
                !hw_sf.root_srvs.contains(&SLOT_MEMORY) && !hw_sf.root_uavs.contains(&SLOT_FAULTS),
                "{hash_hex}: skip-far must have 0 SLOT_MEMORY/SLOT_FAULTS"
            );
            #[cfg(windows)]
            if let Some(v) = validator.as_mut() {
                v.validate(&mut hw_sf.dxil)
                    .unwrap_or_else(|e| panic!("{hash_hex} VICTORY_RT_SKIP_FAR=1 dxil.dll failed: {e}"));
            }
            skip_far_validated += 1;
            if far_cnt > 0 {
                skip_far_changed_shaders += 1;
            }
        }
        assert_eq!(live14_seen, 14, "expected all 14 live open-world GTA VI HWRT shaders");
        assert!(
            skip_far_validated >= 64,
            "expected >=64 shaders validated under VICTORY_RT_SKIP_FAR=1, got {skip_far_validated}"
        );
        assert!(
            skip_far_changed_shaders >= 25,
            "expected >=25 multi-cascade shaders with Far traces skipped, got {skip_far_changed_shaders}"
        );
    }

    #[test]
    fn bvh_lift_w34_cull_flags_o2w_pruning_and_skip_far_invariants() {
        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let live14: HashSet<&str> = [
            "32ed072b9f845048", "f607780aa8e502d0", "36f04a4ed0ad1d9b", "559d9f0184e15fe3",
            "0873f80dd84a3c5c", "caf96a3229145fa6", "3592426e3e9142d8", "b58eb3ca6ee46427",
            "17829ac71aab4e8d", "a1b20bc47e3c9597", "e8c962358d862e3f", "afeea48bbb9913ad",
            "6d7fe7745ab9c6d8", "f22a76fcb967ee59",
        ]
        .into_iter()
        .collect();

        let mut pos = 0usize;
        let mut live14_seen = 0usize;
        let mut live11_skip_far_seen = 0usize;
        let mut total_cull_back = 0usize;
        let mut total_cull_front = 0usize;
        let mut total_afh = 0usize;
        let mut live14_cull_back = 0usize;
        let mut live14_afh = 0usize;
        let mut total_o2w_live = 0usize;

        while pos + 37 <= data.len() {
            let stage = data[pos];
            let hash_hex: String = data[pos + 1..pos + 9]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let blob = &data[pos..pos + len];
            pos += len;
            if stage != 5 {
                continue;
            }
            let Ok(c) = Container::parse(blob) else { continue };
            let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { continue };
            let Ok(progs) = crate::native_programs(dxil.data) else { continue };
            let Some(nat) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else { continue };
            let maybe_bvh = nat.code.chunks_exact(4).any(|b| {
                let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                (w >> 26) == 0x3C && matches!(((w >> 18) & 0x7F) | ((w & 1) << 7), 0xE6 | 0xE7)
            });
            if !maybe_bvh {
                continue;
            }
            let p = crate::spill::build(&nat).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &nat.layout, nat.stage, Some(&st)).unwrap();
            if res.bvh.is_empty() {
                continue;
            }
            let plan = analyze(&p, &st, &res, &nat).unwrap();
            let is_l14 = live14.contains(hash_hex.as_str());
            if is_l14 {
                live14_seen += 1;
            }
            let far_cnt = plan.regions.iter().filter(|r| r.is_secondary_far_cascade).count();
            if is_l14 && far_cnt > 0 {
                live11_skip_far_seen += 1;
            }

            // 1. Verify `VICTORY_RT_SKIP_FAR=1` structural & merge-PHI invariants on every Far region:
            //    every post-hit rewrite referencing a Far region has a valid merge_block (not skipped),
            //    all referenced region indices are in-bounds, and every passthrough resolves before header.
            for (ri, r) in plan.regions.iter().enumerate() {
                let cb = (r.ray.const_ray_flags & ray_flags::CULL_BACK_FACING_TRIANGLES) != 0;
                let cf = (r.ray.const_ray_flags & ray_flags::CULL_FRONT_FACING_TRIANGLES) != 0;
                let afh = (r.ray.const_ray_flags & ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0;
                assert!(!(cb && cf), "{hash_hex} r{ri}: cannot set both CULL_BACK and CULL_FRONT");
                assert_eq!(
                    r.ray.const_ray_flags & (ray_flags::CULL_BACK_FACING_TRIANGLES | ray_flags::CULL_FRONT_FACING_TRIANGLES),
                    r.ray.dynamic_ray_flags & (ray_flags::CULL_BACK_FACING_TRIANGLES | ray_flags::CULL_FRONT_FACING_TRIANGLES),
                    "{hash_hex} r{ri}: static and dynamic cull flags must match"
                );
                if cb {
                    total_cull_back += 1;
                    if is_l14 { live14_cull_back += 1; }
                }
                if cf {
                    total_cull_front += 1;
                }
                if afh {
                    total_afh += 1;
                    if is_l14 { live14_afh += 1; }
                }
                if r.is_secondary_far_cascade {
                    assert!(ri > 0, "{hash_hex}: region 0 can never be a secondary Far cascade");
                    assert!(!plan.skipped_blocks.contains(&r.header), "{hash_hex} r{ri}: Far header cannot be skipped");
                    for &ex in &r.exit.exit_blocks() {
                        assert!(!plan.skipped_blocks.contains(&ex), "{hash_hex} r{ri}: Far exit block b{ex} cannot be skipped");
                    }
                }
            }
            for (&site, rw) in &plan.post_hit_rewrites {
                assert!(rw.region_idx < plan.regions.len(), "{hash_hex} {site:?}: owner out of range");
                assert!(!plan.skipped_blocks.contains(&site.0), "{hash_hex} {site:?}: rewrite inside skipped block");
                if !rw.pred_regions.is_empty() {
                    assert!(!plan.skipped_blocks.contains(&rw.merge_block), "{hash_hex} {site:?}: merge_block skipped");
                    for &(_, reg_opt) in &rw.pred_regions {
                        if let Some(ri) = reg_opt {
                            assert!(ri < plan.regions.len(), "{hash_hex} {site:?}: pred_region {ri} out of range");
                        }
                    }
                }
                for &f in &rw.fields {
                    if matches!(f, CommittedField::ObjectToWorld { .. }) {
                        total_o2w_live += 1;
                    }
                }
            }

            // 2. Pinpoint regressions on the 14 live open-world shaders.
            match hash_hex.as_str() {
                "32ed072b9f845048" => {
                    assert_eq!(plan.regions[0].ray.const_ray_flags, 0x211);
                }
                "559d9f0184e15fe3" => {
                    assert_eq!(plan.regions[0].ray.const_ray_flags, 0x215);
                }
                "f22a76fcb967ee59" => {
                    assert_eq!(plan.regions[0].ray.const_ray_flags, 0x211);
                }
                "6d7fe7745ab9c6d8" => {
                    for ri in 0..6 {
                        assert_eq!(plan.regions[ri].ray.const_ray_flags, 0x211, "6d7fe774 r{ri}");
                    }
                    assert_eq!(plan.regions[6].ray.const_ray_flags, 0x205, "6d7fe774 r6");
                    // Dead col-3 ObjectToWorld dwords under same-exec overwrite are pruned
                    // (10/48 dead rewrites eliminated -> 38 remaining; 216 -> 178 across all 64 RT shaders).
                    let o2w_6d: usize = plan
                        .post_hit_rewrites
                        .values()
                        .flat_map(|rw| rw.fields.iter())
                        .filter(|f| matches!(f, CommittedField::ObjectToWorld { .. }))
                        .count();
                    assert_eq!(
                        o2w_6d, 38,
                        "expected 6d7fe774 to prune 10/48 dead col-3 ObjectToWorld rewrites -> 38"
                    );
                }
                "17829ac71aab4e8d" => {
                    for (ri, r) in plan.regions.iter().enumerate() {
                        assert_eq!(r.ray.const_ray_flags, 0x211, "17829ac7 r{ri}");
                    }
                }
                "caf96a3229145fa6" => {
                    assert_eq!(plan.regions[0].ray.const_ray_flags, 0x201);
                }
                _ => {}
            }
        }
        eprintln!(
            "W34 HWRT AUDIT: live14={live14_seen}, live11_skip_far={live11_skip_far_seen}, cull_back={total_cull_back} (live14={live14_cull_back}), cull_front={total_cull_front}, afh={total_afh} (live14={live14_afh}), live_o2w_fields={total_o2w_live}"
        );
        assert_eq!(live14_seen, 14);
        assert_eq!(live11_skip_far_seen, 11);
        assert!(total_cull_back >= 80, "expected >=80 CULL_BACK_FACING regions across 64 shaders, got {total_cull_back}");
        assert!(live14_cull_back >= 26, "expected >=26 CULL_BACK_FACING regions on live14 shaders, got {live14_cull_back}");
        assert!(total_cull_front >= 1, "expected >=1 CULL_FRONT_FACING region across 64 shaders, got {total_cull_front}");
        assert!(total_afh >= 45, "expected >=45 AFH regions across 64 shaders, got {total_afh}");
        assert!(total_o2w_live <= 178, "expected dead ObjectToWorld pruning (216 -> <=178), got {total_o2w_live}");
    }
}
