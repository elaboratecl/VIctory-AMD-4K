//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// Full BLAKE3 content hash (avoids re-hashing container bytes in `known` / `translate_linked`).
    pub(crate) full_hash: [u8; 32],
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// Its part in the light probe (`crate::lightprobe`).
    #[cfg(windows)]
    pub(crate) probe: Option<crate::lightprobe::Role>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                full_hash: *full.as_bytes(),
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute").then(|| crate::ambient::role(bytes)).flatten(),
                #[cfg(windows)]
                probe: crate::lightprobe::on().then(|| crate::lightprobe::role(bytes)).flatten(),
                #[cfg(windows)]
                translated: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// Host DXIL bytecode extracted from `host.dxil` so idle shaders can
    /// drop their heap bytes after PSO creation (`trim_shader_bytecode`).
    dxil: Mutex<Option<Arc<[u8]>>>,
    dxil_used_ms: std::sync::atomic::AtomicU64,
    can_trim_dxil: bool,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory
    /// (`crate::shader_cache::analyze_container`); true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses
    /// (`crate::shader_cache::analyze_container`).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = {
                    if !crate::port_cbv::on() {
                        static LOGGED_PORT_CBV0: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !LOGGED_PORT_CBV0.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            tracing::info!(
                                native_256 = crate::port_cbv::native_256_on(),
                                "VICTORY_PORT_CBV=0 active: CBV/ResourceHeap shaders (~98.6% of early pipelines) translate to native CBV DXIL (prewarm offline via `VICTORY_PORT_CBV=0 victory warm --used` for MADE=0; non-CBV shaders reuse PORT_CBV=1 cache)"
                            );
                        }
                    }
                    let _translation = crate::timeline::span("pipeline: translate a shader");
                    victory_shader::bvh_lift::with_shader_hash(&self.hash, || {
                        translate(&self.container)
                    })
                };
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done
                        && let Some(dxil) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_deref()
                    {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if let Some(dxil) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_deref() {
                        KEPT[3].fetch_add(dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        victory_shader::native_programs(part.data).ok()
    }

    #[cfg(windows)]
    fn from_translated(source: &Shader, translated: Translated) -> Arc<Shader> {
        let cell = OnceLock::new();
        let _ = cell.set(Some(translated));
        Arc::new(Shader {
            stage: source.stage,
            full_hash: source.full_hash,
            hash: source.hash.clone(),
            container: source.container.clone(),
            ambient: source.ambient,
            probe: source.probe,
            translated: cell,
        })
    }

    /// Returns the host DXIL bytecode for pipeline compilation, reloading from
    /// `shader_cache` transparently if trimmed during an earlier sweep.
    pub(crate) fn dxil(&self) -> Option<Arc<[u8]>> {
        let t = self.translated()?;
        let now = crate::host::now_ms();
        t.dxil_used_ms.store(now, std::sync::atomic::Ordering::Relaxed);
        {
            let guard = t.dxil.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref bytes) = *guard {
                return Some(Arc::clone(bytes));
            }
        }
        let reloaded: Arc<[u8]> = crate::shader_cache::host_shader(&self.container).ok()?.dxil.into();
        let mut guard = t.dxil.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = match guard.as_ref() {
            Some(existing) => Arc::clone(existing),
            None => {
                KEPT[3].fetch_add(reloaded.len() as u64, std::sync::atomic::Ordering::Relaxed);
                *guard = Some(Arc::clone(&reloaded));
                reloaded
            }
        };
        t.dxil_used_ms.store(crate::host::now_ms(), std::sync::atomic::Ordering::Relaxed);
        Some(bytes)
    }
}

#[cfg(windows)]
struct LinkedPair {
    mesh: Arc<Shader>,
    pixel: Option<Arc<Shader>>,
}

#[cfg(windows)]
type LinkedKey = ([u8; 32], Option<[u8; 32]>);

/// Re-translates a mesh shader together with its paired pixel shader (if any)
/// so arbitrary mesh outputs unread by the pixel shader are pruned under
/// D3D12's 32 KiB mesh output limit (`victory_shader::emit::MESH_OUTPUT_LIMIT`).
#[cfg(windows)]
pub(crate) fn translate_linked(
    ms: &Shader,
    ps: Option<&Shader>,
) -> Option<(Arc<Shader>, Option<Arc<Shader>>)> {
    static LINKED: Mutex<Option<HashMap<LinkedKey, Option<LinkedPair>>>> = Mutex::new(None);
    let key: LinkedKey = (ms.full_hash, ps.map(|p| p.full_hash));
    if let Some(hit) = LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return hit
            .as_ref()
            .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    }
    let clone_meta = |orig: &Translated, mut host: victory_shader::emit::HostShader| {
        let tables = crate::draw::TablePlan::new(&orig.used, &host.root_indexed_views);
        let dxil: Arc<[u8]> = std::mem::take(&mut host.dxil).into();
        Translated {
            host,
            dxil: Mutex::new(Some(dxil)),
            dxil_used_ms: std::sync::atomic::AtomicU64::new(crate::host::now_ms()),
            can_trim_dxil: false,
            threads: orig.threads,
            used: orig.used.clone(),
            tables,
            stores: orig.stores,
            stores_by_address: orig.stores_by_address,
            picks: std::sync::atomic::AtomicU8::new(
                orig.picks.load(std::sync::atomic::Ordering::Relaxed),
            ),
        }
    };
    let result = match crate::shader_cache::linked_shaders(
        &ms.container,
        ps.map(|p| p.container.as_slice()),
    ) {
        Ok((ms_host, ps_host)) => {
            let ms_bytes = victory_shader::emit::mesh_output_bytes(&ms_host.dxil);
            let ms_orig = ms.translated()?;
            let mesh = Shader::from_translated(ms, clone_meta(ms_orig, ms_host));
            let pixel = match (ps, ps_host) {
                (Some(p), Some(host)) => {
                    let ps_orig = p.translated()?;
                    Some(Shader::from_translated(p, clone_meta(ps_orig, host)))
                }
                _ => None,
            };
            tracing::info!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                bytes = ms_bytes,
                "mesh and pixel linked under 32 KiB output budget"
            );
            Some(LinkedPair { mesh, pixel })
        }
        Err(e) => {
            tracing::warn!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                error = %e,
                "linked mesh/pixel translation failed; the pipeline is refused"
            );
            None
        }
    };
    let out = result
        .as_ref()
        .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(key, result);
    out
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let (mut host, cached_meta) = crate::shader_cache::host_shader_with_meta(container)?;
    let meta = match cached_meta {
        Some(meta) => meta,
        None => crate::shader_cache::analyze_container(container)?,
    };
    let dxil: Arc<[u8]> = std::mem::take(&mut host.dxil).into();
    let tables = crate::draw::TablePlan::new(&meta.used, &host.root_indexed_views);
    Ok(Translated {
        host,
        dxil: Mutex::new(Some(dxil)),
        dxil_used_ms: std::sync::atomic::AtomicU64::new(crate::host::now_ms()),
        can_trim_dxil: true,
        threads: meta.threads,
        used: meta.used,
        tables,
        stores: meta.stores,
        stores_by_address: meta.stores_by_address,
        picks: Default::default(),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1")) && is_builder(this)
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Sentinel value for [`Pipeline::cached_host`] indicating the pipeline
/// permanently has no host pipeline (lock-free negative cache).
#[cfg(windows)]
const HOST_NEGATIVE: usize = 1;

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Fast lock-free host pipeline pointer cache on the first cache line:
    /// `0` = pending, `1` = negative cache (permanently none), `> 1` = `*const host::HostPipeline`.
    #[cfg(windows)]
    cached_host: std::sync::atomic::AtomicUsize,
    /// Precomputed at creation: matches `VICTORY_SKIP_PIPELINES`.
    #[cfg(windows)]
    skipped: bool,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

#[inline]
fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.load(std::sync::atomic::Ordering::Relaxed)
        || p.bound.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
///
/// Uses a lock-free inline positive + negative pointer cache on [`Pipeline`]
/// so steady-state draws (~4,500/frame) and permanently dropped draws
/// (~270/frame) resolve with a single atomic load and zero pointer chasing.
#[cfg(windows)]
#[inline]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let cached = p.cached_host.load(std::sync::atomic::Ordering::Acquire);
    if cached > HOST_NEGATIVE {
        // SAFETY: `p.host` (`Arc<make::Pending>`) owns the `OnceLock<Option<HostPipeline>>`
        // for the entire lifetime of `Pipeline`, and its address is immutable once set.
        return Some(unsafe { &*(cached as *const host::HostPipeline) });
    }
    if cached == HOST_NEGATIVE {
        return None;
    }
    host_pipeline_slow(p)
}

#[cfg(windows)]
#[cold]
fn host_pipeline_slow(p: &Pipeline) -> Option<&host::HostPipeline> {
    match make::ready_state(&p.host) {
        make::ReadyState::Ready(hp) => {
            p.cached_host
                .store(std::ptr::from_ref(hp) as usize, std::sync::atomic::Ordering::Release);
            Some(hp)
        }
        make::ReadyState::Failed => {
            p.cached_host
                .store(HOST_NEGATIVE, std::sync::atomic::Ordering::Release);
            None
        }
        make::ReadyState::Pending => None,
    }
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Whether dropped draws/dispatches are tallied by reason (`VICTORY_DROP_LOG=1`
/// in release builds; always on with `diagnostics`).
#[cfg(windows)]
#[inline]
pub(crate) fn drop_log_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        true
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_DROP_LOG").is_some_and(|v| v != "0"))
    }
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason.
#[cfg(windows)]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Lock-free fast counter for the dominant RT-off drop reason (~2,000/frame across
/// parallel recording threads), avoiding `String` allocs and global `DROPS` lock contention.
#[cfg(windows)]
static DROPS_RT_OFF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
const RT_OFF_REASON: &str = "a stage of the ray-tracing structure builder, which is off";

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(windows)]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(windows)]
fn skipped_shader_in(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(windows)]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    if !p.skipped {
        return None;
    }
    skipped_shader_in(&p.shaders)
}

#[cfg(windows)]
#[inline]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && pipeline(this).skipped
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline.
#[cfg(windows)]
pub(crate) fn note_drop(this: This) {
    if !drop_log_on() {
        return;
    }
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why`.
#[cfg(windows)]
pub(crate) fn note_why(why: String) {
    if !drop_log_on() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(0, || format!("DROPPED {why}"));
    if why == RT_OFF_REASON {
        DROPS_RT_OFF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first.
#[cfg(windows)]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    if !drop_log_on() {
        return Vec::new();
    }
    let rt_off = DROPS_RT_OFF.swap(0, std::sync::atomic::Ordering::Relaxed);
    let mut drops: Vec<(String, u64)> = DROPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .into_iter()
        .flatten()
        .collect();
    if rt_off > 0 {
        drops.push((RT_OFF_REASON.to_owned(), rt_off));
    }
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let skipped = skipped_shader_in(&shaders).is_some();
    #[cfg(windows)]
    let refused_reason = if skipped {
        None
    } else if shaders.is_empty() {
        Some("no vertex or mesh shader")
    } else {
        host::static_refusal(&shaders, graphics.as_deref())
    };
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key_bytes(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    let initial_cache = if skipped {
        host.mark_failed();
        HOST_NEGATIVE
    } else if let Some(reason) = refused_reason {
        if !shaders.is_empty() {
            host::refuse(reason, &shaders);
        }
        host.mark_failed();
        HOST_NEGATIVE
    } else {
        make::early(&host);
        0
    };
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        cached_host: std::sync::atomic::AtomicUsize::new(initial_cache),
        #[cfg(windows)]
        skipped,
        #[cfg(windows)]
        builder,
        bound: std::sync::atomic::AtomicBool::new(false),
        shaders,
        #[cfg(windows)]
        host,
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod sampler_order;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// Milliseconds since pipeline loading or compilation last completed, or `None`
/// while any pipeline call is in flight or before the first call completes.
#[cfg(windows)]
pub(crate) fn quiet_ms() -> Option<u64> {
    library::quiet_ms()
}

#[cfg(windows)]
fn shader_trim_enabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| v.trim() == "1")
}

#[cfg(windows)]
fn shader_trim_idle_ms(pressured: bool, critical: bool) -> u64 {
    if critical {
        10_000
    } else if pressured {
        30_000
    } else {
        60_000
    }
}

/// Drops idle translated DXIL bytecodes from RAM after PSO creation; they are
/// reloaded from `shader_cache` on demand if a later PSO reuses the shader.
/// Opt-in; set `VICTORY_SHADER_TRIM=1` to enable.
#[cfg(windows)]
pub(crate) fn trim_shader_bytecode(pressured: bool, critical: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| shader_trim_enabled(std::env::var("VICTORY_SHADER_TRIM").ok().as_deref())) {
        return;
    }
    if !critical {
        return;
    }
    static LAST_TRIM_MS: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_TRIM_MS.load(Relaxed);
    if now.saturating_sub(prev) < 60_000
        || LAST_TRIM_MS
            .compare_exchange(prev, now, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let snapshot: Vec<Arc<Shader>> = {
        let guard = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_ref() else {
            return;
        };
        map.values().cloned().collect()
    };
    let now = crate::host::now_ms();
    let idle_ms = shader_trim_idle_ms(pressured, critical);
    let mut freed_bytes = 0u64;
    let mut freed_count = 0u64;
    for s in snapshot {
        let Some(Some(t)) = s.translated.get() else {
            continue;
        };
        if !t.can_trim_dxil {
            continue;
        }
        let used = t.dxil_used_ms.load(Relaxed);
        if now.saturating_sub(used) < idle_ms {
            continue;
        }
        let dropped = {
            let mut dxil = t.dxil.lock().unwrap_or_else(|e| e.into_inner());
            dxil.take()
        };
        if let Some(bytes) = dropped {
            let len = bytes.len() as u64;
            freed_bytes += len;
            freed_count += 1;
            let _ = KEPT[3].fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(len)));
            drop(bytes);
        }
    }
    if freed_bytes >= (1 << 20) {
        crate::host::trail(|| {
            format!("shader bytecode trimmed: {} MB ({} shaders)", freed_bytes >> 20, freed_count)
        });
    }
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
    known::flush();
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    #[cfg(windows)]
    #[test]
    fn shader_trim_toggle_and_thresholds() {
        assert!(!shader_trim_enabled(None));
        assert!(shader_trim_enabled(Some("1")));
        assert!(!shader_trim_enabled(Some("0")));
        assert!(!shader_trim_enabled(Some(" 0 ")));
        assert_eq!(shader_trim_idle_ms(false, false), 60_000);
        assert_eq!(shader_trim_idle_ms(true, false), 30_000);
        assert_eq!(shader_trim_idle_ms(true, true), 10_000);
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
            // Streamed key formatting matches `GraphicsState::describe()` byte-for-byte.
            let mut streamed = String::new();
            g.write_description(&mut streamed);
            assert_eq!(streamed, g.describe());
        }
    }

    #[cfg(windows)]
    #[test]
    fn statically_refused_pipeline_populates_lock_free_negative_cache() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        // Plain graphics pipelines (no GraphicsState) immediately populate the
        // lock-free negative cache without waking workers.
        assert_eq!(
            pipeline(p)
                .cached_host
                .load(std::sync::atomic::Ordering::Acquire),
            HOST_NEGATIVE
        );
        assert!(host_pipeline(p).is_none());
        assert!(host_pipeline(std::ptr::null()).is_none());
        assert!(!is_skipped(p));
    }

    #[cfg(windows)]
    #[test]
    fn plib_hwrt_key_isolation_preserves_rt_off_and_never_collides() {
        // Non-BVH shader reuses byte-identical RT-OFF DXIL + root signature -> identical `.plib` name
        // (guaranteed hit in pre-warmed `warm-*.plib` shards with `MADE=0`).
        let root_off = b"root-sig-off-t253";
        let dxil_non_bvh = b"dxil-non-bvh-shared";
        let name_non_bvh_off = library::name("compute", root_off, &[dxil_non_bvh], "");
        let name_non_bvh_hw = library::name("compute", root_off, &[dxil_non_bvh], "");
        assert_eq!(name_non_bvh_off, name_non_bvh_hw);

        // Lifted HWRT BVH shader has distinct DXIL (`RayQuery`) and distinct root signature
        // (`USER_RTAS_SLOT`/`t252` instead of `SLOT_MEMORY` `t253`) -> strictly distinct `.plib` name
        // (zero collision with RT-OFF entries in `warm-*.plib`, deterministic reload from `delta-0000.plib`).
        let root_hw = b"root-sig-hwrt-t252";
        let dxil_bvh_off = b"dxil-bvh-sw-traversal";
        let dxil_bvh_hw = b"dxil-bvh-hwrt-rayquery";
        let name_bvh_off = library::name("compute", root_off, &[dxil_bvh_off], "");
        let name_bvh_hw_run1 = library::name("compute", root_hw, &[dxil_bvh_hw], "");
        let name_bvh_hw_run2 = library::name("compute", root_hw, &[dxil_bvh_hw], "");
        assert_ne!(name_bvh_off, name_bvh_hw_run1);
        assert_ne!(
            library::name("compute", root_off, &[dxil_bvh_hw], ""),
            name_bvh_hw_run1
        );
        assert_eq!(name_bvh_hw_run1, name_bvh_hw_run2);
    }

    #[cfg(windows)]
    #[test]
    fn plib_port_cbv0_key_sharing_for_non_cbv_and_isolation_for_cbv() {
        // Non-CBV shader emits byte-identical DXIL + root signature under PORT_CBV=1 and PORT_CBV=0,
        // so its `.plib` name matches `warm-*.plib` with zero recompile stall.
        let root_shared = b"root-sig-no-cbv";
        let dxil_shared = b"dxil-no-cbv-identical";
        assert_eq!(
            library::name("compute", root_shared, &[dxil_shared], ""),
            library::name("compute", root_shared, &[dxil_shared], "")
        );

        // CBV-using shader changes DXIL (`rawBufferLoad` -> `cbufferLoadLegacy`) and root descriptors
        // (`root_srvs` -> `root_cbvs`), yielding a strictly distinct `.plib` name under PORT_CBV=0 so
        // `VICTORY_PORT_CBV=0 victory warm --used` shards never collide with PORT_CBV=1 `warm-*.plib`.
        let name_cbv1 = library::name("compute", b"root-sig-raw-srv", &[b"dxil-rawBufferLoad"], "");
        let name_cbv0 = library::name("compute", b"root-sig-native-cbv", &[b"dxil-cbufferLoadLegacy"], "");
        assert_ne!(name_cbv1, name_cbv0);
    }
}
