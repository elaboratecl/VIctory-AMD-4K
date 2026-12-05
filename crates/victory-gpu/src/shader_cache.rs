//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator's
//! version ([`victory_shader::TRANSLATOR_VERSION`]) and by its settings.
//! A rebuild that leaves the version keeps every translation: the store
//! grows by the shaders a change made translate, not by a whole new set
//! each build (16 GB of sets of earlier builds had piled up when the key
//! was the translator's source). Entries go through `victory-pipeline`'s
//! content-addressed cache, which writes them atomically; an entry that
//! does not read back is translated again.
//!
//! Each entry also names the build of the translator that made it (the
//! BLAKE3 of its sources, `build.rs`). One of an earlier build is served
//! as it is, and counted; `victory shaders` ([`precompile`]) translates it
//! again, keeps the new one and says how many came out different (then
//! the version should have been bumped). `VICTORY_SHADER_FRESH=1` does the
//! same in a run; `VICTORY_SHADER_KEY=source` keys by the translator's
//! source as before (a separate set for each build).
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, and [`FORMAT`] bumped.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The encoding key version part of the cache key. Kept at `2` when
/// `VICTORY_RT_MODE=off` (default) so existing on-disk `VSH2` cache entries
/// resolve under their exact key with zero first-launch recompile stall;
/// newly written entries use `VSH3` (`MAGIC_V3`) with embedded container
/// metadata while [`decode_entry`] accepts both `VSH2` and `VSH3`.
const FORMAT: u32 = 2;

/// The build fingerprint ([`build`]) that opens every cache key, in bytes.
const BUILD_LEN: usize = 32;

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{
    Container, FourCC, HwStage, NativeProgram, ResourceType, RootType, UsedResource,
};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Hits on entries an earlier build of the translator made (served as they
/// are, or when refreshing translated again); of those translated again,
/// how many came out different.
static STALE: AtomicU64 = AtomicU64::new(0);
static REFRESHED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);
/// Under `VICTORY_PORT_CBV=0`: shaders proven byte-identical to `PORT_CBV=1`
/// that reused the pre-warmed `PORT_CBV=1` cache key vs. CBV/heap-using
/// shaders isolated under the `PORT_CBV=0` native-CBV cache key.
static PORT_CBV0_REUSED: AtomicU64 = AtomicU64::new(0);
static PORT_CBV0_ISOLATED: AtomicU64 = AtomicU64::new(0);

/// The build of the translator (the BLAKE3 of its sources, `build.rs`).
const SOURCE: &str = env!("VICTORY_TRANSLATOR");

/// How cached translations are keyed (`VICTORY_SHADER_KEY`).
fn keyed_by_source() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_KEY").is_ok_and(|v| v == "source"))
}

/// Whether a run translates entries of an earlier build again
/// (`VICTORY_SHADER_FRESH=1`; [`precompile`] always does).
fn refresh_in_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_FRESH").is_some_and(|v| v == "1"))
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Since the start: entries of an earlier build of the translator met,
/// those of them translated again, and those that came out different.
pub fn stale_counts() -> (u64, u64, u64) {
    (STALE.load(Ordering::Relaxed), REFRESHED.load(Ordering::Relaxed), CHANGED.load(Ordering::Relaxed))
}

/// Under `VICTORY_PORT_CBV=0`: `(reused_from_port_cbv1, isolated_native_cbv)`
/// shader lookups since process start (both 0 when `VICTORY_PORT_CBV=1`).
pub(crate) fn port_cbv0_reuse_counts() -> (u64, u64) {
    (
        PORT_CBV0_REUSED.load(Ordering::Relaxed),
        PORT_CBV0_ISOLATED.load(Ordering::Relaxed),
    )
}

/// Normalized `VICTORY_RT_MODE` value (`"off"` when unset, empty, `"0"`, or
/// `"off"` case-insensitively; otherwise trimmed lowercase such as `"hw"`,
/// `"sw"`, or `"shadow"`).
pub fn rt_mode() -> &'static str {
    static MODE: OnceLock<String> = OnceLock::new();
    MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_RT_MODE").ok();
        normalize_rt_mode(raw.as_deref()).unwrap_or_else(|| "off".to_owned())
    })
    .as_str()
}

/// Returns `None` for default `off` mode (preserving byte-exact legacy `VSH2`
/// cache keys) and `Some(normalized)` for any non-default RT mode (`hw`, `sw`,
/// `shadow`, etc.) so non-default modes never collide with `off` cache entries.
fn normalize_rt_mode(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

/// Computes the 32-byte translation fingerprint from the fixed settings prefix,
/// optional `VICTORY_RT_MODE`, future translator/opt feature tags, and host
/// GPU settings. When `rt_mode` is default (`off`/unset) and `extra_tags` is
/// empty, this hashes the exact legacy `VSH2` byte sequence so every existing
/// on-disk `VSH2` shader cache entry hits with zero recompile stall.
fn fingerprint_bytes(
    fixed_base: &[u8],
    rt_mode: Option<&str>,
    extra_tags: &[(&str, &str)],
    host_settings: &[u32],
) -> [u8; BUILD_LEN] {
    let mut hash = blake3::Hasher::new();
    hash.update(fixed_base);
    if let Some(mode) = normalize_rt_mode(rt_mode) {
        hash.update(b"VICTORY_RT_MODE=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
    for &(key, value) in extra_tags {
        if !value.is_empty() {
            hash.update(key.as_bytes());
            hash.update(b"=");
            hash.update(value.as_bytes());
            hash.update(&[0]);
        }
    }
    for &value in host_settings {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// Wave-28 DXIL codegen & optimizer switches (all default ON unless `"0"`).
/// Any non-default override joins [`extra_fingerprint_tags`] so toggling any
/// Wave-28 switch isolates disk-cached DXIL cleanly with zero stale collisions.
const W28_SHADER_SWITCHES: &[&str] = &[
    "VICTORY_SHADER_ELIDE_T255",
    "VICTORY_ELIDE_TABLE_CLAMP",
    "VICTORY_SHADER_FMAD_NORM",
    "VICTORY_SHADER_UNIFORM_MEM",
    "VICTORY_SHADER_NATIVE_F16",
    "VICTORY_SHADER_REUSE_CAP",
    "VICTORY_SHADER_GUARD_MERGE",
];

/// Collects non-default Wave-28 switch overrides from `get_var`. Unset, empty,
/// or explicit `"1"` (default ON) are omitted so unset and `=1` share one cache
/// key and legacy `VSH2` keys stay byte-exact when all switches are default.
fn w28_switch_tags(get_var: impl Fn(&str) -> Option<String>) -> Vec<(&'static str, String)> {
    let mut tags = Vec::new();
    for &name in W28_SHADER_SWITCHES {
        if let Some(raw) = get_var(name) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && trimmed != "1" {
                tags.push((name, trimmed.to_owned()));
            }
        }
    }
    tags
}

/// Collects non-default Wave-31 HWRT lift override switches from `get_var`:
/// - `VICTORY_RT_LIFT`: omitted when unset, empty, or `"1"` (default ON); included
///   for any non-default override (e.g. `"0"`, `"off"`, `"false"`, `"no"`).
/// - `VICTORY_RT_LIFT_SKIP`: omitted when unset or empty; included (trimmed) when
///   non-empty so per-shader lift bisection never serves stale lifted DXIL.
fn rt_lift_switch_tags(get_var: impl Fn(&str) -> Option<String>) -> Vec<(&'static str, String)> {
    let mut tags = Vec::new();
    if let Some(raw) = get_var("VICTORY_RT_LIFT") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && trimmed != "1" {
            tags.push(("VICTORY_RT_LIFT", trimmed.to_owned()));
        }
    }
    if let Some(raw) = get_var("VICTORY_RT_LIFT_SKIP") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            tags.push(("VICTORY_RT_LIFT_SKIP", trimmed.to_owned()));
        }
    }
    tags
}

/// Collects an active `VICTORY_RT_MAX_DIST` traversal distance cap tag from `get_var`.
/// Omitted when unset, empty, `"0"`, negative, or non-finite so default HWRT and RT-OFF
/// shader cache keys remain 100% byte-identical.
fn rt_max_dist_tags(get_var: impl Fn(&str) -> Option<String>) -> Vec<(&'static str, String)> {
    let mut tags = Vec::new();
    if let Some(raw) = get_var("VICTORY_RT_MAX_DIST") {
        if let Some(hex_bits) = victory_shader::bvh_lift::rt_max_dist_cache_tag(Some(&raw)) {
            tags.push(("VICTORY_RT_MAX_DIST", hex_bits));
        }
    }
    tags
}

/// Collects an active `VICTORY_RT_SKIP_FAR` secondary cascaded Far-TLAS skip tag
/// from `get_var`. Omitted when unset, empty, `"0"`, `"false"`, `"off"`, or `"no"`
/// so default HWRT and RT-OFF shader cache keys remain 100% byte-identical.
fn rt_skip_far_tags(get_var: impl Fn(&str) -> Option<String>) -> Vec<(&'static str, String)> {
    let mut tags = Vec::new();
    if let Some(raw) = get_var("VICTORY_RT_SKIP_FAR") {
        if victory_shader::bvh_lift::parse_rt_skip_far(Some(&raw)) {
            tags.push(("VICTORY_RT_SKIP_FAR", "1".to_owned()));
        }
    }
    tags
}

/// Collects all RT-only override tags (`VICTORY_RT_LIFT`, `VICTORY_RT_LIFT_SKIP`,
/// `VICTORY_RT_MAX_DIST`, `VICTORY_RT_SKIP_FAR`) that only affect BVH ray-tracing shaders.
fn rt_only_switch_tags(get_var: impl Fn(&str) -> Option<String>) -> Vec<(&'static str, String)> {
    let mut tags = rt_lift_switch_tags(&get_var);
    tags.extend(rt_max_dist_tags(&get_var));
    tags.extend(rt_skip_far_tags(&get_var));
    tags
}

/// Collects all non-default extra DXIL translation switch tags (empty when all
/// switches are at their defaults so existing `VSH2`/`VSH3` cache keys stay byte-identical).
fn collect_extra_fingerprint_tags(
    get_var: impl Fn(&str) -> Option<String>,
) -> Vec<(&'static str, String)> {
    let mut tags = w28_switch_tags(&get_var);
    tags.extend(rt_only_switch_tags(&get_var));
    tags
}

/// Non-RT Wave-28 extra tags only (empty when all Wave-28 switches are at default).
fn non_rt_extra_fingerprint_tags() -> &'static [(&'static str, &'static str)] {
    static TAGS: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    TAGS.get_or_init(|| {
        w28_switch_tags(|name| std::env::var(name).ok())
            .into_iter()
            .map(|(k, v)| (k, &*Box::leak(v.into_boxed_str())))
            .collect()
    })
    .as_slice()
}

/// Extension point for opt-in / Wave-28 + Wave-31 + Wave-32 DXIL translation tags (empty when
/// all switches are at their default state).
fn extra_fingerprint_tags() -> &'static [(&'static str, &'static str)] {
    static TAGS: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    TAGS.get_or_init(|| {
        collect_extra_fingerprint_tags(|name| std::env::var(name).ok())
            .into_iter()
            .map(|(k, v)| (k, &*Box::leak(v.into_boxed_str())))
            .collect()
    })
    .as_slice()
}

/// Whether any RT shader mode or RT-only override (`VICTORY_RT_MODE != off`,
/// `VICTORY_RT_LIFT`, `VICTORY_RT_LIFT_SKIP`, `VICTORY_RT_MAX_DIST`) is active.
/// When `false` (default RT-OFF), all containers skip BVH scanning and use the
/// exact legacy `VSH2`/`VSH3` base fingerprint directly.
fn rt_overrides_active() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        normalize_rt_mode(Some(rt_mode())).is_some()
            || !rt_only_switch_tags(|name| std::env::var(name).ok()).is_empty()
    })
}

/// Returns `true` iff any native GFX10 program in `container` executes an
/// `image_bvh_intersect_ray` (`0xE6`) or `image_bvh64_intersect_ray` (`0xE7`)
/// instruction (the only shaders whose translation depends on `VICTORY_RT_MODE`,
/// `VICTORY_RT_LIFT*`, or `VICTORY_RT_MAX_DIST`).
///
/// Uses a fast 32-bit MIMG opcode pre-filter before running `gfx10::decode`,
/// so non-BVH shaders (~19,067/19,131 in GTA VI) reject in a few microseconds
/// with zero false positives and zero false negatives.
pub(crate) fn container_has_bvh(container: &[u8]) -> bool {
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return false;
    };
    let Ok(programs) = victory_shader::native_programs(part.data) else {
        return false;
    };
    programs.iter().any(|p| {
        let maybe_bvh = p.code.chunks_exact(4).any(|b| {
            let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            (w >> 26) == 0x3C && matches!(((w >> 18) & 0x7F) | ((w & 1) << 7), 0xE6 | 0xE7)
        });
        if !maybe_bvh {
            return false;
        }
        victory_shader::gfx10::decode(&p.code).is_ok_and(|code| {
            code.iter().any(|i| {
                i.encoding == victory_shader::gfx10::Encoding::Mimg
                    && matches!(i.opcode, 0x0E6 | 0x0E7)
            })
        })
    })
}

/// Returns `true` iff any native GFX10 program in `container` can produce
/// different DXIL or root-signature metadata between `VICTORY_PORT_CBV=1`
/// (raw-twin constant buffers) and `VICTORY_PORT_CBV=0` (native 256B CBVs).
///
/// Mirrors every `victory_shader::emit::shader::constants_raw()` branch in
/// `victory_shader::emit::lower`:
/// 1. Any `ResourceType::Cbv` in `program.used` (table or root constant buffer,
///    SMEM or MUBUF load).
/// 2. Any `RootType::ResourceHeap` in `program.layout` (untyped SMEM loads
///    through the SM 6.6 resource heap switch between `t255` elision / raw twin
///    and CBV fallback).
/// 3. Any `RootType::Descriptor` in `program.layout` whose `used` entry is
///    `Cbv` or absent (`matches!(kind, Some(ResourceType::Cbv) | None)`).
/// 4. Any `RootType::Table` in `program.layout` paired with an `Encoding::Smem`
///    `s_buffer_load_*` instruction (conservatively covers unlisted table CBVs).
///
/// Returns `true` conservatively if the container fails to parse or decode so
/// a shader that depends on `VICTORY_PORT_CBV` never collides across modes.
pub(crate) fn container_uses_port_cbv(container: &[u8]) -> bool {
    let Ok(c) = Container::parse(container) else {
        return true;
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return false;
    };
    let Ok(programs) = victory_shader::native_programs(part.data) else {
        return true;
    };
    programs.iter().any(|p| {
        if p.used.iter().any(|u| u.kind == ResourceType::Cbv) {
            return true;
        }
        if p.layout.iter().any(|rp| rp.root == RootType::ResourceHeap) {
            return true;
        }
        if p.layout.iter().any(|rp| {
            rp.root == RootType::Descriptor
                && p.used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .is_none_or(|u| u.kind == ResourceType::Cbv)
        }) {
            return true;
        }
        if p.layout.iter().any(|rp| rp.root == RootType::Table) {
            // Fast GFX10 SMEM pre-filter: 64-bit SMEM words start with bits[31:26] == 0x3D.
            let maybe_smem = p.code.chunks_exact(4).any(|b| {
                let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                (w >> 26) == 0x3D
            });
            if maybe_smem {
                let Ok(code) = victory_shader::gfx10::decode(&p.code) else {
                    return true;
                };
                if code.iter().any(|i| {
                    i.encoding == victory_shader::gfx10::Encoding::Smem
                        && i.name().is_none_or(|n| n.starts_with("s_buffer_load"))
                }) {
                    return true;
                }
            }
        }
        false
    })
}

fn fixed_settings_base() -> &'static [u8] {
    static BASE: OnceLock<Vec<u8>> = OnceLock::new();
    BASE.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = if keyed_by_source() {
            SOURCE.as_bytes().to_vec()
        } else {
            format!("version {}", victory_shader::TRANSLATOR_VERSION).into_bytes()
        };
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_SCALAR_SPLITS",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_LDS_FLAGS",
            "VICTORY_F16_NEAREST",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        bytes
    })
    .as_slice()
}

fn fixed_settings_with_port_cbv(port_cbv_on: bool) -> &'static [u8] {
    if !port_cbv_on {
        return fixed_settings_base();
    }
    static WITH_PORT_CBV: OnceLock<Vec<u8>> = OnceLock::new();
    WITH_PORT_CBV
        .get_or_init(|| {
            let mut bytes = fixed_settings_base().to_vec();
            // Renderer port 5 (`VICTORY_PORT_CBV=1`): constant buffers read as raw
            // bytes. Only when on, so the translations cached without it keep
            // their key.
            bytes.extend_from_slice(b"VICTORY_PORT_CBV=1");
            bytes
        })
        .as_slice()
}

fn fixed_settings() -> &'static [u8] {
    fixed_settings_with_port_cbv(victory_shader::emit::constants_raw())
}

/// Non-RT translation fingerprint (identical to `VICTORY_RT_MODE=off` default).
/// Shared by all non-BVH shaders even when `VICTORY_RT_MODE=hw` is enabled so
/// ~4,760+ non-RT shaders reuse the pre-warmed RT-OFF `VSH2`/`VSH3` shader cache
/// and hit all 2,224 `warm-*.plib` pipeline library shards with `MADE=0`.
fn build_non_rt() -> [u8; BUILD_LEN] {
    crate::descriptor::host::probe_view_limit();
    let host_settings = victory_shader::emit::host_settings();
    fingerprint_bytes(
        fixed_settings(),
        None,
        non_rt_extra_fingerprint_tags(),
        &host_settings,
    )
}

/// What identifies a translation beside its container: the translator's
/// version (or with `VICTORY_SHADER_KEY=source` its sources), the form of
/// entries, the settings it runs with, `VICTORY_RT_MODE` (when non-default),
/// RT switches (`VICTORY_RT_LIFT*`, `VICTORY_RT_MAX_DIST`), and what it was
/// told of the host. Not our executable: a rebuild of anything else used to
/// translate every shader again.
fn build() -> [u8; BUILD_LEN] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    let host_settings = victory_shader::emit::host_settings();
    fingerprint_bytes(
        fixed_settings(),
        Some(rt_mode()),
        extra_fingerprint_tags(),
        &host_settings,
    )
}

/// Current HWRT BVH-shader generation tag, hashed ONLY for BVH containers
/// (`container_has_bvh == true`) when `VICTORY_RT_MODE=hw` so Wave-33's
/// boolean-`RayT` `ACCEPT_FIRST_HIT` promotion, straight-line opaque `Proceed`,
/// pooled `RayQuery` handles, dead `Committed*` pruning, and `TraceRayInline`
/// live-range CSE barrier re-translate only the 64 BVH shaders cleanly without
/// reusing stale Wave-32 `hw_v2` entries, while RT-OFF and all 19,067 non-BVH
/// shaders remain 100% byte-identical.
const HWRT_BVH_CACHE_TAG: &str = "hw_v4";

/// Thresholds matching `victory_shader::emit::lower::{PATHOLOGICAL_CFG_BLOCKS, PATHOLOGICAL_CFG_PREDS}`
/// guarding `amdxc64.dll` against legacy `VSH2`/`VSH3` cache entries for pathological huge-CFG
/// fan-in shaders (e.g. `39f0e9aeb156a61c`: `13,890` IR blocks / `1,932` preds into one merge
/// block, which hangs `amdxc64.dll` for 45–110s when served from a pre-guard `VSH2` cache entry).
const PATHOLOGICAL_CFG_BLOCKS: usize = 8192;
const PATHOLOGICAL_CFG_PREDS: usize = 256;
/// Every GFX10 instruction is >= 4 bytes, so any shader with > `PATHOLOGICAL_CFG_BLOCKS`
/// basic blocks has >= `32,768` bytes of native code (fast 1-ns pre-filter for >99.8% of shaders).
const PATHOLOGICAL_CFG_MIN_CODE_BYTES: usize = PATHOLOGICAL_CFG_BLOCKS * 4;
const PATHOLOGICAL_CFG_ERR: &str = "pathological CFG fan-in exceeds host driver compiler limit";

fn allow_huge_cfg_enabled_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some("1" | "true" | "yes" | "on")
    )
}

fn allow_huge_cfg_enabled() -> bool {
    static ALLOW: OnceLock<bool> = OnceLock::new();
    *ALLOW.get_or_init(|| allow_huge_cfg_enabled_from(std::env::var("VICTORY_ALLOW_HUGE_CFG").ok().as_deref()))
}

/// Returns `true` iff any native GFX10 program in `container` exceeds the host driver
/// CFG fan-in guard (`> 8192` IR blocks and any block with `> 256` predecessors).
///
/// Checked before serving cached `VSH2`/`VSH3` entries so legacy pre-guard cache files
/// (such as `39f0e9aeb156a61c`) never bypass the guard and reach `amdxc64.dll` under
/// any `VICTORY_RT_MODE` or `warm-bad.txt` fingerprint.
pub(crate) fn container_exceeds_host_cfg_fanin(container: &[u8]) -> bool {
    if container.len() < PATHOLOGICAL_CFG_MIN_CODE_BYTES {
        return false;
    }
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return false;
    };
    let Ok(programs) = victory_shader::native_programs(part.data) else {
        return false;
    };
    programs.iter().any(|p| {
        if p.code.len() < PATHOLOGICAL_CFG_MIN_CODE_BYTES {
            return false;
        }
        victory_shader::ir::build(&p.code, p.wave64, p.vgprs).is_ok_and(|ir| {
            ir.blocks.len() > PATHOLOGICAL_CFG_BLOCKS
                && ir.blocks.iter().any(|b| b.preds.len() > PATHOLOGICAL_CFG_PREDS)
        })
    })
}

fn parse_rt_nonbvh_reuse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Whether non-BVH shaders reuse the RT-OFF `VSH2`/`VSH3` shader cache (and thus
/// `warm-*.plib` base shards) when `VICTORY_RT_MODE != off`. Default `true`; set
/// `VICTORY_RT_NONBVH_REUSE=0` for A/B isolation.
fn rt_nonbvh_reuse_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_rt_nonbvh_reuse_enabled(std::env::var("VICTORY_RT_NONBVH_REUSE").ok().as_deref())
    })
}

/// Returns the BVH-only HWRT generation tag when `rt_mode` is `"hw"`, or `None` for
/// RT-OFF / non-`hw` modes so RT-OFF and non-BVH keys stay 100% byte-identical.
fn bvh_rt_gen_tag(rt_mode: Option<&str>) -> Option<(&'static str, &'static str)> {
    (normalize_rt_mode(rt_mode).as_deref() == Some("hw"))
        .then_some(("VICTORY_RT_BVH_GEN", HWRT_BVH_CACHE_TAG))
}

/// Selects the cache build fingerprint for a single shader container:
/// - In RT-OFF (default): returns `build_non_rt()` with zero container scanning.
/// - In HWRT (`VICTORY_RT_MODE=hw` or RT switches active): uses the isolated BVH RT
///   fingerprint (including `VICTORY_RT_BVH_GEN=hw_v2`) ONLY for containers containing
///   `image_bvh*` instructions (`64` GTA VI RT shaders), while all non-BVH shaders share
///   the RT-OFF fingerprint (unless `VICTORY_RT_NONBVH_REUSE=0`) so their DXIL bytes and
///   `.plib` pipeline library keys remain 100% identical to `warm-*.plib` (`MADE=0`).
fn build_for_bvh() -> [u8; BUILD_LEN] {
    crate::descriptor::host::probe_view_limit();
    let host_settings = victory_shader::emit::host_settings();
    let mode = rt_mode();
    let extra = extra_fingerprint_tags();
    if let Some(gen_tag) = bvh_rt_gen_tag(Some(mode)) {
        let mut tags = Vec::with_capacity(extra.len() + 1);
        tags.extend_from_slice(extra);
        tags.push(gen_tag);
        fingerprint_bytes(fixed_settings(), Some(mode), &tags, &host_settings)
    } else {
        fingerprint_bytes(fixed_settings(), Some(mode), extra, &host_settings)
    }
}

fn parse_port_cbv0_reuse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// When `VICTORY_PORT_CBV=0`, whether shaders proven unaffected by `PORT_CBV`
/// (`!container_uses_port_cbv`) reuse the pre-warmed `PORT_CBV=1` disk shader
/// cache and `.plib` entries. Default `true`; set `VICTORY_PORT_CBV0_REUSE=0`
/// for strict full isolation. Has zero effect when `VICTORY_PORT_CBV=1` (default).
fn port_cbv0_reuse_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_port_cbv0_reuse_enabled(std::env::var("VICTORY_PORT_CBV0_REUSE").ok().as_deref())
    })
}

fn build_with_settings(fixed: &[u8], bvh_isolated: bool) -> [u8; BUILD_LEN] {
    crate::descriptor::host::probe_view_limit();
    let host_settings = victory_shader::emit::host_settings();
    if !rt_overrides_active() {
        return fingerprint_bytes(fixed, None, non_rt_extra_fingerprint_tags(), &host_settings);
    }
    if bvh_isolated {
        let mode = rt_mode();
        let extra = extra_fingerprint_tags();
        if let Some(gen_tag) = bvh_rt_gen_tag(Some(mode)) {
            let mut tags = Vec::with_capacity(extra.len() + 1);
            tags.extend_from_slice(extra);
            tags.push(gen_tag);
            fingerprint_bytes(fixed, Some(mode), &tags, &host_settings)
        } else {
            fingerprint_bytes(fixed, Some(mode), extra, &host_settings)
        }
    } else if rt_nonbvh_reuse_enabled() {
        fingerprint_bytes(fixed, None, non_rt_extra_fingerprint_tags(), &host_settings)
    } else {
        fingerprint_bytes(fixed, Some(rt_mode()), extra_fingerprint_tags(), &host_settings)
    }
}

fn build_for_container(container: &[u8]) -> [u8; BUILD_LEN] {
    let bvh_isolated = rt_overrides_active() && container_has_bvh(container);
    if !victory_shader::emit::constants_raw() {
        if port_cbv0_reuse_enabled() && !container_uses_port_cbv(container) {
            PORT_CBV0_REUSED.fetch_add(1, Ordering::Relaxed);
            return build_with_settings(fixed_settings_with_port_cbv(true), bvh_isolated);
        }
        PORT_CBV0_ISOLATED.fetch_add(1, Ordering::Relaxed);
        return build_with_settings(fixed_settings_with_port_cbv(false), bvh_isolated);
    }
    if !rt_overrides_active() {
        return build_non_rt();
    }
    if bvh_isolated {
        build_for_bvh()
    } else if rt_nonbvh_reuse_enabled() {
        build_non_rt()
    } else {
        build()
    }
}

/// Selects the cache build fingerprint for a linked mesh + pixel shader pair.
fn build_for_linked(ms: &[u8], ps: Option<&[u8]>) -> [u8; BUILD_LEN] {
    let bvh_isolated =
        rt_overrides_active() && (container_has_bvh(ms) || ps.is_some_and(container_has_bvh));
    if !victory_shader::emit::constants_raw() {
        let uses_cbv = container_uses_port_cbv(ms) || ps.is_some_and(container_uses_port_cbv);
        if port_cbv0_reuse_enabled() && !uses_cbv {
            PORT_CBV0_REUSED.fetch_add(1, Ordering::Relaxed);
            return build_with_settings(fixed_settings_with_port_cbv(true), bvh_isolated);
        }
        PORT_CBV0_ISOLATED.fetch_add(1, Ordering::Relaxed);
        return build_with_settings(fixed_settings_with_port_cbv(false), bvh_isolated);
    }
    if !rt_overrides_active() {
        return build_non_rt();
    }
    if bvh_isolated {
        build_for_bvh()
    } else if rt_nonbvh_reuse_enabled() {
        build_non_rt()
    } else {
        build()
    }
}

/// Public fingerprint identifying a shader translation configuration (translator
/// version/source, switches, `VICTORY_RT_MODE`, and host settings).
pub fn translation_fingerprint() -> [u8; BUILD_LEN] {
    build()
}

/// What tells one set of translations from another ([`translation_fingerprint`]).
pub(crate) fn translation() -> [u8; BUILD_LEN] {
    translation_fingerprint()
}

/// Console container metadata persisted inside `VSH3` cache entries so cache
/// hits skip `Container::parse`, `native_programs`, and `gfx10::decode`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShaderMeta {
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
    pub(crate) used: Vec<UsedResource>,
}

/// Inspects a single console program's GFX10 ISA in one `gfx10::decode` pass
/// to determine `(stores_buffer_memory, stores_by_address)`.
fn analyze_program_stores(program: &NativeProgram) -> (bool, bool) {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true);
    };
    let mut any_store = false;
    let mut by_addr = false;
    for i in &code {
        let name = i.name();
        match i.encoding {
            Encoding::Flat | Encoding::Global => {
                if name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }) {
                    any_store = true;
                    by_addr = true;
                    break;
                }
            }
            Encoding::Mubuf | Encoding::Mtbuf | Encoding::Smem => {
                if !any_store
                    && name.is_none_or(|n| {
                        (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                    })
                {
                    any_store = true;
                }
            }
            Encoding::Sop1 => {
                if !any_store && name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                    any_store = true;
                }
            }
            _ => {}
        }
    }
    (any_store, by_addr)
}

fn analyze_programs(programs: Vec<NativeProgram>) -> ShaderMeta {
    let (stores, stores_by_address) = if programs.is_empty() {
        (true, true)
    } else {
        let (mut any_store, mut by_addr) = (false, false);
        for p in &programs {
            let (ps, psa) = analyze_program_stores(p);
            any_store |= ps;
            by_addr |= psa;
            if any_store && by_addr {
                break;
            }
        }
        (any_store, by_addr)
    };
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => {
            Some(cs.threads)
        }
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
        .map(|p| p.used)
        .unwrap_or_default();
    ShaderMeta {
        threads,
        stores,
        stores_by_address,
        used,
    }
}

/// Parses a console container and extracts [`ShaderMeta`] in a single
/// `gfx10::decode` pass per program (used when populating `VSH3` entries and
/// as the fallback path for legacy `VSH2` cache hits).
pub(crate) fn analyze_container(container: &[u8]) -> Result<ShaderMeta, String> {
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    Ok(analyze_programs(programs))
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    if !allow_huge_cfg_enabled() && container_exceeds_host_cfg_fanin(container) {
        return Err(PATHOLOGICAL_CFG_ERR.to_owned());
    }
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    let translate = |c: &[u8]| {
        let hash = blake3::hash(c).to_hex();
        victory_shader::bvh_lift::with_shader_hash(&hash[..16], || {
            victory_shader::emit::translate(c)
        })
        .map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => {
            let fp = build_for_container(container);
            let _ = cached_with_meta(cache, &fp, container, translate, true)?;
        }
        None => {
            let _ = translate(container)?;
        }
    };
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_with_meta(container).map(|(shader, _)| shader)
}

/// The translation of a console shader container together with cached
/// [`ShaderMeta`] when served from a `VSH3` entry (`None` for legacy `VSH2`
/// entries or when no disk cache is active).
pub(crate) fn host_shader_with_meta(
    container: &[u8],
) -> Result<(HostShader, Option<ShaderMeta>), String> {
    if !allow_huge_cfg_enabled() && container_exceeds_host_cfg_fanin(container) {
        return Err(PATHOLOGICAL_CFG_ERR.to_owned());
    }
    let translate = |c: &[u8]| {
        let hash = blake3::hash(c).to_hex();
        victory_shader::bvh_lift::with_shader_hash(&hash[..16], || {
            victory_shader::emit::translate(c)
        })
        .map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => {
            let fp = build_for_container(container);
            cached_with_meta(cache, &fp, container, translate, refresh_in_runs())
        }
        None => translate(container).map(|shader| (shader, None)),
    }
}

/// Disk-cached linked mesh + pixel translation for mesh shaders exceeding
/// D3D12's 32 KiB output budget (`pipeline::translate_linked`).
pub(crate) fn linked_shaders(
    ms: &[u8],
    ps: Option<&[u8]>,
) -> Result<(HostShader, Option<HostShader>), String> {
    let translate = |m: &[u8], p: Option<&[u8]>| {
        victory_shader::emit::translate_linked(m, p).map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => {
            let fp = build_for_linked(ms, ps);
            cached_linked(cache, &fp, SOURCE, ms, ps, translate, refresh_in_runs())
        }
        None => translate(ms, ps),
    }
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<'a, F> {
    translate: F,
    /// The build of the translator, written into the entry.
    source: &'a str,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<'_, F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        // The build fingerprint [`build`] wrote; an entry that does not
        // start with a whole one is not one of ours.
        let container = input.get(BUILD_LEN..).ok_or_else(|| {
            anyhow::anyhow!(
                "cache key of {} bytes is shorter than its {BUILD_LEN}-byte build prefix",
                input.len()
            )
        })?;
        let shader = (self.translate)(container).map_err(anyhow::Error::msg)?;
        let meta = analyze_container(container).ok();
        Ok(encode_v3(&shader, self.source, meta.as_ref()))
    }
}

/// `refresh`: an entry an earlier build of the translator made is
/// translated again (and replaced) rather than served.
fn cached_with_meta(
    cache: &Cache,
    build: &[u8; BUILD_LEN],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<(HostShader, Option<ShaderMeta>), String> {
    cached_by_with_meta(cache, build, SOURCE, container, translate, refresh)
}

#[cfg(test)]
fn cached(
    cache: &Cache,
    build: &[u8; BUILD_LEN],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    cached_with_meta(cache, build, container, translate, refresh).map(|(shader, _)| shader)
}

#[cfg(test)]
fn cached_by(
    cache: &Cache,
    build: &[u8; BUILD_LEN],
    source: &str,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    cached_by_with_meta(cache, build, source, container, translate, refresh).map(|(shader, _)| shader)
}

/// [`cached_with_meta`] with the build of the translator given (`source`).
fn cached_by_with_meta(
    cache: &Cache,
    build: &[u8; BUILD_LEN],
    source: &str,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<(HostShader, Option<ShaderMeta>), String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        source,
        ran: AtomicBool::new(false),
    };
    let mut old: Option<HostShader> = None;
    for _ in 0..3 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some((shader, made_by, meta)) =
            std::fs::read(&path).ok().and_then(|b| decode_entry(&b))
        {
            let ran = converter.ran.load(Ordering::Relaxed);
            if !ran && made_by != source.as_bytes() {
                STALE.fetch_add(1, Ordering::Relaxed);
                if refresh && old.is_none() {
                    // Translated again in its place; what came out before
                    // is what the new one is compared with.
                    tracing::debug!(path = %path.display(), "shader cache entry of an earlier translator; translating again");
                    old = Some(shader);
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::info!("shader translations of an earlier build of the translator (same version) are served; `victory shaders` translates them again");
                }
            }
            if let Some(old) = old.take() {
                REFRESHED.fetch_add(1, Ordering::Relaxed);
                if old != shader {
                    CHANGED.fetch_add(1, Ordering::Relaxed);
                }
            }
            let (counter, what) = if ran {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), vsh3 = meta.is_some(), "shader {what}");
            return Ok((shader, meta));
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container).map(|shader| (shader, None))
}

struct TranslateLinked<'a, F> {
    translate: F,
    source: &'a str,
    ran: AtomicBool,
}

impl<F: Fn(&[u8], Option<&[u8]>) -> Result<(HostShader, Option<HostShader>), String> + Send + Sync>
    Converter for TranslateLinked<'_, F>
{
    fn id(&self) -> &'static str {
        "shader.dxil.linked"
    }
    fn version(&self) -> u32 {
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let rest = input.get(BUILD_LEN..).ok_or_else(|| {
            anyhow::anyhow!(
                "linked cache key of {} bytes is shorter than its {BUILD_LEN}-byte build prefix",
                input.len()
            )
        })?;
        let (ms_len_bytes, rest) = rest
            .split_at_checked(4)
            .ok_or_else(|| anyhow::anyhow!("linked cache key missing mesh length"))?;
        let ms_len = u32::from_le_bytes(ms_len_bytes.try_into().unwrap()) as usize;
        let (ms, rest) = rest
            .split_at_checked(ms_len)
            .ok_or_else(|| anyhow::anyhow!("linked cache key truncated mesh container"))?;
        let (&has_ps, ps_bytes) = rest
            .split_first()
            .ok_or_else(|| anyhow::anyhow!("linked cache key missing pixel flag"))?;
        let ps = (has_ps != 0).then_some(ps_bytes);
        let (ms_host, ps_host) = (self.translate)(ms, ps).map_err(anyhow::Error::msg)?;
        Ok(encode_linked(&ms_host, ps_host.as_ref(), self.source))
    }
}

fn cached_linked(
    cache: &Cache,
    build: &[u8; BUILD_LEN],
    source: &str,
    ms: &[u8],
    ps: Option<&[u8]>,
    translate: impl Fn(&[u8], Option<&[u8]>) -> Result<(HostShader, Option<HostShader>), String>
        + Send
        + Sync,
    refresh: bool,
) -> Result<(HostShader, Option<HostShader>), String> {
    let mut input = Vec::with_capacity(BUILD_LEN + 4 + ms.len() + 1 + ps.map_or(0, <[u8]>::len));
    input.extend_from_slice(build);
    input.extend_from_slice(&(ms.len() as u32).to_le_bytes());
    input.extend_from_slice(ms);
    input.push(u8::from(ps.is_some()));
    if let Some(ps) = ps {
        input.extend_from_slice(ps);
    }
    let converter = TranslateLinked {
        translate,
        source,
        ran: AtomicBool::new(false),
    };
    let mut old: Option<(HostShader, Option<HostShader>)> = None;
    for _ in 0..3 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some((pair, made_by)) = std::fs::read(&path).ok().and_then(|b| decode_linked(&b)) {
            let ran = converter.ran.load(Ordering::Relaxed);
            if !ran && made_by != source.as_bytes() {
                STALE.fetch_add(1, Ordering::Relaxed);
                if refresh && old.is_none() {
                    old = Some(pair);
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
            }
            if let Some(old_pair) = old.take() {
                REFRESHED.fetch_add(1, Ordering::Relaxed);
                if old_pair != pair {
                    CHANGED.fetch_add(1, Ordering::Relaxed);
                }
            }
            let counter = if ran { &MISSES } else { &HITS };
            counter.fetch_add(1, Ordering::Relaxed);
            return Ok(pair);
        }
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(ms, ps)
}

const MAGIC_V2: &[u8; 4] = b"VSH2";
const MAGIC_V3: &[u8; 4] = b"VSH3";
const MAGIC_LINKED: &[u8; 4] = b"VSL1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

fn resource_code(r: ResourceType) -> u32 {
    match r {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(x) => 4 + u32::from(x),
    }
}

fn resource_type(code: u32) -> Option<ResourceType> {
    match code {
        0 => Some(ResourceType::Srv),
        1 => Some(ResourceType::Sampler),
        2 => Some(ResourceType::Cbv),
        3 => Some(ResourceType::Uav),
        x => u8::try_from(x - 4).ok().map(ResourceType::Other),
    }
}

fn push_word(out: &mut Vec<u8>, v: u32) {
    out.extend(v.to_le_bytes());
}

fn encode_shader_fields(out: &mut Vec<u8>, s: &HostShader) {
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    push_word(out, stage);
    push_word(out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    push_word(out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            push_word(out, v);
        }
    }
    push_word(out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            push_word(out, v);
        }
    }
    push_word(out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            push_word(out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        push_word(out, slots.len() as u32);
        out.extend(slots);
    }
    push_word(out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            push_word(out, value);
        }
    }
}

/// Legacy `VSH2` entry encoding (kept for backwards-compatibility tests).
#[cfg(test)]
fn encode_v2(s: &HostShader, source: &str) -> Vec<u8> {
    let mut out = MAGIC_V2.to_vec();
    push_word(&mut out, source.len() as u32);
    out.extend(source.as_bytes());
    encode_shader_fields(&mut out, s);
    out
}

/// `VSH3` entry encoding: `VSH2` payload plus optional [`ShaderMeta`] trailer
/// (and `uses_heap_buffers` bit 4 in the `flags` word) so cache hits avoid
/// re-parsing the console container and re-decoding GFX10.
fn encode_v3(s: &HostShader, source: &str, meta: Option<&ShaderMeta>) -> Vec<u8> {
    let mut out = MAGIC_V3.to_vec();
    push_word(&mut out, source.len() as u32);
    out.extend(source.as_bytes());
    encode_shader_fields(&mut out, s);
    let heap_buf_bit = u32::from(s.uses_heap_buffers) << 4;
    match meta {
        None => push_word(&mut out, heap_buf_bit),
        Some(m) => {
            let flags = 1u32
                | (u32::from(m.stores) << 1)
                | (u32::from(m.stores_by_address) << 2)
                | (u32::from(m.threads.is_some()) << 3)
                | heap_buf_bit;
            push_word(&mut out, flags);
            if let Some([x, y, z]) = m.threads {
                push_word(&mut out, x);
                push_word(&mut out, y);
                push_word(&mut out, z);
            }
            push_word(&mut out, m.used.len() as u32);
            for u in &m.used {
                for v in [
                    resource_code(u.kind),
                    root_code(u.root),
                    u.table_offset_dwords,
                    u.lower_bound,
                    u.stride,
                    u32::from(u.dwords),
                    u32::from(u.user_data),
                    u32::from(u.slot),
                ] {
                    push_word(&mut out, v);
                }
            }
        }
    }
    out
}

#[cfg(test)]
fn encode(s: &HostShader, source: &str) -> Vec<u8> {
    encode_v3(s, source, None)
}

fn encode_linked(ms: &HostShader, ps: Option<&HostShader>, source: &str) -> Vec<u8> {
    let mut out = MAGIC_LINKED.to_vec();
    push_word(&mut out, source.len() as u32);
    out.extend(source.as_bytes());
    encode_shader_fields(&mut out, ms);
    let link_flags = u32::from(ps.is_some())
        | (u32::from(ms.uses_heap_buffers) << 1)
        | (u32::from(ps.is_some_and(|p| p.uses_heap_buffers)) << 2);
    push_word(&mut out, link_flags);
    if let Some(ps) = ps {
        encode_shader_fields(&mut out, ps);
    }
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn word(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn list(&mut self) -> Option<Vec<u8>> {
        let n = self.word()? as usize;
        Some(self.take(n)?.to_vec())
    }
}

fn decode_shader_fields(r: &mut Reader<'_>) -> Option<HostShader> {
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let uses_heap_buffers = root_srvs.contains(&victory_shader::emit::SLOT_STRIDES);
    Some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        uses_heap_buffers,
    })
}

/// Decodes either a legacy `VSH2` entry (returning `None` metadata) or a
/// `VSH3` entry (returning `Option<ShaderMeta>`).
fn decode_entry(bytes: &[u8]) -> Option<(HostShader, Vec<u8>, Option<ShaderMeta>)> {
    let mut r = Reader(bytes);
    let magic = r.take(4)?;
    let is_v3 = if magic == MAGIC_V2 {
        false
    } else if magic == MAGIC_V3 {
        true
    } else {
        return None;
    };
    let made_by = r.list()?;
    let mut shader = decode_shader_fields(&mut r)?;
    if !is_v3 {
        return r.0.is_empty().then_some((shader, made_by, None));
    }
    let flags = r.word()?;
    if flags & !0x1F != 0 {
        return None;
    }
    if (flags & (1 << 4)) != 0 {
        shader.uses_heap_buffers = true;
    }
    let meta_flags = flags & 0xF;
    let meta = if (meta_flags & 1) == 0 {
        if meta_flags != 0 {
            return None;
        }
        None
    } else {
        let stores = (meta_flags & (1 << 1)) != 0;
        let stores_by_address = (meta_flags & (1 << 2)) != 0;
        let threads = if (meta_flags & (1 << 3)) != 0 {
            Some([r.word()?, r.word()?, r.word()?])
        } else {
            None
        };
        let n = r.word()? as usize;
        let mut used = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            used.push(UsedResource {
                kind: resource_type(r.word()?)?,
                root: root_type(r.word()?),
                table_offset_dwords: r.word()?,
                lower_bound: r.word()?,
                stride: r.word()?,
                dwords: u8::try_from(r.word()?).ok()?,
                user_data: u8::try_from(r.word()?).ok()?,
                slot: u8::try_from(r.word()?).ok()?,
            });
        }
        Some(ShaderMeta {
            threads,
            stores,
            stores_by_address,
            used,
        })
    };
    r.0.is_empty().then_some((shader, made_by, meta))
}

#[cfg(test)]
fn decode(bytes: &[u8]) -> Option<(HostShader, Vec<u8>)> {
    decode_entry(bytes).map(|(shader, made_by, _)| (shader, made_by))
}

fn decode_linked(bytes: &[u8]) -> Option<((HostShader, Option<HostShader>), Vec<u8>)> {
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC_LINKED {
        return None;
    }
    let made_by = r.list()?;
    let mut ms = decode_shader_fields(&mut r)?;
    let link_flags = r.word()?;
    if link_flags & !0x7 != 0 {
        return None;
    }
    if (link_flags & (1 << 1)) != 0 {
        ms.uses_heap_buffers = true;
    }
    let ps = if (link_flags & 1) != 0 {
        let mut ps = decode_shader_fields(&mut r)?;
        if (link_flags & (1 << 2)) != 0 {
            ps.uses_heap_buffers = true;
        }
        Some(ps)
    } else if (link_flags & (1 << 2)) != 0 {
        return None;
    } else {
        None
    };
    r.0.is_empty().then_some(((ms, ps), made_by))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            uses_heap_buffers: false,
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH2 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail, false).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    /// A key without a whole build fingerprint is an ordinary error, not a
    /// panic: the converter is what an entry that does not parse is fed.
    #[test]
    fn a_key_shorter_than_the_build_fingerprint_is_an_error() {
        let translate = |_: &[u8]| -> Result<HostShader, String> { Ok(shader()) };
        let converter = Translate {
            translate,
            source: "build",
            ran: AtomicBool::new(false),
        };
        let error = converter.convert(b"short").unwrap_err();
        assert!(error.to_string().contains("shorter"), "{error}");
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader(), "made by");
        assert_eq!(decode(&bytes), Some((shader(), b"made by".to_vec())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        // Entries of the encoding before the translator's build was in them.
        let mut v1 = bytes.clone();
        v1[3] = b'1';
        assert_eq!(decode(&v1), None);
    }

    /// An entry an earlier build of the translator made, under the same
    /// version: served as it is; when refreshing translated again in its
    /// place, and a different result counted.
    #[test]
    fn entries_of_an_earlier_translator_are_served_or_refreshed() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [9u8; 32];
        let container = b"a container of an earlier build".as_slice();
        let runs = AtomicU64::new(0);
        let old = || {
            let mut s = shader();
            s.dxil = b"the old translation".to_vec();
            s
        };
        let first = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(old())
        };
        assert_eq!(cached_by(&cache, &build, "build a", container, first, false), Ok(old()));
        let now = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let (stale, refreshed, changed) = stale_counts();
        // The next build, same version: the old translation, not translated.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, false), Ok(old()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Refreshing: translated again and kept.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // Now the entry is this build's: served when refreshing too.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // (Other tests count too; these at least.)
        let (s, r, c) = stale_counts();
        assert!(s >= stale + 2 && r > refreshed && c > changed, "{s} {r} {c}");
    }

    #[test]
    fn vsh2_backwards_compatible_load_on_default_settings() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let fixed_base = b"version 4\x02\x00\x00\x00legacy-settings";
        let host_settings = [1u32, 2, 3, 4];
        // Legacy W26 fingerprint: plain blake3(fixed_base || host_settings).
        let mut legacy_hash = blake3::Hasher::new();
        legacy_hash.update(fixed_base);
        for v in host_settings {
            legacy_hash.update(&v.to_le_bytes());
        }
        let legacy_fp = *legacy_hash.finalize().as_bytes();
        // Default RT modes (unset, empty, "off", "0") must match legacy_fp byte-for-byte.
        for default_mode in [None, Some(""), Some("off"), Some("OFF"), Some(" 0 ")] {
            assert_eq!(
                fingerprint_bytes(fixed_base, default_mode, &[], &host_settings),
                legacy_fp,
                "default mode {default_mode:?} must preserve legacy VSH2 key"
            );
        }

        // Plant an existing VSH2 file on disk under the legacy CacheKey.
        let container = b"existing-console-shader-container".as_slice();
        let input = [&legacy_fp[..], container].concat();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let probe = Translate {
            translate,
            source: "old-w26-build",
            ran: AtomicBool::new(false),
        };
        let key = victory_pipeline::CacheKey::new(&probe, &input);
        let path = cache.path_for(&key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let v2_bytes = encode_v2(&shader(), "old-w26-build");
        assert_eq!(&v2_bytes[..4], b"VSH2");
        std::fs::write(&path, &v2_bytes).unwrap();

        // Reading on Wave 27 with default RT mode=off hits the VSH2 entry with 0 retranslations.
        let fp_default = fingerprint_bytes(fixed_base, Some("off"), &[], &host_settings);
        let (loaded, meta) =
            cached_by_with_meta(&cache, &fp_default, "new-w27-build", container, translate, false)
                .unwrap();
        assert_eq!(loaded, shader());
        assert_eq!(meta, None, "legacy VSH2 entry decodes with None metadata");
        assert_eq!(runs.load(Ordering::Relaxed), 0, "zero recompile stall on VSH2 hit");
    }

    #[test]
    fn vsh3_metadata_round_trip_and_damage_rejection() {
        let meta = ShaderMeta {
            threads: Some([8, 8, 1]),
            stores: true,
            stores_by_address: false,
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 16,
                    lower_bound: 2,
                    stride: 8,
                    dwords: 8,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 6,
                    slot: 2,
                },
                UsedResource {
                    kind: ResourceType::Other(9),
                    root: RootType::Other(3),
                    table_offset_dwords: 4,
                    lower_bound: 1,
                    stride: 4,
                    dwords: 4,
                    user_data: 8,
                    slot: 3,
                },
            ],
        };
        let bytes = encode_v3(&shader(), "w27", Some(&meta));
        assert_eq!(&bytes[..4], b"VSH3");
        assert_eq!(
            decode_entry(&bytes),
            Some((shader(), b"w27".to_vec(), Some(meta)))
        );
        assert_eq!(decode_entry(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode_entry(&[bytes.as_slice(), &[0]].concat()), None);

        // VSH3 without metadata also round-trips cleanly.
        let no_meta = encode_v3(&shader(), "w27", None);
        assert_eq!(
            decode_entry(&no_meta),
            Some((shader(), b"w27".to_vec(), None))
        );
    }

    #[test]
    fn rt_mode_and_fingerprint_cache_isolation() {
        assert_eq!(normalize_rt_mode(None), None);
        assert_eq!(normalize_rt_mode(Some("")), None);
        assert_eq!(normalize_rt_mode(Some("off")), None);
        assert_eq!(normalize_rt_mode(Some("OFF")), None);
        assert_eq!(normalize_rt_mode(Some(" 0 ")), None);
        assert_eq!(normalize_rt_mode(Some("hw")).as_deref(), Some("hw"));
        assert_eq!(normalize_rt_mode(Some(" HW ")).as_deref(), Some("hw"));
        assert_eq!(normalize_rt_mode(Some("sw")).as_deref(), Some("sw"));
        assert_eq!(normalize_rt_mode(Some("shadow")).as_deref(), Some("shadow"));

        let base = b"version 4\x02\x00\x00\x00";
        let host = [42u32, 99];
        let fp_off = fingerprint_bytes(base, Some("off"), &[], &host);
        let fp_unset = fingerprint_bytes(base, None, &[], &host);
        let fp_hw = fingerprint_bytes(base, Some("hw"), &[], &host);
        let fp_sw = fingerprint_bytes(base, Some("sw"), &[], &host);
        let fp_shadow = fingerprint_bytes(base, Some("shadow"), &[], &host);
        let fp_opt = fingerprint_bytes(base, Some("off"), &[("DXIL_OPT", "v1")], &host);

        assert_eq!(fp_off, fp_unset);
        assert_ne!(fp_off, fp_hw);
        assert_ne!(fp_off, fp_sw);
        assert_ne!(fp_off, fp_shadow);
        assert_ne!(fp_hw, fp_sw);
        assert_ne!(fp_hw, fp_shadow);
        assert_ne!(fp_off, fp_opt);

        // Zero collision in the actual disk cache between RT mode off and hw.
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let container = b"shared-rt-shader-container".as_slice();
        let mut s_off = shader();
        s_off.dxil = b"DXBC-OFF".to_vec();
        let mut s_hw = shader();
        s_hw.dxil = b"DXBC-HWRT".to_vec();
        let off_runs = AtomicU64::new(0);
        let hw_runs = AtomicU64::new(0);

        let got_off = cached(
            &cache,
            &fp_off,
            container,
            |_| {
                off_runs.fetch_add(1, Ordering::Relaxed);
                Ok(s_off.clone())
            },
            false,
        )
        .unwrap();
        let got_hw = cached(
            &cache,
            &fp_hw,
            container,
            |_| {
                hw_runs.fetch_add(1, Ordering::Relaxed);
                Ok(s_hw.clone())
            },
            false,
        )
        .unwrap();
        assert_eq!(got_off.dxil, b"DXBC-OFF");
        assert_eq!(got_hw.dxil, b"DXBC-HWRT");
        assert_eq!(off_runs.load(Ordering::Relaxed), 1);
        assert_eq!(hw_runs.load(Ordering::Relaxed), 1);

        // Re-fetching each mode returns its own isolated cached entry with 0 extra translates.
        assert_eq!(
            cached(&cache, &fp_off, container, |_| unreachable!("off must hit"), false)
                .unwrap()
                .dxil,
            b"DXBC-OFF"
        );
        assert_eq!(
            cached(&cache, &fp_hw, container, |_| unreachable!("hw must hit"), false)
                .unwrap()
                .dxil,
            b"DXBC-HWRT"
        );
    }

    #[test]
    fn linked_shaders_round_trip_in_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [5u8; 32];
        let mut ms = shader();
        ms.stage = HwStage::Ms;
        ms.dxil = b"DXBC-LINKED-MS".to_vec();
        let mut ps = shader();
        ps.stage = HwStage::Ps;
        ps.dxil = b"DXBC-LINKED-PS".to_vec();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8], has_ps: Option<&[u8]>| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok((ms.clone(), has_ps.map(|_| ps.clone())))
        };

        let first = cached_linked(&cache, &build, "w27", b"ms-bytes", Some(b"ps-bytes"), translate, false)
            .unwrap();
        let second = cached_linked(&cache, &build, "w27", b"ms-bytes", Some(b"ps-bytes"), translate, false)
            .unwrap();
        assert_eq!(first, (ms.clone(), Some(ps.clone())));
        assert_eq!(second, first);
        assert_eq!(runs.load(Ordering::Relaxed), 1);

        // Same mesh shader without pixel shader has a distinct key.
        let no_ps = cached_linked(&cache, &build, "w27", b"ms-bytes", None, translate, false).unwrap();
        assert_eq!(no_ps, (ms, None));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn w28_shader_switches_isolate_fingerprint_and_cache() {
        let base = b"version 5\x02\x00\x00\x00";
        let host = [64u32, 1, 0x3f_ffff, 0x40_0000];

        // Default (unset) and explicit "1" produce identical empty tag sets & fingerprints.
        let tags_unset = w28_switch_tags(|_| None);
        let tags_all_one = w28_switch_tags(|_| Some("1".to_owned()));
        assert!(tags_unset.is_empty());
        assert!(tags_all_one.is_empty());
        let fp_default = fingerprint_bytes(base, Some("off"), &[], &host);

        // Toggling each Wave-28 switch independently to "0" yields a unique fingerprint
        // distinct from default and from every other switch.
        let mut seen = std::collections::HashSet::new();
        seen.insert(fp_default);
        let mut per_switch_fps = Vec::new();
        for &sw in W28_SHADER_SWITCHES {
            let owned = w28_switch_tags(|name| (name == sw).then(|| "0".to_owned()));
            assert_eq!(owned.len(), 1);
            assert_eq!(owned[0].0, sw);
            assert_eq!(owned[0].1, "0");
            let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
            let fp = fingerprint_bytes(base, Some("off"), &refs, &host);
            assert!(
                seen.insert(fp),
                "switch {sw}=0 collided with default or another Wave-28 switch"
            );
            per_switch_fps.push((sw, fp));
        }
        assert_eq!(per_switch_fps.len(), W28_SHADER_SWITCHES.len());

        // Verify disk cache isolation between default ON and `VICTORY_ELIDE_TABLE_CLAMP=0`.
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let container = b"w28-table-clamp-container".as_slice();
        let mut s_on = shader();
        s_on.dxil = b"DXBC-W28-CLAMP-ELIDED".to_vec();
        let mut s_off = shader();
        s_off.dxil = b"DXBC-W28-CLAMP-KEPT".to_vec();
        let fp_clamp_off = per_switch_fps
            .iter()
            .find(|(k, _)| *k == "VICTORY_ELIDE_TABLE_CLAMP")
            .unwrap()
            .1;
        let got_on = cached(&cache, &fp_default, container, |_| Ok(s_on.clone()), false).unwrap();
        let got_off = cached(&cache, &fp_clamp_off, container, |_| Ok(s_off.clone()), false).unwrap();
        assert_eq!(got_on.dxil, b"DXBC-W28-CLAMP-ELIDED");
        assert_eq!(got_off.dxil, b"DXBC-W28-CLAMP-KEPT");
    }

    #[test]
    fn vsh3_and_linked_round_trip_uses_heap_buffers_without_t255() {
        // Elided t255 shader: `root_srvs` does NOT contain SLOT_STRIDES, yet
        // `uses_heap_buffers` must survive VSH3 (with and without meta) and linked cache.
        let mut elided = shader();
        elided.root_srvs = vec![0];
        elided.uses_heap_buffers = true;
        assert!(!elided.root_srvs.contains(&victory_shader::emit::SLOT_STRIDES));

        let v3_no_meta = encode_v3(&elided, "w28", None);
        assert_eq!(decode_entry(&v3_no_meta), Some((elided.clone(), b"w28".to_vec(), None)));

        let meta = ShaderMeta {
            threads: None,
            stores: false,
            stores_by_address: false,
            used: Vec::new(),
        };
        let v3_with_meta = encode_v3(&elided, "w28", Some(&meta));
        assert_eq!(
            decode_entry(&v3_with_meta),
            Some((elided.clone(), b"w28".to_vec(), Some(meta)))
        );

        let mut ms = elided.clone();
        ms.stage = HwStage::Ms;
        let linked_bytes = encode_linked(&ms, Some(&elided), "w28");
        assert_eq!(
            decode_linked(&linked_bytes),
            Some(((ms.clone(), Some(elided.clone())), b"w28".to_vec()))
        );

        // Legacy VSH2 entry with SLOT_STRIDES in `root_srvs` infers `uses_heap_buffers = true`.
        let mut legacy = shader();
        legacy.root_srvs = vec![victory_shader::emit::SLOT_STRIDES];
        legacy.uses_heap_buffers = true;
        let v2_bytes = encode_v2(&legacy, "w26");
        assert_eq!(decode_entry(&v2_bytes), Some((legacy, b"w26".to_vec(), None)));
    }

    #[test]
    fn rt_lift_switches_isolate_fingerprint_and_preserve_defaults() {
        let base = b"version 5\x02\x00\x00\x00";
        let host = [64u32, 1, 0x3f_ffff, 0x40_0000];

        // Default (unset), empty, and explicit `VICTORY_RT_LIFT=1` produce empty tag sets
        // and byte-identical fingerprints so existing caches are unaffected.
        assert!(collect_extra_fingerprint_tags(|_| None).is_empty());
        assert!(collect_extra_fingerprint_tags(|k| match k {
            "VICTORY_RT_LIFT" => Some("1".to_owned()),
            "VICTORY_RT_LIFT_SKIP" => Some("   ".to_owned()),
            _ => None,
        })
        .is_empty());
        let fp_default = fingerprint_bytes(base, Some("hw"), &[], &host);

        // `VICTORY_RT_LIFT=0` produces a distinct fingerprint.
        let lift_off = collect_extra_fingerprint_tags(|k| {
            (k == "VICTORY_RT_LIFT").then(|| "0".to_owned())
        });
        assert_eq!(lift_off, vec![("VICTORY_RT_LIFT", "0".to_owned())]);
        let lift_off_refs: Vec<(&str, &str)> =
            lift_off.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let fp_lift_off = fingerprint_bytes(base, Some("hw"), &lift_off_refs, &host);
        assert_ne!(fp_lift_off, fp_default);

        // `VICTORY_RT_LIFT_SKIP=32ed072b` produces a distinct fingerprint from both default
        // and `VICTORY_RT_LIFT=0`, and different skip filters produce distinct fingerprints.
        let skip_a = collect_extra_fingerprint_tags(|k| {
            (k == "VICTORY_RT_LIFT_SKIP").then(|| " 32ed072b ".to_owned())
        });
        assert_eq!(skip_a, vec![("VICTORY_RT_LIFT_SKIP", "32ed072b".to_owned())]);
        let skip_a_refs: Vec<(&str, &str)> =
            skip_a.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let fp_skip_a = fingerprint_bytes(base, Some("hw"), &skip_a_refs, &host);
        assert_ne!(fp_skip_a, fp_default);
        assert_ne!(fp_skip_a, fp_lift_off);

        let skip_b = collect_extra_fingerprint_tags(|k| {
            (k == "VICTORY_RT_LIFT_SKIP").then(|| "3592426e".to_owned())
        });
        let skip_b_refs: Vec<(&str, &str)> =
            skip_b.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let fp_skip_b = fingerprint_bytes(base, Some("hw"), &skip_b_refs, &host);
        assert_ne!(fp_skip_b, fp_skip_a);
    }

    #[test]
    fn rt_max_dist_isolates_fingerprint_and_preserves_defaults() {
        let base = b"version 5\x02\x00\x00\x00";
        let host = [64u32, 1, 0x3f_ffff, 0x40_0000];

        // Default (unset), empty, `"0"`, negative, and non-finite values omit the tag
        // so default HWRT and RT-OFF caches remain 100% byte-identical.
        for disabled in [None, Some(""), Some("0"), Some("0.0"), Some("-10"), Some("NaN"), Some("inf")] {
            let tags = collect_extra_fingerprint_tags(|k| {
                (k == "VICTORY_RT_MAX_DIST").then(|| disabled.map(str::to_owned)).flatten()
            });
            assert!(tags.is_empty(), "disabled VICTORY_RT_MAX_DIST={disabled:?} must omit tag");
        }
        let fp_hw_default = fingerprint_bytes(base, Some("hw"), &[], &host);
        let fp_off_default = fingerprint_bytes(base, Some("off"), &[], &host);

        // `"120"` and `"120.0"` share one canonical IEEE-754 hex tag and isolate from default and `"60.0"`.
        let tags_120 = collect_extra_fingerprint_tags(|k| {
            (k == "VICTORY_RT_MAX_DIST").then(|| "120".to_owned())
        });
        let tags_120_f = collect_extra_fingerprint_tags(|k| {
            (k == "VICTORY_RT_MAX_DIST").then(|| " 120.0 ".to_owned())
        });
        let tags_60 = collect_extra_fingerprint_tags(|k| {
            (k == "VICTORY_RT_MAX_DIST").then(|| "60.0".to_owned())
        });
        assert_eq!(tags_120, tags_120_f);
        assert_eq!(tags_120, vec![("VICTORY_RT_MAX_DIST", "42f00000".to_owned())]);
        let refs_120: Vec<(&str, &str)> = tags_120.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let refs_60: Vec<(&str, &str)> = tags_60.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let fp_hw_120 = fingerprint_bytes(base, Some("hw"), &refs_120, &host);
        let fp_hw_60 = fingerprint_bytes(base, Some("hw"), &refs_60, &host);
        assert_ne!(fp_hw_120, fp_hw_default);
        assert_ne!(fp_hw_120, fp_off_default);
        assert_ne!(fp_hw_120, fp_hw_60);
    }

    #[test]
    fn non_bvh_containers_reuse_rt_off_cache_while_bvh_stays_isolated() {
        // Non-container bytes safely return false (non-BVH).
        assert!(!container_has_bvh(b"not a dxbc container"));

        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let mut pos = 0usize;
        let mut total = 0usize;
        let mut bvh_count = 0usize;
        let mut sample_non_bvh: Option<Vec<u8>> = None;
        let mut sample_bvh: Option<Vec<u8>> = None;
        while pos + 37 <= data.len() {
            let stage = data[pos];
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let blob = &data[pos..pos + len];
            pos += len;
            total += 1;
            let has_bvh = container_has_bvh(blob);
            if has_bvh {
                bvh_count += 1;
                if sample_bvh.is_none() {
                    sample_bvh = Some(blob.to_vec());
                }
            } else if stage == 5 && sample_non_bvh.is_none() {
                sample_non_bvh = Some(blob.to_vec());
            }
        }
        assert!(total > 1000, "expected GTA VI shader corpus, got {total}");
        assert_eq!(
            bvh_count, 64,
            "expected exactly 64 BVH shaders in GTA VI corpus (all other {} non-BVH shaders must reuse RT-OFF cache)",
            total - bvh_count
        );

        // Verify disk cache reuse for non-BVH compute shader across RT-OFF <-> HWRT
        // and strict isolation for BVH compute shader across RT-OFF <-> HWRT.
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let base = b"version 5\x02\x00\x00\x00";
        let host = [64u32, 1, 0x3f_ffff, 0x40_0000];
        let fp_off = fingerprint_bytes(base, None, &[], &host);
        let fp_hw = fingerprint_bytes(base, Some("hw"), &[], &host);
        let pick_fp = |c: &[u8], hw_active: bool| {
            if hw_active && container_has_bvh(c) {
                fp_hw
            } else {
                fp_off
            }
        };

        let non_bvh = sample_non_bvh.expect("sample non-BVH compute shader");
        let bvh = sample_bvh.expect("sample BVH compute shader");
        assert_eq!(pick_fp(&non_bvh, false), pick_fp(&non_bvh, true));
        assert_ne!(pick_fp(&bvh, false), pick_fp(&bvh, true));

        let mut s_non_bvh = shader();
        s_non_bvh.stage = HwStage::Cs;
        s_non_bvh.dxil = b"DXBC-NON-BVH-WARM".to_vec();
        let runs = AtomicU64::new(0);
        // Populated in RT-OFF, then fetched in HWRT -> 0 retranslations & byte-identical DXIL!
        let off_got = cached(
            &cache,
            &pick_fp(&non_bvh, false),
            &non_bvh,
            |_| {
                runs.fetch_add(1, Ordering::Relaxed);
                Ok(s_non_bvh.clone())
            },
            false,
        )
        .unwrap();
        let hw_got = cached(
            &cache,
            &pick_fp(&non_bvh, true),
            &non_bvh,
            |_| unreachable!("non-BVH shader must hit RT-OFF cache under HWRT"),
            false,
        )
        .unwrap();
        assert_eq!(off_got.dxil, hw_got.dxil);
        assert_eq!(runs.load(Ordering::Relaxed), 1);

        // BVH shader keeps distinct RT-OFF vs HWRT cache entries with zero collision.
        let mut s_bvh_off = shader();
        s_bvh_off.stage = HwStage::Cs;
        s_bvh_off.dxil = b"DXBC-BVH-SW".to_vec();
        let mut s_bvh_hw = shader();
        s_bvh_hw.stage = HwStage::Cs;
        s_bvh_hw.dxil = b"DXBC-BVH-HWRT".to_vec();
        let got_bvh_off =
            cached(&cache, &pick_fp(&bvh, false), &bvh, |_| Ok(s_bvh_off.clone()), false).unwrap();
        let got_bvh_hw =
            cached(&cache, &pick_fp(&bvh, true), &bvh, |_| Ok(s_bvh_hw.clone()), false).unwrap();
        assert_eq!(got_bvh_off.dxil, b"DXBC-BVH-SW");
        assert_eq!(got_bvh_hw.dxil, b"DXBC-BVH-HWRT");
    }

    #[test]
    fn r2_pathological_cfg_guard_hw_v2_tag_and_fault_shader_audit() {
        // 1. Toggle parser & BVH generation tag invariants.
        assert!(parse_rt_nonbvh_reuse_enabled(None));
        assert!(parse_rt_nonbvh_reuse_enabled(Some("")));
        assert!(parse_rt_nonbvh_reuse_enabled(Some("1")));
        assert!(!parse_rt_nonbvh_reuse_enabled(Some("0")));
        assert!(!parse_rt_nonbvh_reuse_enabled(Some("off")));
        assert!(!parse_rt_nonbvh_reuse_enabled(Some("FALSE")));
        assert!(!allow_huge_cfg_enabled_from(None));
        assert!(allow_huge_cfg_enabled_from(Some("1")));
        assert!(!allow_huge_cfg_enabled_from(Some("0")));

        assert_eq!(bvh_rt_gen_tag(None), None);
        assert_eq!(bvh_rt_gen_tag(Some("off")), None);
        assert_eq!(bvh_rt_gen_tag(Some("sw")), None);
        assert_eq!(
            bvh_rt_gen_tag(Some("hw")),
            Some(("VICTORY_RT_BVH_GEN", HWRT_BVH_CACHE_TAG))
        );

        let base = b"version 5\x02\x00\x00\x00";
        let host = [64u32, 1, 0x3f_ffff, 0x40_0000];
        let fp_w31_hw = fingerprint_bytes(base, Some("hw"), &[], &host);
        let fp_w32_hw_bvh =
            fingerprint_bytes(base, Some("hw"), &[("VICTORY_RT_BVH_GEN", HWRT_BVH_CACHE_TAG)], &host);
        let fp_off = fingerprint_bytes(base, None, &[], &host);
        assert_ne!(fp_w32_hw_bvh, fp_w31_hw, "W32 BVH tag must isolate from stale W31 HWRT cache");
        assert_ne!(fp_w32_hw_bvh, fp_off, "W32 BVH tag must isolate from RT-OFF");

        // 2. Real GTA VI shader audit: `39f0e9aeb156a61c` (63.6s hang),
        //    `3173882c28a20b75` (`170157` fault), `7477b30d3a90be1a` (`170349` fault).
        let path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let mut pos = 0usize;
        let mut found: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
        while pos + 37 <= data.len() {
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
            if matches!(
                hash_hex.as_str(),
                "39f0e9aeb156a61c" | "3173882c28a20b75" | "7477b30d3a90be1a"
            ) {
                found.insert(hash_hex, blob.to_vec());
            }
        }
        let s39 = found.get("39f0e9aeb156a61c").expect("39f0e9aeb156a61c in known-shaders.bin");
        assert!(
            container_exceeds_host_cfg_fanin(s39),
            "39f0e9aeb156a61c must be caught by container_exceeds_host_cfg_fanin before cache hit"
        );
        assert!(!container_has_bvh(s39));

        // Even if a legacy pre-guard VSH2 cache entry is planted on disk for `39f0e9aeb156a61c`,
        // `host_shader_with_meta` rejects it before reading the cache!
        assert!(host_shader_with_meta(s39).is_err());

        // Audit `3173882c28a20b75` and `7477b30d3a90be1a`: neither is BVH nor pathological CFG,
        // and compare their fresh translations vs any on-disk RT-OFF cached entry!
        let _ = crate::host::host();
        let disk_cache = Cache::open(std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\shaders",
        ))
        .ok();
        let fp_disk_off = build_non_rt();
        for hash in ["3173882c28a20b75", "7477b30d3a90be1a"] {
            let blob = found.get(hash).unwrap_or_else(|| panic!("{hash} missing"));
            let has_bvh = container_has_bvh(blob);
            let huge_cfg = container_exceeds_host_cfg_fanin(blob);
            assert!(!has_bvh, "{hash} is non-BVH");
            assert!(!huge_cfg, "{hash} is not pathological CFG");
            let meta = analyze_container(blob).unwrap();
            let fresh = victory_shader::emit::translate(blob).unwrap();
            let mut disk_note = String::from("no-disk-entry");
            if let Some(ref dc) = disk_cache {
                let input = [&fp_disk_off[..], blob.as_slice()].concat();
                let probe = Translate {
                    translate: |_: &[u8]| Err("probe".to_owned()),
                    source: SOURCE,
                    ran: AtomicBool::new(false),
                };
                let key = victory_pipeline::CacheKey::new(&probe, &input);
                let p = dc.path_for(&key);
                if let Ok(bytes) = std::fs::read(&p) {
                    if let Some((cached_sh, made_by, cached_meta)) = decode_entry(&bytes) {
                        let same_dxil = cached_sh.dxil == fresh.dxil;
                        let same_srvs = cached_sh.root_srvs == fresh.root_srvs;
                        let same_uavs = cached_sh.root_uavs == fresh.root_uavs;
                        let same_cbvs = cached_sh.root_cbvs == fresh.root_cbvs;
                        let same_ud = cached_sh.user_data == fresh.user_data;
                        let same_heap = cached_sh.uses_heap_buffers == fresh.uses_heap_buffers;
                        let magic = std::str::from_utf8(&bytes[..4]).unwrap_or("?");
                        disk_note = format!(
                            "magic={magic} made_by={}.. same(dxil={same_dxil},srvs={same_srvs},uavs={same_uavs},cbvs={same_cbvs},ud={same_ud},heap={same_heap}) cached_srvs={:?} cached_heap={} cached_meta={}",
                            String::from_utf8_lossy(&made_by[..made_by.len().min(8)]),
                            cached_sh.root_srvs,
                            cached_sh.uses_heap_buffers,
                            cached_meta.is_some(),
                        );
                    }
                }
            }
            eprintln!(
                "AUDIT {hash}: has_bvh={has_bvh} huge_cfg={huge_cfg} stores={} stores_by_addr={} fresh(srvs={:?}, uavs={:?}, cbvs={:?}, ud={}, heap={}, dxil={}) | disk: {disk_note}",
                meta.stores,
                meta.stores_by_address,
                fresh.root_srvs,
                fresh.root_uavs,
                fresh.root_cbvs,
                fresh.user_data.len(),
                fresh.uses_heap_buffers,
                fresh.dxil.len(),
            );
        }
    }

    #[test]
    fn rt_skip_far_and_hw_v3_isolate_bvh_only_and_preserve_rt_off() {
        // 1. Default / falsy `VICTORY_RT_SKIP_FAR` values omit the cache tag completely.
        for raw in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("NO")] {
            let tags = rt_skip_far_tags(|k| (k == "VICTORY_RT_SKIP_FAR").then(|| raw.map(str::to_owned)).flatten());
            assert!(tags.is_empty(), "VICTORY_RT_SKIP_FAR={raw:?} must emit no tag");
        }
        // Truthy values normalize to `"1"`.
        for raw in ["1", "true", "ON", "yes"] {
            let tags = rt_skip_far_tags(|k| (k == "VICTORY_RT_SKIP_FAR").then(|| raw.to_owned()));
            assert_eq!(tags, vec![("VICTORY_RT_SKIP_FAR", "1".to_owned())]);
        }

        // 2. Non-RT (`w28_switch_tags`) NEVER includes `VICTORY_RT_SKIP_FAR`, while
        //    `rt_only_switch_tags` DOES — preserving 100% byte-identical RT-OFF / non-BVH keys.
        let env_skip_far = |k: &str| (k == "VICTORY_RT_SKIP_FAR").then(|| "1".to_owned());
        assert!(w28_switch_tags(env_skip_far).is_empty());
        assert_eq!(
            rt_only_switch_tags(env_skip_far),
            vec![("VICTORY_RT_SKIP_FAR", "1".to_owned())]
        );

        // 3. `hw_v3` isolates BVH entries from stale `hw_v2` and RT-OFF; `VICTORY_RT_SKIP_FAR=1`
        //    isolates BVH entries from default `hw_v3`.
        assert_eq!(HWRT_BVH_CACHE_TAG, "hw_v4");
        let base = b"version 5\x02\x00\x00\x00";
        let host = [64u32, 1, 0x3f_ffff, 0x40_0000];
        let fp_off = fingerprint_bytes(base, None, &[], &host);
        let fp_hw_v2 = fingerprint_bytes(base, Some("hw"), &[("VICTORY_RT_BVH_GEN", "hw_v2")], &host);
        let fp_hw_v3 =
            fingerprint_bytes(base, Some("hw"), &[("VICTORY_RT_BVH_GEN", HWRT_BVH_CACHE_TAG)], &host);
        let fp_hw_v3_skip_far = fingerprint_bytes(
            base,
            Some("hw"),
            &[("VICTORY_RT_SKIP_FAR", "1"), ("VICTORY_RT_BVH_GEN", HWRT_BVH_CACHE_TAG)],
            &host,
        );
        assert_ne!(fp_hw_v3, fp_off);
        assert_ne!(fp_hw_v3, fp_hw_v2);
        assert_ne!(fp_hw_v3_skip_far, fp_hw_v3);
        assert_ne!(fp_hw_v3_skip_far, fp_off);
    }

    #[test]
    fn port_cbv0_reuse_predicate_and_corpus_audit() {
        assert!(parse_port_cbv0_reuse_enabled(None));
        assert!(parse_port_cbv0_reuse_enabled(Some("1")));
        assert!(!parse_port_cbv0_reuse_enabled(Some("0")));
        assert!(!parse_port_cbv0_reuse_enabled(Some("off")));
        assert!(!parse_port_cbv0_reuse_enabled(Some("FALSE")));
        // Invalid container conservatively returns true so it never aliases across modes.
        assert!(container_uses_port_cbv(b"not a dxbc container"));

        let base = b"version 5\x02\x00\x00\x00";
        let mut with_cbv = base.to_vec();
        with_cbv.extend_from_slice(b"VICTORY_PORT_CBV=1");
        let host = [64u32, 1, 0x3f_ffff, 0x40_0000];
        let fp_cbv1 = fingerprint_bytes(&with_cbv, None, &[], &host);
        let fp_cbv0 = fingerprint_bytes(base, None, &[], &host);
        assert_ne!(fp_cbv1, fp_cbv0);

        let shaders_path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-shaders.bin",
        );
        let Ok(data) = std::fs::read(shaders_path) else {
            return;
        };
        let mut pos = 0usize;
        let mut total = 0usize;
        let mut uses_cbv_any = 0usize;
        let mut has_explicit_cbv = 0usize;
        let mut has_res_heap_only = 0usize;
        let mut has_untyped_desc_only = 0usize;
        let mut has_table_smem_only = 0usize;
        let mut by_hash: std::collections::HashMap<[u8; 32], bool> = std::collections::HashMap::new();
        let mut sample_non_cbv: Option<Vec<u8>> = None;
        let mut sample_cbv: Option<Vec<u8>> = None;
        while pos + 37 <= data.len() {
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&data[pos + 1..pos + 33]);
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let blob = &data[pos..pos + len];
            pos += len;
            total += 1;
            let uses = container_uses_port_cbv(blob);
            by_hash.insert(hash, uses);
            if uses {
                uses_cbv_any += 1;
                if sample_cbv.is_none() {
                    sample_cbv = Some(blob.to_vec());
                }
                if let Ok(c) = Container::parse(blob)
                    && let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))
                    && let Ok(progs) = victory_shader::native_programs(part.data)
                {
                    if progs.iter().any(|p| p.used.iter().any(|u| u.kind == ResourceType::Cbv)) {
                        has_explicit_cbv += 1;
                    } else if progs.iter().any(|p| p.layout.iter().any(|rp| rp.root == RootType::ResourceHeap)) {
                        has_res_heap_only += 1;
                    } else if progs.iter().any(|p| {
                        p.layout.iter().any(|rp| {
                            rp.root == RootType::Descriptor
                                && p.used
                                    .iter()
                                    .find(|u| u.user_data == rp.user_data)
                                    .is_none_or(|u| u.kind == ResourceType::Cbv)
                        })
                    }) {
                        has_untyped_desc_only += 1;
                    } else {
                        has_table_smem_only += 1;
                    }
                }
            } else if sample_non_cbv.is_none() {
                sample_non_cbv = Some(blob.to_vec());
            }
        }
        let reusable = total - uses_cbv_any;

        // Verify disk cache reuse for non-CBV shader across PORT_CBV=1 -> PORT_CBV=0
        // and strict isolation for CBV shader across PORT_CBV=1 -> PORT_CBV=0.
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let pick_fp = |c: &[u8], port_cbv_on: bool| {
            if port_cbv_on || !container_uses_port_cbv(c) {
                fp_cbv1
            } else {
                fp_cbv0
            }
        };
        let non_cbv = sample_non_cbv.expect("at least one non-CBV shader in corpus");
        let cbv = sample_cbv.expect("at least one CBV shader in corpus");
        assert_eq!(pick_fp(&non_cbv, true), pick_fp(&non_cbv, false));
        assert_ne!(pick_fp(&cbv, true), pick_fp(&cbv, false));

        let mut s_shared = shader();
        s_shared.dxil = b"DXBC-NON-CBV-SHARED".to_vec();
        let runs = AtomicU64::new(0);
        let got_1 = cached(
            &cache,
            &pick_fp(&non_cbv, true),
            &non_cbv,
            |_| {
                runs.fetch_add(1, Ordering::Relaxed);
                Ok(s_shared.clone())
            },
            false,
        )
        .unwrap();
        let got_0 = cached(
            &cache,
            &pick_fp(&non_cbv, false),
            &non_cbv,
            |_| unreachable!("non-CBV shader must reuse PORT_CBV=1 cache under PORT_CBV=0"),
            false,
        )
        .unwrap();
        assert_eq!(got_1.dxil, got_0.dxil);
        assert_eq!(runs.load(Ordering::Relaxed), 1);

        let mut s_cbv1 = shader();
        s_cbv1.dxil = b"DXBC-CBV-RAW-TWIN".to_vec();
        let mut s_cbv0 = shader();
        s_cbv0.dxil = b"DXBC-CBV-NATIVE-256".to_vec();
        assert_eq!(
            cached(&cache, &pick_fp(&cbv, true), &cbv, |_| Ok(s_cbv1.clone()), false)
                .unwrap()
                .dxil,
            b"DXBC-CBV-RAW-TWIN"
        );
        assert_eq!(
            cached(&cache, &pick_fp(&cbv, false), &cbv, |_| Ok(s_cbv0.clone()), false)
                .unwrap()
                .dxil,
            b"DXBC-CBV-NATIVE-256"
        );

        // Also check early pipelines (`early-pipelines.txt` + `known-pipelines.bin`)!
        let mut early_total = 0usize;
        let mut early_reusable = 0usize;
        let mut early_needs_cbv0 = 0usize;
        let early_path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\early-pipelines.txt",
        );
        let pipes_path = std::path::Path::new(
            r"C:\Users\Admin\Desktop\AI m2\hydrogen1\VIctory-Launcher\cache\pipelines\known-pipelines.bin",
        );
        if let (Ok(early_txt), Ok(pipes_bin)) = (std::fs::read_to_string(early_path), std::fs::read(pipes_path)) {
            let mut early_keys: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
            for line in early_txt.lines() {
                let s = line.trim();
                if s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
                    let mut k = [0u8; 16];
                    for i in 0..16 {
                        k[i] = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap();
                    }
                    early_keys.insert(k);
                }
            }
            let mut ppos = 0usize;
            while ppos + 4 <= pipes_bin.len() {
                let elen = u32::from_le_bytes(pipes_bin[ppos..ppos + 4].try_into().unwrap()) as usize;
                ppos += 4;
                if ppos + elen > pipes_bin.len() {
                    break;
                }
                let entry = &pipes_bin[ppos..ppos + elen];
                ppos += elen;
                if entry.len() < 17 {
                    continue;
                }
                let key: [u8; 16] = entry[..16].try_into().unwrap();
                if !early_keys.contains(&key) {
                    continue;
                }
                let n_stages = entry[16] as usize;
                let mut off = 17usize;
                let mut pipe_uses = false;
                for _ in 0..n_stages {
                    if off + 33 > entry.len() {
                        pipe_uses = true;
                        break;
                    }
                    let shash: [u8; 32] = entry[off + 1..off + 33].try_into().unwrap();
                    off += 33;
                    if *by_hash.get(&shash).unwrap_or(&true) {
                        pipe_uses = true;
                    }
                }
                early_total += 1;
                if pipe_uses {
                    early_needs_cbv0 += 1;
                } else {
                    early_reusable += 1;
                }
            }
        }
        eprintln!(
            "PORT_CBV_CORPUS_AUDIT: total_shaders={total}, reusable_non_cbv={reusable} ({:.1}%), needs_cbv0={uses_cbv_any} ({:.1}%) [explicit_cbv={has_explicit_cbv}, res_heap_only={has_res_heap_only}, untyped_desc_only={has_untyped_desc_only}, table_smem_only={has_table_smem_only}] | early_pipelines={early_total}, early_reusable={early_reusable} ({:.1}%), early_needs_cbv0={early_needs_cbv0}",
            100.0 * reusable as f64 / total.max(1) as f64,
            100.0 * uses_cbv_any as f64 / total.max(1) as f64,
            100.0 * early_reusable as f64 / early_total.max(1) as f64,
        );
        assert!(total > 1000);
    }
}
