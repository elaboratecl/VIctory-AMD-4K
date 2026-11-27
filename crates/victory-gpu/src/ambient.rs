//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VICTORY_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VICTORY_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Writes the title's reflections for the last time in a frame
    /// ([`REFLECTIONS`]).
    Reflections,
    /// HDR scene-color / temporal-resolve / TAA2 / bloom / luminance compute
    /// outputs whose 2D float UAVs are scrubbed of NaN/Inf and clamped to
    /// prevent whiteout blowups (`VICTORY_HDR_SCRUB`, live `hdr_cap`).
    ScrubHdr,
}

/// Element layout of a 2D float UAV scrubbed by [`scrub_2d`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ScrubKind {
    /// `DXGI_FORMAT_R11G11B10_FLOAT` (26).
    Float3,
    /// `DXGI_FORMAT_R16G16B16A16_FLOAT` (10) or `DXGI_FORMAT_R32G32B32A32_FLOAT` (2).
    Float4,
    /// `DXGI_FORMAT_R32_FLOAT` (41) or `DXGI_FORMAT_R16_FLOAT` (54).
    Float1,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if has(b"CS_UpdateHistory") {
        Some(Role::Reflections)
    } else if has(b"CS_ApplyCombinedDeferred")
        || has(b"CS_SceneColorTemporalResolve")
        || has(b"CS_TAA2_Resolve")
        || has(b"CS_BloomDownsampleKaris")
        || has(b"CS_ComputeLuminanceBilateralGrid")
        || has(b"CS_TransmissionVolumetrics")
    {
        Some(Role::ScrubHdr)
    } else {
        None
    }
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where `CS_UpdateHistory` writes the title's reflections for the last time
/// in a frame (R9G9B9E5 as 32-bit integers). Without RT rays, reflections hold
/// the outdoor sky on glossy surfaces and glass indoors (myokex 3b18355).
pub(crate) const REFLECTIONS: (u8, u32) = (1, 40);

/// The most a reflection may hold as a multiple of the light around
/// (`VICTORY_AMBIENT_REFLECT=<part>` or live `ambient_reflect_pct`; 0 leaves
/// reflections alone).
fn reflect() -> f32 {
    if let Some(pct) = crate::livecfg::get_u64(crate::livecfg::Key::AmbientReflectPct) {
        return (pct as f32) / 100.0;
    }
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_REFLECT").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn set() -> Set {
    if let Some(pct) = crate::livecfg::get_u64(crate::livecfg::Key::AmbientPct) {
        return if pct == 0 {
            Set::Off
        } else {
            Set::Estimate((pct as f32) / 100.0)
        };
    }
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| parse(&std::env::var("VICTORY_AMBIENT").unwrap_or_default()))
}

/// Minimum indirect ambient floor for genuinely dark/night outdoor scenes
/// (`VICTORY_AMBIENT_FLOOR=<float>` or live `ambient_floor_x1000`, e.g. `20` = `0.020`).
/// Bright daytime and indoor rooms already exceed this floor and remain untouched.
fn ambient_floor() -> f32 {
    if let Some(milli) = crate::livecfg::get_u64(crate::livecfg::Key::AmbientFloor) {
        return (milli as f32) / 1000.0;
    }
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_AMBIENT_FLOOR")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
    })
}

/// Whether the stand-in is on: set, and the title's rays find nothing.
pub(crate) fn on() -> bool {
    set() != Set::Off && !crate::pipeline::builder_runs()
}

/// Whether the HDR/TAA/Bloom UAV NaN/Inf scrubber is active
/// (`VICTORY_HDR_SCRUB=0` disables; live `hdr_cap = 0` disables; default on).
pub(crate) fn scrub_on() -> bool {
    if let Some(cap) = crate::livecfg::get_u64(crate::livecfg::Key::HdrCap) {
        return cap > 0;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HDR_SCRUB").is_none_or(|v| v != "0"))
}

/// Maximum HDR channel value kept by [`scrub_2d`] (`VICTORY_HDR_SCRUB_MAX` or
/// live `hdr_cap`; default `16.0` preserves lamps/speculars while stopping
/// runaway exposure/bloom whiteouts).
fn hdr_cap() -> f32 {
    if let Some(cap) = crate::livecfg::get_u64(crate::livecfg::Key::HdrCap) {
        return cap as f32;
    }
    static CAP: OnceLock<f32> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_HDR_SCRUB_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(16.0)
    })
}

/// The most the air scatters, as a multiple of the light around
/// (`VICTORY_AMBIENT_AIR=<multiple>` or live `ambient_air_pct`; unset: env default).
fn air() -> f32 {
    if let Some(pct) = crate::livecfg::get_u64(crate::livecfg::Key::AmbientAirPct) {
        return (pct as f32) / 100.0;
    }
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

fn air_override_zero() -> bool {
    crate::livecfg::get_u64(crate::livecfg::Key::AmbientAirPct) == Some(0)
}

/// How the slow mean of the light around follows the frames
/// (`VICTORY_AMBIENT_SETTLE=<time constant in ms>[,<jump factor>[,<fresh
/// seconds>]]`; unset: `250,3`; `0`: 0.04 of the way a frame, as before).
/// After avatarmanz b4ba4bb + 9576c45 (GPL-3.0-or-later).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn parse_settle(set: &str) -> Option<Settle> {
    let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok());
    let ms = parts.next().flatten().filter(|v| v.is_finite() && *v > 0.0)?;
    let jump = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(3.0);
    let fresh = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0);
    Some(Settle { ms, jump, fresh })
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("VICTORY_AMBIENT_SETTLE").unwrap_or_else(|_| "250,3".to_owned());
        let parsed = parse_settle(&raw)?;
        tracing::info!(
            ms = parsed.ms,
            jump = parsed.jump,
            fresh = parsed.fresh,
            "the stand-in's mean of the light around settles by the clock (VICTORY_AMBIENT_SETTLE)"
        );
        Some(parsed)
    })
}

/// The share of the way the slow mean goes at this frame's keeping
/// ([`Role::Radiance`]; the other passes do not read it).
fn follow(role: Role) -> f32 {
    match settle() {
        Some(settle) if role == Role::Radiance => 1.0 - (-frame_ms(role) / settle.ms).exp(),
        _ => 0.04,
    }
}

/// Milliseconds since the last keeping ([`Role::Radiance`], once a frame);
/// the first, and after a pause of over a second, as a frame of 30.
fn frame_ms(role: Role) -> f32 {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Relaxed));
    }
    static ASKED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if ASKED.swap(now, Relaxed) == now {
        return f32::from_bits(DT.load(Relaxed));
    }
    let last = LAST.swap(now, Relaxed);
    let dt = match now.saturating_sub(last) {
        0 => 1.0,
        dt if last == 0 || dt > 1000 => 33.0,
        dt => dt as f32,
    };
    DT.store(dt.to_bits(), Relaxed);
    dt
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float held;
    float jump; float fresh; float dt; float floor_min;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are.
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but keep the per-texel cap moderate so bright
        // flashes/windows cannot kick off a whiteout feedback loop.
        sum += c / max(1.0, dot(c, LUMA) / 4.0);
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    // Hard luminance cap on the room mean so radiance->ambient->radiance can never
    // saturate into a permanent white screen after outdoor-to-indoor cutscene cuts.
    float now_luma = dot(now, LUMA);
    if (now_luma > 3.0) now *= 3.0 / now_luma;
    bool was_bad = any(isnan(was.rgb)) || any(isinf(was.rgb)) || !(was.a > 0.0);
    // (`jump` > 0: a change of more than that factor either way is
    // followed at once, as a new room is.)
    float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = was_bad || (jump > 0.0 && max(a / b, b / a) > jump);
    // Its fourth part: seconds since the light around last jumped (from
    // 0.001; 0: nothing kept yet).
    float age = !jumped ? was.a + dt : 0.001;
    cells[CELLS] = float4(!was_bad ? lerp(was.rgb, now, jumped ? 1.0 : follow) : now, age);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far = float(at.z) / float(d);
    float3 c = scattered[at];
    // Scrub NaN / +Inf in the 3D volumetric fog grid (otherwise Inf * (cap/Inf) = NaN
    // or unscrubbed NaN explodes bloom/tonemapping into a solid white screen with vignette).
    if (any(isnan(c)) || any(isinf(c)) || air <= 0.0) { scattered[at] = 0; return; }
    float cap = min(air * lerp(dot(cells[CELLS].rgb, LUMA), dot(seen_there, LUMA), far), air * 2.0);
    float has = dot(c, LUMA);
    if (has > cap && has > 1e-9) scattered[at] = c * (cap / has);
}
#endif

#if defined(RAISE) || defined(HOLD)
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
#endif

#ifdef HOLD
// Reflections: no brighter than a part (`held`) of the light around, with NaN/Inf scrub.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    float around = constant > 0.0 ? dot(float3(1.0, 0.98, 0.94), LUMA) * constant
                                  : dot(cells[CELLS].rgb, LUMA) * level;
    float top = max(around * held, 1e-6);
    float3 reflected = unpack(light[at.xy]);
    if (any(isnan(reflected)) || any(isinf(reflected))) { light[at.xy] = 0; return; }
    float has = dot(reflected, LUMA);
    if (has > top && has > 1e-9) light[at.xy] = pack(reflected * (top / has));
}
#endif

#ifdef RAISE
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
    float found_luma = dot(found, LUMA);
    if (found_luma > 3.0) found *= 3.0 / found_luma;
    // Night-only ambient floor: lifts pitch-black unlit regions smoothly with
    // full depth-crease AO (`open`) and cool moonlight tint, while leaving
    // daytime scenes and lit interiors (`found >> floor_min`) completely untouched.
    if (floor_min > 0.0) {
        found = max(found, float3(0.78, 0.86, 1.0) * floor_min * open);
    }
    float3 was = unpack(light[p]);
    if (any(isnan(was)) || any(isinf(was))) was = 0.0;
    // Magenta (green far below red and blue) is what the probes' memory held, not light.
    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    // And the bluer kind of it (blue over 2.5x green and over red): left as
    // a faint violet by the line above. The sky's light keeps green above
    // 0.4x blue, sunsets keep blue low, so neither is touched.
    if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    // For `fresh` seconds after the light around jumped (a new room) the
    // title's leftover counts for no more than the estimate, then up to
    // `most` times it again: its history holds the place before.
    float bound = fresh > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / fresh)) : most;
    float top = min(max(dot(found, LUMA) * bound, 1e-6), 6.0);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    light[p] = pack(max(was, found));
}
#endif
#ifdef SCRUB_F3
RWTexture2D<float3> hdr3 : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void scrub_f3(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    hdr3.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 c = hdr3[at.xy];
    if (any(isnan(c)) || any(isinf(c))) { hdr3[at.xy] = 0; return; }
    c = max(c, 0.0);
    float top = max(c.r, max(c.g, c.b));
    if (most > 0.0 && top > most) c *= most / top;
    hdr3[at.xy] = c;
}
#endif

#ifdef SCRUB_F4
RWTexture2D<float4> hdr4 : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void scrub_f4(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    hdr4.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 c = hdr4[at.xy];
    float3 rgb = (any(isnan(c.rgb)) || any(isinf(c.rgb))) ? 0.0 : max(c.rgb, 0.0);
    float a = (isnan(c.a) || isinf(c.a)) ? 0.0 : c.a;
    float top = max(rgb.r, max(rgb.g, rgb.b));
    if (most > 0.0 && top > most) rgb *= most / top;
    hdr4[at.xy] = float4(rgb, a);
}
#endif

#ifdef SCRUB_F1
RWTexture2D<float> hdr1 : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void scrub_f1(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    hdr1.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float v = hdr1[at.xy];
    if (isnan(v) || isinf(v) || v < 0.0) { hdr1[at.xy] = 0.0; return; }
    if (most > 0.0 && v > most) hdr1[at.xy] = most;
}
#endif
#ifdef CLAMP_EXP
// Automatic scene-aware EV ceiling clamp + relative EV bias on PS_CalculateExposure's
// 1x1 RGBA32F output (`[multiplier = 2^EV, EV, EV, 1.0]`, Belobug #139).
// Reads `points[CELLS]` (bound to `pass.cells[CELLS]` from `ambient::mean()`) to tell
// dark indoor cutscenes/interiors (~0.01-0.30) apart from bright sunlit outdoor open
// world (~1.0-3.0): indoor cutscenes stay at `constant` (-4.0 EV: native exposure
// untouched), while bright outdoor daylight smoothly ramps to `most` (e.g. -12.0 EV).
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void clamp_exp() {
    float4 e = cells[0];
    float ev = e.g;
    bool bad = isnan(ev) || isinf(ev) || isnan(e.r) || isinf(e.r) || !(e.r > 0.0);

    float4 room = points[CELLS];
    bool room_ok = (fresh > 0.5) && !any(isnan(room.rgb)) && !any(isinf(room.rgb)) && (room.a > 0.0);
    float room_luma = room_ok ? dot(room.rgb, LUMA) : 0.0;

    // 0.0 in dark rooms/cutscenes (<= 0.30), 1.0 in bright sunlit open world (>= 1.10).
    float outdoor = saturate((room_luma - 0.30) / 0.80);
    outdoor = outdoor * outdoor * (3.0 - 2.0 * outdoor);

    float eff_most = lerp(constant, most, outdoor);
    float hist = bad ? eff_most : clamp(ev, -14.0, eff_most);
    float render = clamp(hist + level * outdoor, -14.0, eff_most);
    if (bad || hist != ev || render != ev) {
        cells[0] = float4(exp2(render), hist, hist, 1.0);
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    hold: ID3D12PipelineState,
    scrub_f3: ID3D12PipelineState,
    scrub_f4: ID3D12PipelineState,
    scrub_f1: ID3D12PipelineState,
    clamp_exp: ID3D12PipelineState,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    exp_buf: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {part}\n{SOURCE}"), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let hold = pipeline("HOLD", s!("hold"))?;
    let scrub_f3 = pipeline("SCRUB_F3", s!("scrub_f3"))?;
    let scrub_f4 = pipeline("SCRUB_F4", s!("scrub_f4"))?;
    let scrub_f1 = pipeline("SCRUB_F1", s!("scrub_f1"))?;
    let clamp_exp = pipeline("CLAMP_EXP", s!("clamp_exp"))?;
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        hold,
        scrub_f3,
        scrub_f4,
        scrub_f1,
        clamp_exp,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
        exp_buf: made(256)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    use std::sync::atomic::Ordering;
    let Some(pass) = pass() else {
        return false;
    };
    let (level, constant) = match set() {
        Set::Off if role == Role::Air && (air() > 0.0 || air_override_zero()) => (0.0f32, 0.0f32),
        Set::Off => return false,
        Set::Estimate(level) => (level, 0.0f32),
        Set::Constant(level) => (0.0, level),
    };
    if role != Role::Radiance && role != Role::Air && constant == 0.0 && !KEPT.load(Ordering::Relaxed) {
        return false;
    }
    if role == Role::Air && (constant > 0.0 || (air() == 0.0 && !air_override_zero())) {
        return false;
    }
    if role == Role::Reflections && reflect() == 0.0 {
        return false;
    }
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 6 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 16];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.size[0];
    words[7] = views.size[1];
    words[8] = follow(role).to_bits();
    words[9] = 2.0f32.to_bits();
    words[10] = air().to_bits();
    words[11] = reflect().to_bits();
    words[12] = settle().map_or(0.0, |s| s.jump).to_bits();
    words[13] = settle().map_or(0.0, |s| s.fresh).to_bits();
    words[14] = (frame_ms(role) / 1000.0).to_bits();
    words[15] = ambient_floor().to_bits();
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
        if let Some(depth) = views.depth {
            l.SetComputeRootDescriptorTable(1, depth);
        }
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
                LAST_RADIANCE_MS.store(crate::host::now_ms(), Ordering::Relaxed);
            }
            Role::Air => run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2)),
            Role::Reflections => run(&pass.hold, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1),
            Role::Resolve => {
                if constant == 0.0 {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, 20, 45, 1);
                }
                run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
            Role::ScrubHdr => return false,
        }
    }
    true
}

/// Scrubs NaN/Inf/negative values and clamps extreme HDR blowups on a 2D float
/// UAV just written by a deferred/TAA/bloom/luminance compute pass.
pub(crate) fn scrub_2d(
    list: &HostList,
    kind: ScrubKind,
    image: D3D12_GPU_DESCRIPTOR_HANDLE,
    size: [u32; 2],
) -> bool {
    if !scrub_on() || size[0] == 0 || size[1] == 0 {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let mut words = [0u32; 16];
    words[6] = size[0];
    words[7] = size[1];
    words[9] = hdr_cap().to_bits();
    let pso = match kind {
        ScrubKind::Float3 => &pass.scrub_f3,
        ScrubKind::Float4 => &pass.scrub_f4,
        ScrubKind::Float1 => &pass.scrub_f1,
    };
    let l = &list.list;
    // SAFETY: an open list with the view heap bound and `image` already in
    // UNORDERED_ACCESS state from the compute pass that just ran.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(2, image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        l.SetPipelineState(pso);
        l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        uav_barrier(l);
    }
    true
}

static LAST_RADIANCE_MS: AtomicU64 = AtomicU64::new(0);

/// Automatically clamps `PS_CalculateExposure`'s 1x1 `RGBA32F` render target
/// (`[2^EV, EV, EV, 1.0]`) using `ambient::mean()`'s scene radiance (`pass.cells[CELLS]`)
/// so dark indoor cutscenes remain untouched (gentle `-4.0 EV` ceiling) while bright
/// sunlit outdoor scenes smoothly clamp down to `max_ev` (e.g. `-12.0 EV`), with NaN/Inf
/// scrubbing and optional outdoor-weighted relative `bias_ev`.
pub(crate) fn clamp_exposure_1x1(
    list: &HostList,
    target: &ID3D12Resource,
    max_ev: f32,
    bias_ev: f32,
) -> bool {
    let Some(pass) = pass() else {
        return false;
    };
    list.keep(&pass.exp_buf);
    list.keep(&pass.cells);
    let indoor_most = max_ev.max(-4.0);
    let room_fresh = if KEPT.load(Ordering::Relaxed)
        && crate::host::now_ms().saturating_sub(LAST_RADIANCE_MS.load(Ordering::Relaxed)) < 2000
    {
        1.0f32
    } else {
        0.0f32
    };
    let mut words = [0u32; 16];
    words[0] = bias_ev.to_bits(); // level: relative EV bias (scaled by outdoor factor)
    words[1] = indoor_most.to_bits(); // constant: gentle indoor/cutscene EV ceiling (-4.0 EV)
    words[9] = max_ev.to_bits(); // most: outdoor daylight EV ceiling (e.g. -12.0 EV)
    words[13] = room_fresh.to_bits(); // fresh: 1.0 when pass.cells[CELLS] was updated recently
    let tex_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(target.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let buf_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(pass.exp_buf.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT,
                    Width: 1,
                    Height: 1,
                    Depth: 1,
                    RowPitch: 256,
                },
            },
        },
    };
    let barrier = |res: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    let l = &list.list;
    // SAFETY: `target` is a 1x1 RGBA32F RTV currently in RENDER_TARGET state;
    // `pass.exp_buf` is a 256-byte default-heap UAV buffer in COMMON state.
    unsafe {
        let b1 = [
            barrier(target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
            barrier(&pass.exp_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
        ];
        l.ResourceBarrier(&b1);
        l.CopyTextureRegion(&buf_loc, 0, 0, 0, &tex_loc, None);
        let b2 = [
            barrier(&pass.exp_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ];
        l.ResourceBarrier(&b2);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
        l.SetComputeRootUnorderedAccessView(3, pass.exp_buf.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.cells.GetGPUVirtualAddress());
        l.SetPipelineState(&pass.clamp_exp);
        l.Dispatch(1, 1, 1);
        let b3 = [
            barrier(&pass.exp_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            barrier(target, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
        ];
        l.ResourceBarrier(&b3);
        l.CopyTextureRegion(&tex_loc, 0, 0, 0, &buf_loc, None);
        let b4 = [
            barrier(target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
            barrier(&pass.exp_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
        ];
        l.ResourceBarrier(&b4);
        // Drop cloned COM refs stored in ManuallyDrop locations & barriers.
        for mut b in b1.into_iter().chain(b2).chain(b3).chain(b4) {
            let t = &mut *b.Anonymous.Transition;
            std::mem::ManuallyDrop::drop(&mut t.pResource);
            std::mem::ManuallyDrop::drop(&mut b.Anonymous.Transition);
        }
        let mut tex_loc = tex_loc;
        let mut buf_loc = buf_loc;
        std::mem::ManuallyDrop::drop(&mut tex_loc.pResource);
        std::mem::ManuallyDrop::drop(&mut buf_loc.pResource);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
        assert_eq!(parse_settle("0"), None);
        assert_eq!(parse_settle(""), None);
        assert_eq!(
            parse_settle("250,3"),
            Some(Settle { ms: 250.0, jump: 3.0, fresh: 0.0 })
        );
        assert_eq!(
            parse_settle("180, 2.5, 1.5"),
            Some(Settle { ms: 180.0, jump: 2.5, fresh: 1.5 })
        );
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"..CS_UpdateHistory_3c1d.."), Some(Role::Reflections));
        assert_eq!(role(b"..CS_ApplyCombinedDeferred_1e5750b4.."), Some(Role::ScrubHdr));
        assert_eq!(role(b"..CS_TAA2_Resolve_12345678.."), Some(Role::ScrubHdr));
        assert_eq!(role(b"..CS_BloomDownsampleKaris_d9c717d8.."), Some(Role::ScrubHdr));
        assert_eq!(role(b"CS_TemporalResolve"), None);
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }
}
