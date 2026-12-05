//! The title's output size and render scale (`VICTORY_OUTPUT`,
//! `VICTORY_RENDER_SCALE`, `VICTORY_FFX_SCALE`, `VICTORY_UPSCALER`; each off
//! without it): places
//! in the title's code changed at load, each compared byte for byte first
//! and left alone, said so, if it differs (another build of the title).
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//!
//! - **Output size.** Its settings (`settings.xml` in its storage,
//!   `video/resolutionFullscreen`, 3840x2160 as a Series X wrote it; read
//!   into the live settings at +0x204/+0x208, the defaults' 1920x1080 at
//!   +0x5b37a20 overwritten) are applied by +0x22434a0: from +0x224352b it
//!   hands them to +0x2478130, the one writer of the screen size
//!   (+0xa9438cc/+0xa9438d0), and when the height changes calls +0xd8c3a0.
//!   The back buffers (+0x247ad10, by +0x501f4a0 and +0xcc2780) take that
//!   size through the copy +0x5eb24f0 makes (+0x75e6fe0). The display mode
//!   list it matches against is its own (+0x5a38910: 1280x720, 1664x936,
//!   1920x1080, 2560x1440, 3840x2160 at 60 Hz, table +0x615c0c0), not the
//!   DXGI output's, which is why `VICTORY_DISPLAY_MODE` changes nothing.
//!   Here that block becomes: write the size asked for into the settings
//!   (+0x204/+0x208), then the title's own else-path (screen size set,
//!   +0xd8c3a0 if the height changed). Everything that reads the settings
//!   after it (the device parameters +0x1e0fb30, the render size +0x7b4e10)
//!   sees the same size. The back buffers' pool (64 MB on Series X) is
//!   checked to be used up but for 2 MB (+0x247af25, an `int3`); for another
//!   size that check is jumped over.
//! - **Render scale.** The upscaler the title picks (+0x7e93f0: 6, its own,
//!   except on Series S with a flag, 7, AMD FidelityFX) gives the render
//!   size from the output size (+0x7e92f0 → the upscaler's +0x50 method):
//!   its own (+0x7e9440) multiplies by a scale at +0x90 of it, set to 2/3 at
//!   +0x28f1e78 (so 2560x1440 for 4K, 1280x720 for 1080p);
//!   `VICTORY_RENDER_SCALE` replaces that constant (Series X; run res-4 at
//!   1.0). FidelityFX's (+0x28ef680, Series S) multiplies by 1.0 on Series X,
//!   2/3 on Series S; `VICTORY_FFX_SCALE` points its two loads at a constant
//!   in its padding (as pull request #53 did). That one is not safe: at 0.5
//!   on Series S (run res-6) FidelityFX's jitter phase count came back 0 and
//!   the title divided by it (+0x28f03e8) 49 s in.
//! - **Upscaler.** `VICTORY_UPSCALER=<kind>` makes the picker return
//!   `kind` (pull request #53): 6 the title's own, 7 FidelityFX.

use crate::frame_rate::Patched;

/// Sizes the title has a display mode for (its own list, +0x615c0c0).
pub const MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];

/// `VICTORY_OUTPUT=<w>x<h>`: one of [`MODES`]. `None` if unset or not one
/// (said why).
pub fn asked_output() -> Option<(u32, u32)> {
    let spec = std::env::var("VICTORY_OUTPUT").ok()?;
    let size = parse_output(&spec);
    if size.is_none() {
        eprintln!("VIctory: VICTORY_OUTPUT={spec}: expected one of the title's modes: 1920x1080, 2560x1440, 1280x720, 1664x936, 3840x2160");
    }
    size
}

pub fn parse_output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    MODES.contains(&size).then_some(size)
}

/// `VICTORY_RENDER_SCALE=<s>`, 0.5 to 1.0 (0.5: half the output's width and
/// height): the title's own upscaler's scale (Series X; 2/3 without it).
/// Tested at 1.0 (run res-4); below 2/3 the title's largest render size
/// (+0x94, max(2/3, scale)) stays at 2/3. `None` if unset or out of range
/// (said why).
pub fn asked_render_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_RENDER_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_RENDER_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

pub fn parse_render_scale(spec: &str) -> Option<f32> {
    spec.trim().parse::<f32>().ok().filter(|s| (0.5..=1.0).contains(s))
}

/// `VICTORY_FFX_SCALE=<s>`, 0.5 to 1.0: FidelityFX's render scale (Series
/// S). Crashed at 0.5 (run res-6); see the module's notes.
pub fn asked_ffx_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_FFX_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_FFX_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

/// `VICTORY_UPSCALER=<kind>`: 6 (the title's own) or 7 (FidelityFX).
pub fn asked_upscaler() -> Option<u32> {
    let spec = std::env::var("VICTORY_UPSCALER").ok()?;
    let kind = spec.trim().parse::<u32>().ok().filter(|k| matches!(k, 6 | 7));
    if kind.is_none() {
        eprintln!("VIctory: VICTORY_UPSCALER={spec}: expected 6 (the title's own) or 7 (FidelityFX)");
    }
    kind
}

/// `VICTORY_SHADOW_ZCM=0` disables shadow ZCM (`g_UseShadowZCM = 0`), skipping
/// ~119 MiB of depth-UAV twins and using the title's non-ZCM shadow path.
/// Unset or `1` leaves the title's code untouched (default parity).
pub fn asked_shadow_zcm() -> Option<bool> {
    let spec = std::env::var("VICTORY_SHADOW_ZCM").ok()?;
    let value = parse_shadow_zcm(&spec);
    if value.is_none() {
        eprintln!("VIctory: VICTORY_SHADOW_ZCM={spec}: expected 0/off or 1/on");
    }
    value
}

pub fn parse_shadow_zcm(spec: &str) -> Option<bool> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" => Some(false),
        "1" | "on" | "true" => Some(true),
        _ => None,
    }
}

/// `VICTORY_CSM_CASCADES=2|3` lowers the title's CSM max-cascade clamp from
/// its native 4 (leaving the 4-slot atlas intact and letting the title's own
/// cascade skip flags drop far cascades). Unset or `4` leaves the title's
/// code untouched (default parity).
pub fn asked_csm_cascades() -> Option<u8> {
    let spec = std::env::var("VICTORY_CSM_CASCADES").ok()?;
    let count = parse_csm_cascades(&spec);
    if count.is_none() {
        eprintln!("VIctory: VICTORY_CSM_CASCADES={spec}: expected 2, 3, or 4");
    }
    count
}

pub fn parse_csm_cascades(spec: &str) -> Option<u8> {
    spec.trim().parse::<u8>().ok().filter(|n| (2..=4).contains(n))
}

/// Returns `true` when `VICTORY_RT_MODE` enables ray tracing (`sw`, `shadow`, or `hw`).
/// Unset or `off` (default) returns `false` so RT-off runs stay 100% untouched.
pub fn rt_mode_active_env() -> bool {
    std::env::var("VICTORY_RT_MODE")
        .ok()
        .is_some_and(|v| parse_rt_mode_active(&v))
}

pub fn parse_rt_mode_active(spec: &str) -> bool {
    matches!(spec.trim().to_ascii_lowercase().as_str(), "sw" | "shadow" | "hw")
}

/// `VICTORY_RT_TIER=0` forces the title's lowest native RT quality preset (Tier 0:
/// RTGI spp 4->2, indirect light probe cascades 5->3, SR +0x40 24->12 & secondary
/// reflections off, BVH AS pool 250 MiB / dyn buf 1 MiB / build cap 122,880).
/// Strictly opt-in and only applied when `VICTORY_RT_MODE` is active (`sw|shadow|hw`).
pub fn asked_rt_tier() -> Option<u8> {
    let spec = std::env::var("VICTORY_RT_TIER").ok()?;
    let tier = parse_rt_tier(&spec);
    if tier.is_none() {
        eprintln!("VIctory: VICTORY_RT_TIER={spec}: expected 0, 1, or 2");
    }
    tier
}

pub fn parse_rt_tier(spec: &str) -> Option<u8> {
    spec.trim().parse::<u8>().ok().filter(|t| *t <= 2)
}

/// Computes the effective RT quality tier patch to apply to the title image from
/// `(VICTORY_RT_MODE, VICTORY_RT_PRESET, VICTORY_RT_TIER)`:
/// - Strictly `None` when `VICTORY_RT_MODE` is unset or `off` (RT-OFF untouched).
/// - Explicit `VICTORY_RT_TIER=0|1|2` wins in any active RT mode (`sw|shadow|hw`).
/// - Under `VICTORY_RT_MODE=hw` with default `VICTORY_RT_PRESET=rt30` (anything other than `full`),
///   automatically selects Tier 0 (`RTGI spp 4->2`, `5->3` probe cascades, `250 MiB` BVH) for 30+ FPS.
pub fn effective_rt_tier(
    rt_mode: Option<&str>,
    rt_preset: Option<&str>,
    rt_tier: Option<&str>,
) -> Option<u8> {
    let mode = rt_mode.map(str::trim)?;
    if !parse_rt_mode_active(mode) {
        return None;
    }
    if let Some(explicit) = rt_tier.and_then(parse_rt_tier) {
        return Some(explicit);
    }
    if mode.eq_ignore_ascii_case("hw")
        && !rt_preset.is_some_and(|p| p.trim().eq_ignore_ascii_case("full"))
    {
        return Some(0);
    }
    None
}

/// Environment-backed [`effective_rt_tier`].
pub fn effective_rt_tier_env() -> Option<u8> {
    let mode = std::env::var("VICTORY_RT_MODE").ok();
    let preset = std::env::var("VICTORY_RT_PRESET").ok();
    let tier = asked_rt_tier().map(|t| t.to_string());
    effective_rt_tier(mode.as_deref(), preset.as_deref(), tier.as_deref())
}

/// A place to change: its offset in the image and the bytes there
/// (compared first; the replacement is at most as long).
pub struct Site {
    pub at: usize,
    pub what: &'static str,
    pub bytes: &'static [u8],
}

/// The screen size setter, its screen height, and what +0x22434a0 calls when
/// the height changed.
pub const SET_SCREEN_SIZE: usize = 0x2478130;
pub const SCREEN_HEIGHT: usize = 0xa9438d0;
pub const HEIGHT_CHANGED: usize = 0xd8c3a0;

/// +0x22434a0 from +0x224352b to +0x2243568: the settings' size handed to
/// the screen size.
pub const OUTPUT: Site = Site {
    at: 0x224352b,
    what: "settings' output size applied",
    bytes: &[
        0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, // mov ecx, [+0xa9438cc]
        0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+204h]
        0x39, 0xc1, 0x75, 0x0d, // cmp ecx, eax ; jne
        0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+208h]
        0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, // call +0x2478130 ; jmp +0x2243568
        0x8b, 0xbe, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+208h]
        0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, // mov ebp, [+0xa9438d0]
        0x89, 0xc1, 0x89, 0xfa, // mov ecx, eax ; mov edx, edi
        0xe8, 0xd3, 0x4b, 0x23, 0x00, // call +0x2478130
        0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, // cmp ebp, edi ; je ; mov cl, 1
        0xe8, 0x38, 0x8e, 0xb4, 0xfe, // call +0xd8c3a0
    ],
};

/// +0x247ad10, after the back buffers are made in their pool (64 MB on
/// Series X, 82 MB on Series S, from +0x247ad45): `int3` unless less than
/// 2 MB of the pool is left over. Sized for 3840x2160; at 1920x1080 49 MB
/// are left (run res-1 stopped here). With another output size the check
/// becomes a jump over the `int3`; the pool stays as large.
pub const POOL_CHECK: Site = Site {
    at: 0x247af25,
    what: "back buffer pool's left-over check",
    bytes: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc], // cmp rax, 1FFFFFh ; jbe +1 ; int3
};

/// What goes at [`POOL_CHECK`]: `jmp +1` in place of `jbe +1`.
pub fn pool_check_code() -> Vec<u8> {
    let mut c = POOL_CHECK.bytes[..8].to_vec();
    c[6] = 0xeb;
    c
}

/// The title's own upscaler, its method +0x28f1e70: `mov dword [rcx+90h],
/// 2/3` (the scale +0x7e9440 renders at).
pub const OWN_SCALE: Site = Site {
    at: 0x28f1e78,
    what: "the title's own upscaler's render scale",
    bytes: &[0xc7, 0x81, 0x90, 0x00, 0x00, 0x00, 0xab, 0xaa, 0x2a, 0x3f],
};

/// FidelityFX's render size method, +0x28ef680, and its padding: the scale
/// is 1.0 (+0x5fc6ed8) or, on Series S, 2/3 (+0x615d95c), loaded at +0x28
/// and +0x32.
pub const FFX_SCALE: Site = Site {
    at: 0x28ef680,
    what: "FidelityFX's render scale",
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x44, 0x89, 0xcb, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0x49, 0x89,
        0xce, 0xe8, 0xa6, 0x5a, 0x78, 0xfd, 0x0f, 0xb6, 0xc0, 0x41, 0x89, 0x86, 0x90, 0x00, 0x00, 0x00, 0x84, 0xc0, 0x75, 0x0a,
        0xc5, 0xfa, 0x10, 0x05, 0x28, 0x78, 0x6d, 0x03, 0xeb, 0x08, 0xc5, 0xfa, 0x10, 0x05, 0xa2, 0xe2, 0x86, 0x03, 0xc5, 0xf2,
        0x2a, 0x54, 0x24, 0x70, 0xc5, 0xf2, 0x2a, 0xcb, 0xc5, 0xfa, 0x59, 0xc9, 0xc5, 0xfa, 0x2c, 0xc1, 0x89, 0x07, 0xc5, 0xfa,
        0x59, 0xc2, 0xc5, 0xfa, 0x2c, 0xc0, 0x89, 0x06, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3, 0xcc, 0xcc,
        0xcc, 0xcc, 0xcc, 0xcc,
    ],
};

/// The upscaler picker, +0x7e93f0, to its first `ret`.
pub const PICKER: Site = Site {
    at: 0x7e93f0,
    what: "upscaler picker",
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0x6d, 0xf0, 0x3a, 0x07, 0x00, 0x75, 0x09, 0x83, 0x3d, 0x68, 0xf0, 0x3a, 0x07, 0x00,
        0x74, 0x28, 0xe8, 0x35, 0xbd, 0x88, 0xff, 0x8a, 0x0d, 0x5b, 0xf0, 0x3a, 0x07, 0x80, 0xe1, 0x40, 0x80, 0xf9, 0x01, 0xb9,
        0x07, 0x00, 0x00, 0x00, 0x83, 0xd9, 0x00, 0x84, 0xc0, 0xb8, 0x06, 0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1, 0x48, 0x83, 0xc4,
        0x28, 0xc3,
    ],
};

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes at [`OUTPUT`] for `width` x `height` (the same length).
pub fn output_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT.at;
    let mut c = Vec::with_capacity(OUTPUT.bytes.len());
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, at + c.len() + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, at + c.len() + 4));
    let end = OUTPUT.bytes.len();
    c.extend([0x39, 0xfd, 0x74, (end - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, at + c.len() + 4));
    c.extend([0xeb, (end - (c.len() + 2)) as u8]); // jmp end
    c.resize(end, 0xcc);
    c
}

/// What goes at [`OWN_SCALE`] for `scale`.
pub fn own_scale_code(scale: f32) -> Vec<u8> {
    let mut c = OWN_SCALE.bytes[..6].to_vec();
    c.extend(scale.to_le_bytes());
    c
}

/// What goes at [`FFX_SCALE`] for `scale`: both loads read `scale`, written
/// into the padding at +0x64.
pub fn ffx_scale_code(scale: f32) -> Vec<u8> {
    const LOADS: [usize; 2] = [0x28, 0x32];
    const SLOT: usize = 0x64;
    let mut c = FFX_SCALE.bytes.to_vec();
    c[SLOT..SLOT + 4].copy_from_slice(&scale.to_le_bytes());
    for l in LOADS {
        c[l + 4..l + 8].copy_from_slice(&((SLOT - (l + 8)) as i32).to_le_bytes());
    }
    c
}

/// `mov eax, kind ; ret`.
pub fn picker_code(kind: u32) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend(kind.to_le_bytes());
    c.push(0xc3);
    c
}

/// Compares `site`'s bytes in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped.
pub unsafe fn matches(base: usize, size: usize, site: &Site) -> Patched {
    if site.at.checked_add(site.bytes.len()).is_none_or(|end| end > size) {
        return Patched::Failed("outside the image");
    }
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
    if there == site.bytes { Patched::Done } else { Patched::Differs }
}

/// Writes `code` over `site` if its bytes are the expected ones.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn write(base: usize, size: usize, site: &Site, code: &[u8]) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if code.len() > site.bytes.len() {
        return Patched::Failed("replacement longer than the bytes compared");
    }
    // SAFETY: the caller's promise.
    let found = unsafe { matches(base, size, site) };
    if found != Patched::Done {
        return found;
    }
    let at = base + site.at;
    let mut old = 0;
    // SAFETY: inside the image (checked); made writable for this and put
    // back; nothing runs it yet.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    Patched::Done
}

/// A debug assertion left in the title (+0x4dcbc9d, `int3`) between a
/// `jmp` back and a `jmp` to the function's common exit: on PC it fired in
/// play (RX 7600, Windows 10: 0x80000003 at image+0x4dcbc9d, every time) and
/// ended the run. Made a `nop`, it falls through to that exit.
pub const ASSERT_EXIT: Site = Site {
    at: 0x4dcbc97,
    what: "debug assertion (int3) before the common exit",
    bytes: &[0x8b, 0x44, 0x24, 0x2c, 0xeb, 0xe3, 0xcc, 0xeb, 0xea], // mov eax,[rsp+2Ch] ; jmp ; int3 ; jmp exit
};

/// `g_UseShadowZCM` global flag in `game_scarlett_master.exe` 1.0.2.1.
pub const SHADOW_ZCM_FLAG: usize = 0x0849fb80;

/// Sole writer of `g_UseShadowZCM` (`+0x00cbfe81`, `game_scarlett_master.exe`
/// 1.0.2.1): `mov [+0x0849fb80], bpl` where `bpl = 1` (`+0x00cbfe5e`) and
/// `rdi = 0` (`+0x00cbfe5c: xor edi, edi`, immediately stored to `+0x0849fb68`
/// and `+0x0849fb70`). Changing ModRM `0x2d` (`bpl`) to `0x3d` (`dil`) writes
/// `0` to `g_UseShadowZCM`.
pub const SHADOW_ZCM: Site = Site {
    at: 0x00cbfe81,
    what: "shadow ZCM enable (g_UseShadowZCM)",
    bytes: &[
        0x40, 0x88, 0x2d, 0xf8, 0xfc, 0x7d, 0x07, // mov [+0x0849fb80], bpl
        0x48, 0x89, 0x3d, 0xd9, 0xfc, 0x7d, 0x07, // mov [+0x0849fb68], rdi
        0x48, 0x89, 0x3d, 0xda, 0xfc, 0x7d, 0x07, // mov [+0x0849fb70], rdi
    ],
};

/// What goes at [`SHADOW_ZCM`] when `VICTORY_SHADOW_ZCM=0`:
/// `mov byte ptr [rip + 0x077dfcf8], dil` (`dil == 0`).
pub fn shadow_zcm_off_code() -> Vec<u8> {
    let mut c = SHADOW_ZCM.bytes[..7].to_vec();
    c[2] = 0x3d;
    c
}

/// CSM max-cascade count global in `game_scarlett_master.exe` 1.0.2.1.
pub const CSM_MAX_CASCADES: usize = 0x084ddbe0;

/// CSM max-cascade clamp (`+0x0097dc4a`, `game_scarlett_master.exe` 1.0.2.1):
/// `min([+0x084ddbe0], 4)`. Patching both `4` immediates (`+0x0097dc51` and
/// `+0x0097dc57`) lowers the active cascade cap while keeping the 4-slot atlas
/// and native skip flags intact.
pub const CSM_CASCADES: Site = Site {
    at: 0x0097dc4a,
    what: "CSM max cascades clamp",
    bytes: &[
        0x8b, 0x05, 0x90, 0xff, 0xb5, 0x07, // mov eax, [+0x084ddbe0]
        0xb9, 0x04, 0x00, 0x00, 0x00, // mov ecx, 4
        0x83, 0xf8, 0x04, // cmp eax, 4
        0x0f, 0x4c, 0xc8, // cmovl ecx, eax
        0x89, 0x0d, 0x7f, 0xff, 0xb5, 0x07, // mov [+0x084ddbe0], ecx
    ],
};

/// What goes at [`CSM_CASCADES`] for `cascades` in `2..=4`.
pub fn csm_cascades_code(cascades: u8) -> Vec<u8> {
    let mut c = CSM_CASCADES.bytes[..14].to_vec();
    c[7] = cascades;
    c[13] = cascades;
    c
}

/// 4-tier RT Quality Preset Table in `game_scarlett_master.exe` 1.0.2.1 (`.data`, 4 x `0x100` B,
/// file offset `0x06b4c360`; sole direct `.text` reference is `+0x05451e25` inside [`RT_PRESET_GETTER`],
/// which has 9 `call` xrefs: `0x22c90a`, `0xa52dc5`, `0xcd3b69`, `0x1ee7ff9`, `0x1eeaa4a`,
/// `0x358f06e`, `0x3594df4`, `0x359901d`, `0x35990f0`).
///
/// Measured table fields confirming Tier 0 (`0x06b4d760`) is strictly the lowest-cost native preset:
/// - `+0x00` (`u32`, `0x1ee7ff9`): RTGI tile divisor — Tier 0/1/2 = `32` (`0x20`), Tier 3 = `8` (`0x08`)
/// - `+0x04` (`u32`, `0x1ee7ff9`): RTGI spp — Tier 0 = `2`, Tier 1/2 = `4`, Tier 3 = `1` (at 16x tile density)
/// - `+0x10` (`u8`, `0x1ee80c4`): RTGI extra flag — Tier 0 = `0` (`0x00000100`), Tier 1/2/3 = `1` (`0x00000101`)
/// - `+0x20/+0x24/+0x28` (`u32`, `0x1eeaa4a`): SR downscale shifts — Tier 0/1/2 = `1, 1, 1` (half-res), Tier 3 = `0, 0, 0`
/// - `+0x40` (`u32`): SR ray budget — Tier 0 = `12` (`0x0c`), Tier 1/2 = `24` (`0x18`), Tier 3 = `32` (`0x20`)
/// - `+0x50..+0x5c` (`f32[4]`): roughness cutoffs — Tier 0 = `[0.2, 0.3, 0.2, 0.2]`, Tier 1/2/3 = `[0.3, 0.4, 0.3, 0.3]`
/// - `+0xbc..+0xec` (`u8`/`u32`/`f32`, `0x358f06e`/`0x3594df4`/`0xa52dc5`/`0x359901d`/`0x22c90a`/`0x35990f0`):
///   secondary reflection/glass/extra RT pass flags — Tier 0 = all `0` (OFF); Tier 1 = `+0xbc..+0xc1` on, `+0xc2 = 0`;
///   Tier 2/3 = `+0xbc..+0xc2` all on (with `50.0` ranges at `+0xdc..+0xe4`)
/// - `+0xf0`/`+0xf8` (`u32`, `0xcd3b69`): indirect probe grid / cascades — Tier 0 = `16` / `3`, Tier 1/2 = `16` / `5`, Tier 3 = `32` / `5`.
pub const RT_PRESET_TABLE: usize = 0x06b4d760;

/// Clamped RT quality preset getter (`+0x05451e10`, `game_scarlett_master.exe` 1.0.2.1):
/// `return &RT_PRESET_TABLE[clamp(tier, 0, 3)]`.
pub const RT_PRESET_GETTER: Site = Site {
    at: 0x05451e10,
    what: "RT quality preset table getter",
    bytes: &[
        0x83, 0xf9, 0x03, // cmp ecx, 3
        0xb8, 0x03, 0x00, 0x00, 0x00, // mov eax, 3
        0x0f, 0x4c, 0xc1, // cmovl eax, ecx
        0x89, 0xc1, // mov ecx, eax
        0xc1, 0xf9, 0x1f, // sar ecx, 31
        0xc4, 0xe2, 0x70, 0xf2, 0xc8, // andn ecx, ecx, eax
        0x48, 0x8d, 0x05, 0x34, 0xb9, 0x6f, 0x01, // lea rax, [+0x06b4d760]
        0x48, 0xc1, 0xe1, 0x08, // shl rcx, 8
        0x48, 0x01, 0xc8, // add rax, rcx
        0xc3, // ret
    ],
};

/// What goes at [`RT_PRESET_GETTER`] to force `tier` (`0..=2`):
/// `lea rax, [rip + rel32(RT_PRESET_TABLE + tier * 0x100)] ; ret`.
pub fn rt_preset_getter_code(tier: u8) -> Vec<u8> {
    let target = RT_PRESET_TABLE + usize::from(tier.min(2)) * 0x100;
    let mut c = Vec::with_capacity(8);
    c.extend([0x48, 0x8d, 0x05]);
    c.extend(rel(target, RT_PRESET_GETTER.at + 7));
    c.push(0xc3);
    c
}

/// BVH AS pool / dynamic buffer / build cap tier selector (`+0x0325e740`,
/// `game_scarlett_master.exe` 1.0.2.1). Falling through the two branches enters
/// the Tier 0 path (`+0x0325e74d`: build cap `0x1e000` = `122880`, dyn buf `1 MiB`,
/// AS pool `250 MiB`); `ecx` is dead in the Tier 0 block and shared epilogue (`+0x0325e80f`).
pub const RT_BVH_TIER: Site = Site {
    at: 0x0325e740,
    what: "RT BVH tier budget selector",
    bytes: &[
        0x48, 0x83, 0xec, 0x28, // sub rsp, 28h
        0x83, 0xf9, 0x03, // cmp ecx, 3
        0x74, 0x3e, // je +0x3e (tier 3)
        0x85, 0xc9, // test ecx, ecx
        0x75, 0x7c, // jne +0x7c (tiers 1..2)
        0xb8, 0x00, 0xe0, 0x01, 0x00, // mov eax, 0x1e000 (122880, tier 0)
    ],
};

/// What goes at [`RT_BVH_TIER`] when `VICTORY_RT_TIER=0`: keeps `sub rsp, 28h`,
/// zeroes `ecx`, and NOPs the tier 3 / non-zero jumps to enter Tier 0 directly.
pub fn rt_bvh_tier0_code() -> Vec<u8> {
    vec![
        0x48, 0x83, 0xec, 0x28, // sub rsp, 28h
        0x31, 0xc9, // xor ecx, ecx
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // nop x7 -> fall into Tier 0
    ]
}

/// Patches applied unconditionally on every run regardless of FSR/FG mode:
/// known title assertions plus opt-in pass-reduction switches
/// (`VICTORY_SHADOW_ZCM`, `VICTORY_CSM_CASCADES`; each off by default).
///
/// # Safety
/// As [`apply_asked`].
#[cfg(windows)]
pub unsafe fn apply_always(base: usize, size: usize) {
    let mut code = ASSERT_EXIT.bytes.to_vec();
    code[6] = 0x90;
    // SAFETY: the caller's promise.
    let done = unsafe { write(base, size, &ASSERT_EXIT, &code) };
    tracing::info!(site = "0x4dcbc9d", ?done, "title assertion made a nop");

    let mut knobs: Vec<(&Site, Vec<u8>, String)> = Vec::new();
    if asked_shadow_zcm() == Some(false) {
        knobs.push((&SHADOW_ZCM, shadow_zcm_off_code(), "0 (off)".into()));
    }
    if let Some(cascades) = asked_csm_cascades()
        && cascades < 4
    {
        knobs.push((&CSM_CASCADES, csm_cascades_code(cascades), format!("{cascades}")));
    }
    if let Some(tier) = effective_rt_tier_env() {
        let label = if tier == 0 {
            "tier 0 (RT-30)".to_owned()
        } else {
            format!("tier {tier}")
        };
        knobs.push((&RT_PRESET_GETTER, rt_preset_getter_code(tier), label));
        if tier == 0 {
            knobs.push((&RT_BVH_TIER, rt_bvh_tier0_code(), "tier 0 (250 MiB BVH)".into()));
        }
    }
    for (site, patch, value) in knobs {
        // SAFETY: the caller's promise.
        let done = unsafe { write(base, size, site, &patch) };
        let offset = format!("{:#x}", site.at);
        match done {
            Patched::Done => tracing::info!(site = %offset, what = site.what, value, "knob: patched"),
            Patched::Differs => tracing::warn!(
                site = %offset,
                what = site.what,
                "knob: not patched, the title's bytes there are not the ones expected (another build?)"
            ),
            Patched::Failed(why) => tracing::warn!(site = %offset, what = site.what, why, "knob: not patched"),
        }
        println!("knob: {} ({value}) at title+{offset}: {done:?}", site.what);
    }
}

/// Applies what the switches ask for; a line each in the log and on
/// standard output.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    let mut asked: Vec<(&Site, Vec<u8>, String)> = Vec::new();
    if let Some((w, h)) = asked_output() {
        asked.push((&OUTPUT, output_code(w, h), format!("{w}x{h}")));
        if (w, h) != (3840, 2160) {
            asked.push((&POOL_CHECK, pool_check_code(), format!("{w}x{h}")));
        }
    }
    if let Some(s) = asked_render_scale() {
        asked.push((&OWN_SCALE, own_scale_code(s), format!("{s}")));
    }
    if let Some(s) = asked_ffx_scale() {
        asked.push((&FFX_SCALE, ffx_scale_code(s), format!("{s}")));
    }
    if let Some(kind) = asked_upscaler() {
        asked.push((&PICKER, picker_code(kind), format!("returns {kind}")));
    }
    for (site, code, value) in asked {
        // SAFETY: the caller's promise.
        let done = unsafe { write(base, size, site, &code) };
        let offset = format!("{:#x}", site.at);
        match done {
            Patched::Done => tracing::info!(site = %offset, what = site.what, value, "resolution: patched"),
            Patched::Differs => tracing::warn!(site = %offset, what = site.what, "resolution: not patched, the title's bytes there are not the ones expected (another build?)"),
            Patched::Failed(why) => tracing::warn!(site = %offset, what = site.what, why, "resolution: not patched"),
        }
        println!("resolution: {} ({value}) at title+{offset}: {done:?}", site.what);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_parse() {
        assert_eq!(parse_output("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_output(" 2560X1440 "), Some((2560, 1440)));
        assert_eq!(parse_output("1600x900"), None);
        assert_eq!(parse_output("1080p"), None);
        assert_eq!(parse_render_scale("0.67"), Some(0.67));
        assert_eq!(parse_render_scale("0.5"), Some(0.5));
        assert_eq!(parse_render_scale("1"), Some(1.0));
        assert_eq!(parse_render_scale("0.4"), None);
        assert_eq!(parse_render_scale("1.5"), None);
    }

    /// The calls and loads in the bytes compared are the ones the
    /// replacement keeps.
    #[test]
    fn the_output_block_is_the_titles() {
        let b = OUTPUT.bytes;
        assert_eq!(b.len(), 61);
        let target = |op_end: usize| (OUTPUT.at + op_end) as i64 + i64::from(i32::from_le_bytes(b[op_end - 4..op_end].try_into().unwrap()));
        assert_eq!(target(27), SET_SCREEN_SIZE as i64);
        assert_eq!(target(50), SET_SCREEN_SIZE as i64);
        assert_eq!(target(61), HEIGHT_CHANGED as i64);
        assert_eq!(target(41), SCREEN_HEIGHT as i64);
        assert_eq!(target(6), (SCREEN_HEIGHT - 4) as i64, "the width before it");
        // jne to the else path at 29; jmp +0x20 and je +7 both land at the end.
        assert_eq!((b[14], 16 + b[15] as usize), (0x75, 29));
        assert_eq!((b[27], 29 + b[28] as usize), (0xeb, 61));
        assert_eq!((b[52], 54 + b[53] as usize), (0x74, 61));
    }

    #[test]
    fn the_output_code_keeps_the_titles_else_path() {
        let c = output_code(1920, 1080);
        assert_eq!(c.len(), OUTPUT.bytes.len());
        assert_eq!(c[0], 0xb8);
        assert_eq!(c[1..5], 1920u32.to_le_bytes());
        assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
        assert_eq!(c[12..16], 1080u32.to_le_bytes());
        assert_eq!(c[16..22], [0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]);
        let target = |op_end: usize| (OUTPUT.at + op_end) as i64 + i64::from(i32::from_le_bytes(c[op_end - 4..op_end].try_into().unwrap()));
        assert_eq!(c[22..24], [0x8b, 0x2d]);
        assert_eq!(target(28), SCREEN_HEIGHT as i64);
        assert_eq!(c[32], 0xe8);
        assert_eq!(target(37), SET_SCREEN_SIZE as i64);
        assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
        assert_eq!(c[43], 0xe8);
        assert_eq!(target(48), HEIGHT_CHANGED as i64);
        assert_eq!(c[48], 0xeb);
        assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
        assert!(c[50..].iter().all(|&x| x == 0xcc));
    }

    #[test]
    fn the_scale_codes() {
        let own = own_scale_code(0.5);
        assert_eq!(own[..6], OWN_SCALE.bytes[..6]);
        assert_eq!(own[6..], 0.5f32.to_le_bytes());
        assert_eq!(OWN_SCALE.bytes[6..], (2.0f32 / 3.0).to_le_bytes());
        let ffx = ffx_scale_code(0.75);
        assert_eq!(ffx.len(), FFX_SCALE.bytes.len());
        assert_eq!(ffx[0x64..0x68], 0.75f32.to_le_bytes());
        for at in [0x28, 0x32] {
            assert_eq!(ffx[at..at + 4], [0xc5, 0xfa, 0x10, 0x05], "vmovss xmm0, [rip+d]");
            let disp = i32::from_le_bytes(ffx[at + 4..at + 8].try_into().unwrap());
            assert_eq!(at as i32 + 8 + disp, 0x64);
        }
        // Only the two displacements and the padding change.
        let changed: Vec<usize> = (0..ffx.len()).filter(|&i| ffx[i] != FFX_SCALE.bytes[i]).collect();
        assert!(changed.iter().all(|&i| (0x2c..0x30).contains(&i) || (0x36..0x3a).contains(&i) || (0x64..0x68).contains(&i)));
        assert_eq!(picker_code(7), [0xb8, 7, 0, 0, 0, 0xc3]);
        assert_eq!(pool_check_code(), [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01]);
    }

    #[cfg(windows)]
    #[test]
    fn a_site_is_written_only_over_its_bytes() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualFree};
        // SAFETY: fresh memory of our own, read-only to code as the image's is.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, 0x40) as *mut u8;
            assert!(!place.is_null());
            let site = Site { at: 0x100, what: "test", bytes: OWN_SCALE.bytes };
            std::ptr::copy_nonoverlapping(site.bytes.as_ptr(), place.add(0x100), site.bytes.len());
            let mut old = 0;
            windows_sys::Win32::System::Memory::VirtualProtect(place.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old);
            assert_eq!(write(place as usize, 0x1000, &site, &own_scale_code(0.5)), Patched::Done);
            assert_eq!(std::slice::from_raw_parts(place.add(0x106), 4), 0.5f32.to_le_bytes());
            // Already changed: its bytes differ now, nothing is written again.
            assert_eq!(write(place as usize, 0x1000, &site, &own_scale_code(0.75)), Patched::Differs);
            assert_eq!(std::slice::from_raw_parts(place.add(0x106), 4), 0.5f32.to_le_bytes());
            let far = Site { at: 0xffa, what: "test", bytes: OWN_SCALE.bytes };
            assert!(matches!(write(place as usize, 0x1000, &far, &own_scale_code(0.5)), Patched::Failed(_)));
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn shadow_zcm_and_csm_switches_parse() {
        assert_eq!(parse_shadow_zcm("0"), Some(false));
        assert_eq!(parse_shadow_zcm(" off "), Some(false));
        assert_eq!(parse_shadow_zcm("FALSE"), Some(false));
        assert_eq!(parse_shadow_zcm("1"), Some(true));
        assert_eq!(parse_shadow_zcm("on"), Some(true));
        assert_eq!(parse_shadow_zcm("true"), Some(true));
        assert_eq!(parse_shadow_zcm("2"), None);
        assert_eq!(parse_shadow_zcm(""), None);
        assert_eq!(parse_shadow_zcm("maybe"), None);

        assert_eq!(parse_csm_cascades("2"), Some(2));
        assert_eq!(parse_csm_cascades(" 3 "), Some(3));
        assert_eq!(parse_csm_cascades("4"), Some(4));
        assert_eq!(parse_csm_cascades("1"), None);
        assert_eq!(parse_csm_cascades("0"), None);
        assert_eq!(parse_csm_cascades("5"), None);
        assert_eq!(parse_csm_cascades("three"), None);
    }

    #[test]
    fn shadow_zcm_and_csm_sites_match_target_layout() {
        // SHADOW_ZCM: mov [+0x0849fb80], bpl -> mov [+0x0849fb80], dil
        let zcm_disp = i32::from_le_bytes(SHADOW_ZCM.bytes[3..7].try_into().unwrap());
        assert_eq!((SHADOW_ZCM.at + 7) as i64 + i64::from(zcm_disp), SHADOW_ZCM_FLAG as i64);
        let zcm_off = shadow_zcm_off_code();
        assert_eq!(zcm_off, [0x40, 0x88, 0x3d, 0xf8, 0xfc, 0x7d, 0x07]);
        let zcm_changed: Vec<usize> = (0..zcm_off.len()).filter(|&i| zcm_off[i] != SHADOW_ZCM.bytes[i]).collect();
        assert_eq!(zcm_changed, [2]);

        // CSM_CASCADES: load and store both target +0x084ddbe0; only +7 and +13 change.
        let load_disp = i32::from_le_bytes(CSM_CASCADES.bytes[2..6].try_into().unwrap());
        assert_eq!((CSM_CASCADES.at + 6) as i64 + i64::from(load_disp), CSM_MAX_CASCADES as i64);
        let store_disp = i32::from_le_bytes(CSM_CASCADES.bytes[19..23].try_into().unwrap());
        assert_eq!((CSM_CASCADES.at + 23) as i64 + i64::from(store_disp), CSM_MAX_CASCADES as i64);
        let csm3 = csm_cascades_code(3);
        assert_eq!(csm3.len(), 14);
        assert_eq!(csm3[7], 3);
        assert_eq!(csm3[13], 3);
        let csm_changed: Vec<usize> = (0..csm3.len()).filter(|&i| csm3[i] != CSM_CASCADES.bytes[i]).collect();
        assert_eq!(csm_changed, [7, 13]);
    }

    #[cfg(windows)]
    #[test]
    fn shadow_zcm_and_csm_patch_and_mismatch_safely() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect,
        };
        // SAFETY: fresh private memory of our own, read-only to code like a mapped PE image.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!place.is_null());
            let zcm_site = Site { at: 0x100, what: SHADOW_ZCM.what, bytes: SHADOW_ZCM.bytes };
            let csm_site = Site { at: 0x200, what: CSM_CASCADES.what, bytes: CSM_CASCADES.bytes };
            let bad_site = Site { at: 0x300, what: SHADOW_ZCM.what, bytes: SHADOW_ZCM.bytes };
            std::ptr::copy_nonoverlapping(zcm_site.bytes.as_ptr(), place.add(0x100), zcm_site.bytes.len());
            std::ptr::copy_nonoverlapping(csm_site.bytes.as_ptr(), place.add(0x200), csm_site.bytes.len());
            let mut corrupted = SHADOW_ZCM.bytes.to_vec();
            corrupted[0] ^= 0xff;
            std::ptr::copy_nonoverlapping(corrupted.as_ptr(), place.add(0x300), corrupted.len());
            let mut old = 0;
            VirtualProtect(place.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old);

            assert_eq!(write(place as usize, 0x1000, &zcm_site, &shadow_zcm_off_code()), Patched::Done);
            assert_eq!(std::slice::from_raw_parts(place.add(0x100), 7), shadow_zcm_off_code().as_slice());
            assert_eq!(std::slice::from_raw_parts(place.add(0x107), 14), &SHADOW_ZCM.bytes[7..]);
            assert_eq!(write(place as usize, 0x1000, &zcm_site, &shadow_zcm_off_code()), Patched::Differs);

            assert_eq!(write(place as usize, 0x1000, &csm_site, &csm_cascades_code(3)), Patched::Done);
            assert_eq!(std::slice::from_raw_parts(place.add(0x200), 14), csm_cascades_code(3).as_slice());
            assert_eq!(std::slice::from_raw_parts(place.add(0x20e), 9), &CSM_CASCADES.bytes[14..]);

            // Byte mismatch leaves memory completely untouched without crashing.
            assert_eq!(write(place as usize, 0x1000, &bad_site, &shadow_zcm_off_code()), Patched::Differs);
            assert_eq!(std::slice::from_raw_parts(place.add(0x300), corrupted.len()), corrupted.as_slice());
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn rt_tier_knob_parses_and_matches_target_layout() {
        assert_eq!(parse_rt_tier("0"), Some(0));
        assert_eq!(parse_rt_tier(" 1 "), Some(1));
        assert_eq!(parse_rt_tier("2"), Some(2));
        assert_eq!(parse_rt_tier("3"), None);
        assert_eq!(parse_rt_tier(""), None);
        assert!(parse_rt_mode_active("hw"));
        assert!(parse_rt_mode_active("SW"));
        assert!(parse_rt_mode_active("shadow"));
        assert!(!parse_rt_mode_active("off"));
        assert!(!parse_rt_mode_active(""));

        // Verify original RT_PRESET_GETTER lea rax, [+0x06b4d760] RIP displacement.
        let orig_disp = i32::from_le_bytes(RT_PRESET_GETTER.bytes[24..28].try_into().unwrap());
        assert_eq!((RT_PRESET_GETTER.at + 28) as i64 + i64::from(orig_disp), RT_PRESET_TABLE as i64);

        // Verify Tier 0 replacement: lea rax, [+0x06b4d760] ; ret.
        let getter0 = rt_preset_getter_code(0);
        assert_eq!(getter0.len(), 8);
        assert_eq!(&getter0[..3], &[0x48, 0x8d, 0x05]);
        let new_disp = i32::from_le_bytes(getter0[3..7].try_into().unwrap());
        assert_eq!((RT_PRESET_GETTER.at + 7) as i64 + i64::from(new_disp), RT_PRESET_TABLE as i64);
        assert_eq!(getter0[7], 0xc3);

        // Verify Tier 0 BVH budget patch falls straight into mov eax, 0x1e000 at +13.
        let bvh0 = rt_bvh_tier0_code();
        assert_eq!(bvh0.len(), 13);
        assert_eq!(&bvh0[..4], &RT_BVH_TIER.bytes[..4]);
        assert_eq!(&bvh0[4..6], &[0x31, 0xc9]);
        assert!(bvh0[6..].iter().all(|&b| b == 0x90));

        // Verify effective_rt_tier: strictly None in RT-OFF, auto Tier 0 for hw+rt30, respects overrides.
        assert_eq!(effective_rt_tier(None, None, None), None);
        assert_eq!(effective_rt_tier(Some("off"), None, Some("0")), None);
        assert_eq!(effective_rt_tier(Some("hw"), None, None), Some(0));
        assert_eq!(effective_rt_tier(Some("hw"), Some("rt30"), None), Some(0));
        assert_eq!(effective_rt_tier(Some("hw"), Some("full"), None), None);
        assert_eq!(effective_rt_tier(Some("hw"), Some("rt30"), Some("1")), Some(1));
        assert_eq!(effective_rt_tier(Some("hw"), Some("full"), Some("0")), Some(0));
        assert_eq!(effective_rt_tier(Some("sw"), None, None), None);
        assert_eq!(effective_rt_tier(Some("sw"), None, Some("0")), Some(0));
    }

    #[cfg(windows)]
    #[test]
    fn rt_tier_sites_patch_and_mismatch_safely() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect,
        };
        // SAFETY: private mapped scratch page, protected RX like a PE .text section.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!place.is_null());
            let getter_site = Site { at: 0x100, what: RT_PRESET_GETTER.what, bytes: RT_PRESET_GETTER.bytes };
            let bvh_site = Site { at: 0x200, what: RT_BVH_TIER.what, bytes: RT_BVH_TIER.bytes };
            std::ptr::copy_nonoverlapping(getter_site.bytes.as_ptr(), place.add(0x100), getter_site.bytes.len());
            std::ptr::copy_nonoverlapping(bvh_site.bytes.as_ptr(), place.add(0x200), bvh_site.bytes.len());
            let mut old = 0;
            VirtualProtect(place.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old);

            let g0 = rt_preset_getter_code(0);
            let b0 = rt_bvh_tier0_code();
            assert_eq!(write(place as usize, 0x1000, &getter_site, &g0), Patched::Done);
            assert_eq!(std::slice::from_raw_parts(place.add(0x100), g0.len()), g0.as_slice());
            assert_eq!(write(place as usize, 0x1000, &getter_site, &g0), Patched::Differs);

            assert_eq!(write(place as usize, 0x1000, &bvh_site, &b0), Patched::Done);
            assert_eq!(std::slice::from_raw_parts(place.add(0x200), b0.len()), b0.as_slice());
            assert_eq!(std::slice::from_raw_parts(place.add(0x20d), 5), &RT_BVH_TIER.bytes[13..18]);
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }
}
