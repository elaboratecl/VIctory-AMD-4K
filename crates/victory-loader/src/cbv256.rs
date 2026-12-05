//! Opt-in runtime 256-byte CBV ring alignment patch (`VICTORY_NATIVE_CBV_256=1`,
//! off by default so `VICTORY_PORT_CBV=1` / `MADE=0` stays completely untouched).
//!
//! What the title does (`game_scarlett_master.exe` v1.0.2.1, verified image RVAs):
//!
//! - Both graphics (`0x04d9f400`) and compute (`0x04e32440`) transient frame rings
//!   converge on one 69-byte downward bump allocator (`0x04d9d9a0`):
//!   `rax = ring_base + (((cur_top - ring_base) - size) & ~(r8d - 1))`.
//!   Because `ring_base` (`0x0b10000`) and every slab end are 64 KiB-aligned,
//!   raising `r8d` from `0x10` (16 B) to `0x100` (256 B) guarantees both
//!   `rax % 256 == 0` and `rax + align_up_256(size) <= slab_end` with zero
//!   slab overrun (even with the `0x18`-byte top fence trailer).
//! - All 6 ring CBV writers load `r8d = 0x10` immediately before calling
//!   `0x04d9f3e0` (graphics) or `0x04e32420` (compute), while descriptor tables
//!   (`0x02484aa0`/`0x0248ca60`) and command chunks (`0x00188430`/`0x02474a90`)
//!   call `0x04d9f400`/`0x04e32440` directly and remain 16 B-aligned.
//! - Persistent `grcBuffer` constant buffers (`0x0006dc20`, thunk `0x04ec54f0`)
//!   allocate from `XMem` streaming GPU memory (`0x500000000..0x900000000`) via
//!   `0x02474690` with `r9d = 0x10` (rounded to 64 B granule, e.g. `0x735eaf7c0`)
//!   before calling `CreateConstantBufferView` (`0x0006de03`). Raising `r9d`
//!   at `0x0006dcd1` from `0x10` to `0x100` (which `0x02474690` passes straight
//!   through to `sysMemAllocator::Allocate`) eliminates persistent non-256B CBVs.
//! - The 2 virtual `AllocRing` thunks (`0x02490da0 -> 0x04d9f3e0` and
//!   `0x02492130 -> 0x04e32420`) feed indirect ring callers; clamping
//!   `r8d = max(r8d, 0x100)` via a small near stub covers those callers too.
//!
//! Every site's full expected byte sequence is compared before any byte is
//! written; a site whose bytes differ (another build) is left untouched and
//! logged as [`Patched::Differs`].

/// Environment switch enabling the 256-byte CBV ring patch (default OFF).
pub const ENV: &str = "VICTORY_NATIVE_CBV_256";

/// Parses an optional `VICTORY_NATIVE_CBV_256` value (`Some("1")` -> `true`,
/// everything else including `None` / `Some("0")` -> `false`).
#[inline]
pub fn parse_enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Whether `VICTORY_NATIVE_CBV_256=1` is explicitly enabled in the environment
/// (strictly `false` by default).
#[inline]
pub fn enabled() -> bool {
    std::env::var_os(ENV).is_some_and(|v| v == "1")
}

/// A `mov r8d/r9d, 0x10` (`41 b8/b9 10 00 00 00`) CBV alignment site to patch to
/// `0x100` (`41 b8/b9 00 01 00 00`) by rewriting 2 immediate bytes.
pub struct ImmSite {
    pub name: &'static str,
    pub at: usize,
    pub imm_offset: usize,
    pub bytes: &'static [u8],
}

/// Replacement immediate low-16-bit bytes (`0x0010` -> `0x0100` = 256).
pub const PATCH_IMM_256: [u8; 2] = [0x00, 0x01];

/// Verified 7× 2B CBV alignment sites in `game_scarlett_master.exe` 1.0.2.1
/// (6 transient ring CBV writers calling `0x04d9f3e0` / `0x04e32420` plus the
/// persistent `grcBuffer::Init` CBV allocator calling `0x02474690`).
pub const RING_SITES: [ImmSite; 7] = [
    // +0x04d9f510 (Gfx ring 1): mov r8d, 0x10 ; mov rcx, r12 ; mov edx, ebx ; call 0x04d9f3e0
    ImmSite {
        name: "gfx_ring_04d9f510",
        at: 0x04d9_f530,
        imm_offset: 2,
        bytes: &[
            0x41, 0xb8, 0x10, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xe1, 0x89, 0xda, 0xe8, 0xa0, 0xfe,
            0xff, 0xff,
        ],
    },
    // +0x000378c0 (Gfx ring 2): mov r8d, 0x10 ; mov edx, esi ; call 0x04d9f3e0
    ImmSite {
        name: "gfx_ring_000378c0",
        at: 0x0003_78dd,
        imm_offset: 2,
        bytes: &[
            0x41, 0xb8, 0x10, 0x00, 0x00, 0x00, 0x89, 0xf2, 0xe8, 0xf6, 0x7a, 0xd6, 0x04,
        ],
    },
    // +0x0248d6d0 (Gfx ring 3): mov r8d, 0x10 ; mov edx, edi ; call 0x04d9f3e0
    ImmSite {
        name: "gfx_ring_0248d6d0",
        at: 0x0248_d6ed,
        imm_offset: 2,
        bytes: &[
            0x41, 0xb8, 0x10, 0x00, 0x00, 0x00, 0x89, 0xfa, 0xe8, 0xe6, 0x1c, 0x91, 0x02,
        ],
    },
    // +0x04eeccb0 (Cmp ring 1): mov r8d, 0x10 ; mov rcx, r12 ; mov edx, esi ; call 0x04e32420
    ImmSite {
        name: "cmp_ring_04eeccb0",
        at: 0x04ee_ccd0,
        imm_offset: 2,
        bytes: &[
            0x41, 0xb8, 0x10, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xe1, 0x89, 0xf2, 0xe8, 0x40, 0x57,
            0xf4, 0xff,
        ],
    },
    // +0x0004c100 (Cmp ring 2): mov r8d, 0x10 ; mov edx, esi ; call 0x04e32420
    ImmSite {
        name: "cmp_ring_0004c100",
        at: 0x0004_c11d,
        imm_offset: 2,
        bytes: &[
            0x41, 0xb8, 0x10, 0x00, 0x00, 0x00, 0x89, 0xf2, 0xe8, 0xf6, 0x62, 0xde, 0x04,
        ],
    },
    // +0x0248d780 (Cmp ring 3): mov r8d, 0x10 ; mov edx, edi ; call 0x04e32420
    ImmSite {
        name: "cmp_ring_0248d780",
        at: 0x0248_d79d,
        imm_offset: 2,
        bytes: &[
            0x41, 0xb8, 0x10, 0x00, 0x00, 0x00, 0x89, 0xfa, 0xe8, 0x76, 0x4c, 0x9a, 0x02,
        ],
    },
    // +0x0006dc20 (`grcBuffer::Init` persistent GPU buffer / CBV alloc):
    // mov r9d, 0x10 ; mov edx, ecx ; shr cl, 3 ; and dl, 3 ; and cl, 3 ; call 0x02474690
    ImmSite {
        name: "persistent_cbv_0006dc20",
        at: 0x0006_dcd1,
        imm_offset: 2,
        bytes: &[
            0x41, 0xb9, 0x10, 0x00, 0x00, 0x00, 0x89, 0xca, 0xc0, 0xe9, 0x03, 0x80, 0xe2, 0x03,
            0x80, 0xe1, 0x03, 0xe8, 0xa9, 0x69, 0x40, 0x02,
        ],
    },
];

/// A virtual `AllocRing` thunk (`mov rcx, [rcx+8] ; jmp target`) redirected to
/// a tiny near stub that clamps `r8d = max(r8d, 0x100)` before jumping to `target`.
pub struct ThunkSite {
    pub name: &'static str,
    pub at: usize,
    pub target: usize,
    pub bytes: &'static [u8],
}

/// Verified 2 virtual `AllocRing` thunks in `game_scarlett_master.exe` 1.0.2.1.
pub const THUNK_SITES: [ThunkSite; 2] = [
    // +0x02490da0: mov rcx, [rcx+8] ; jmp 0x04d9f3e0 ; 7x int3
    ThunkSite {
        name: "alloc_ring_gfx_thunk",
        at: 0x0249_0da0,
        target: 0x04d9_f3e0,
        bytes: &[
            0x48, 0x8b, 0x49, 0x08, 0xe9, 0x37, 0xe6, 0x90, 0x02, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
            0xcc, 0xcc,
        ],
    },
    // +0x02492130: mov rcx, [rcx+8] ; jmp 0x04e32420 ; 7x int3
    ThunkSite {
        name: "alloc_ring_cmp_thunk",
        at: 0x0249_2130,
        target: 0x04e3_2420,
        bytes: &[
            0x48, 0x8b, 0x49, 0x08, 0xe9, 0xe7, 0x02, 0x9a, 0x02, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
            0xcc, 0xcc,
        ],
    },
];

/// Outcome for one patch site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Bytes at the site do not match the expected build pattern: left untouched.
    Differs,
    Failed(&'static str),
}

/// Summary of [`apply`] / [`apply_asked`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyReport {
    pub ring_results: Vec<Patched>,
    pub thunk_results: Vec<Patched>,
}

impl ApplyReport {
    pub fn ring_patched(&self) -> usize {
        self.ring_results.iter().filter(|&&r| r == Patched::Done).count()
    }

    pub fn thunk_patched(&self) -> usize {
        self.thunk_results.iter().filter(|&&r| r == Patched::Done).count()
    }
}

/// Builds the 24-byte x86-64 clamp stub for a virtual `AllocRing` thunk:
/// ```text
/// cmp r8d, 0x100       ; 41 81 f8 00 01 00 00  (7 bytes)
/// jae +6               ; 73 06                 (2 bytes)
/// mov r8d, 0x100       ; 41 b8 00 01 00 00     (6 bytes)
/// mov rcx, [rcx+8]     ; 48 8b 49 08           (4 bytes)
/// jmp target           ; e9 <rel32>            (5 bytes)
/// ```
/// Preserves all GPRs other than clamping `r8d` and adjusting `rcx` as the
/// original thunk did; returns `None` if `target_addr` is out of ±2 GiB range
/// of `stub_addr + 24`.
pub fn thunk_clamp_stub(stub_addr: usize, target_addr: usize) -> Option<[u8; 24]> {
    let jmp_from = stub_addr.checked_add(19)?;
    let next_ip = jmp_from.checked_add(5)?;
    let delta = (target_addr as i128) - (next_ip as i128);
    let rel = i32::try_from(delta).ok()?.to_le_bytes();
    Some([
        0x41, 0x81, 0xf8, 0x00, 0x01, 0x00, 0x00, // cmp r8d, 0x100
        0x73, 0x06, // jae +6
        0x41, 0xb8, 0x00, 0x01, 0x00, 0x00, // mov r8d, 0x100
        0x48, 0x8b, 0x49, 0x08, // mov rcx, [rcx+8]
        0xe9, rel[0], rel[1], rel[2], rel[3], // jmp target
    ])
}

/// Pure portable helper applying `ImmSite` 2-byte patches into an image byte
/// slice (verifying every expected byte before writing).
pub fn apply_ring_sites_in_slice(image: &mut [u8], sites: &[ImmSite]) -> Vec<Patched> {
    sites
        .iter()
        .map(|site| {
            let Some(end) = site.at.checked_add(site.bytes.len()) else {
                return Patched::Failed("outside the image");
            };
            if end > image.len() || site.imm_offset + PATCH_IMM_256.len() > site.bytes.len() {
                return Patched::Failed("outside the image");
            }
            if &image[site.at..end] != site.bytes {
                return Patched::Differs;
            }
            let patch_at = site.at + site.imm_offset;
            image[patch_at..patch_at + PATCH_IMM_256.len()].copy_from_slice(&PATCH_IMM_256);
            Patched::Done
        })
        .collect()
}

/// Applies the 6× 2B ring CBV alignment patches and 2× `AllocRing` thunk clamps
/// to a mapped title image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread executes its code yet.
#[cfg(windows)]
pub unsafe fn apply(
    base: usize,
    size: usize,
    ring_sites: &[ImmSite],
    thunk_sites: &[ThunkSite],
) -> ApplyReport {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let ring_results: Vec<Patched> = ring_sites
        .iter()
        .map(|site| {
            let done = (|| {
                let Some(end) = site.at.checked_add(site.bytes.len()) else {
                    return Patched::Failed("outside the image");
                };
                if end > size || site.imm_offset + PATCH_IMM_256.len() > site.bytes.len() {
                    return Patched::Failed("outside the image");
                }
                let at = base + site.at;
                // SAFETY: verified inside mapped image `[base, base + size)`.
                let there = unsafe { std::slice::from_raw_parts(at as *const u8, site.bytes.len()) };
                if there != site.bytes {
                    return Patched::Differs;
                }
                let patch_at = at + site.imm_offset;
                let mut old = 0u32;
                // SAFETY: writable only for this 2-byte immediate update before title code runs.
                unsafe {
                    if VirtualProtect(
                        patch_at as *const _,
                        PATCH_IMM_256.len(),
                        PAGE_EXECUTE_READWRITE,
                        &mut old,
                    ) == 0
                    {
                        return Patched::Failed("VirtualProtect failed");
                    }
                    std::ptr::copy_nonoverlapping(
                        PATCH_IMM_256.as_ptr(),
                        patch_at as *mut u8,
                        PATCH_IMM_256.len(),
                    );
                    VirtualProtect(patch_at as *const _, PATCH_IMM_256.len(), old, &mut old);
                    FlushInstructionCache(GetCurrentProcess(), patch_at as *const _, PATCH_IMM_256.len());
                }
                Patched::Done
            })();
            let offset = format_args!("{:#x}", site.at);
            match done {
                Patched::Done => tracing::info!(
                    site = %offset,
                    name = site.name,
                    "cbv256: patched ring CBV alignment 16B -> 256B (VICTORY_NATIVE_CBV_256=1)"
                ),
                Patched::Differs => tracing::warn!(
                    site = %offset,
                    name = site.name,
                    "cbv256: ring site bytes differ (another build?), left untouched"
                ),
                Patched::Failed(why) => tracing::warn!(
                    site = %offset,
                    name = site.name,
                    why,
                    "cbv256: ring site not patched"
                ),
            }
            done
        })
        .collect();

    let mut stub_room: Option<(usize, usize)> = None;
    let thunk_results: Vec<Patched> = thunk_sites
        .iter()
        .map(|site| {
            let done = (|| {
                let Some(end) = site.at.checked_add(site.bytes.len()) else {
                    return Patched::Failed("outside the image");
                };
                if end > size || site.target >= size || site.bytes.len() < 9 {
                    return Patched::Failed("outside the image");
                }
                let at = base + site.at;
                // SAFETY: verified inside mapped image `[base, base + size)`.
                let there = unsafe { std::slice::from_raw_parts(at as *const u8, site.bytes.len()) };
                if there != site.bytes {
                    return Patched::Differs;
                }
                if stub_room.is_none() {
                    stub_room = crate::console_insn::near(at).map(|place| (place, 0));
                }
                let Some((place, used)) = stub_room.as_mut() else {
                    return Patched::Failed("no room for near stub");
                };
                let to = *place + *used;
                let (Some(body), Some(jump)) = (
                    thunk_clamp_stub(to, base + site.target),
                    crate::console_insn::jump(at, to),
                ) else {
                    return Patched::Failed("stub out of rel32 reach");
                };
                if *used + body.len() > crate::console_insn::STUBS_LEN {
                    return Patched::Failed("no room for near stub");
                }
                let mut patch = [0xccu8; 9];
                patch[..5].copy_from_slice(&jump);
                let mut old = 0u32;
                // SAFETY: near RWX stub page and 9-byte thunk before title code executes.
                unsafe {
                    std::ptr::copy_nonoverlapping(body.as_ptr(), to as *mut u8, body.len());
                    FlushInstructionCache(GetCurrentProcess(), to as *const _, body.len());
                    if VirtualProtect(at as *const _, patch.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                        return Patched::Failed("VirtualProtect failed");
                    }
                    std::ptr::copy_nonoverlapping(patch.as_ptr(), at as *mut u8, patch.len());
                    VirtualProtect(at as *const _, patch.len(), old, &mut old);
                    FlushInstructionCache(GetCurrentProcess(), at as *const _, patch.len());
                }
                *used += body.len();
                Patched::Done
            })();
            let offset = format_args!("{:#x}", site.at);
            match done {
                Patched::Done => tracing::info!(
                    site = %offset,
                    name = site.name,
                    "cbv256: hooked AllocRing thunk with 256B clamp (VICTORY_NATIVE_CBV_256=1)"
                ),
                Patched::Differs => tracing::warn!(
                    site = %offset,
                    name = site.name,
                    "cbv256: AllocRing thunk bytes differ (another build?), left untouched"
                ),
                Patched::Failed(why) => tracing::warn!(
                    site = %offset,
                    name = site.name,
                    why,
                    "cbv256: AllocRing thunk not patched"
                ),
            }
            done
        })
        .collect();

    ApplyReport {
        ring_results,
        thunk_results,
    }
}

/// Applies the 256B CBV ring patch ONLY when `VICTORY_NATIVE_CBV_256=1` is set;
/// returns `None` and touches 0 bytes by default.
///
/// # Safety
/// The image stays mapped and no thread executes its code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Option<ApplyReport> {
    if !enabled() {
        return None;
    }
    // SAFETY: caller guarantees the image is mapped and idle.
    let report = unsafe { apply(base, size, &RING_SITES, &THUNK_SITES) };
    println!(
        "cbv256: patched {}/{} ring CBV sites + {}/{} AllocRing thunks (VICTORY_NATIVE_CBV_256=1)",
        report.ring_patched(),
        RING_SITES.len(),
        report.thunk_patched(),
        THUNK_SITES.len(),
    );
    Some(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_and_env_parsing() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("false")));
        assert!(!parse_enabled(Some("true")));
        assert!(parse_enabled(Some("1")));
        // Unless explicitly set in the test environment, `enabled()` is false by default.
        if std::env::var_os(ENV).is_none() {
            assert!(!enabled());
            #[cfg(windows)]
            {
                let mut dummy = [0x90u8; 64];
                // SAFETY: `apply_asked` returns `None` immediately without dereferencing `base` when off.
                let res = unsafe { apply_asked(dummy.as_mut_ptr() as usize, dummy.len()) };
                assert!(res.is_none());
                assert!(dummy.iter().all(|&b| b == 0x90));
            }
        }
    }

    #[test]
    fn ring_sites_exact_byte_pattern_match_and_patch() {
        assert_eq!(RING_SITES.len(), 7);
        // Verify each site begins with `mov r8d, 0x10` (6 transient ring sites) or
        // `mov r9d, 0x10` (persistent `grcBuffer::Init` CBV site) and ends with a
        // `call rel32` targeting `0x04d9f3e0` (Gfx), `0x04e32420` (Cmp), or `0x02474690` (persistent).
        for (i, site) in RING_SITES.iter().enumerate() {
            let expected_op = if i < 6 { 0xb8 } else { 0xb9 };
            assert_eq!(&site.bytes[..6], &[0x41, expected_op, 0x10, 0x00, 0x00, 0x00]);
            assert_eq!(site.imm_offset, 2);
            let call_off = site.bytes.len() - 5;
            assert_eq!(site.bytes[call_off], 0xe8);
            let rel = i32::from_le_bytes(site.bytes[call_off + 1..].try_into().unwrap());
            let target = (site.at + site.bytes.len()).wrapping_add_signed(rel as isize);
            let expected_target = match i {
                0..=2 => 0x04d9_f3e0,
                3..=5 => 0x04e3_2420,
                _ => 0x0247_4690,
            };
            assert_eq!(target, expected_target, "site {} call target mismatch", site.name);
        }

        // Pack all 7 sites into a compact synthetic buffer with remapped offsets and
        // verify exact 2-byte immediate patching (`0x10 -> 0x100`) and mismatch safety.
        let mut buf = vec![0x90u8; 256];
        let mut local_sites = Vec::new();
        let mut cursor = 0usize;
        for site in &RING_SITES {
            buf[cursor..cursor + site.bytes.len()].copy_from_slice(site.bytes);
            local_sites.push(ImmSite {
                name: site.name,
                at: cursor,
                imm_offset: site.imm_offset,
                bytes: site.bytes,
            });
            cursor += 32;
        }
        let res = apply_ring_sites_in_slice(&mut buf, &local_sites);
        assert_eq!(res, vec![Patched::Done; 7]);
        for (i, site) in local_sites.iter().enumerate() {
            let patched = &buf[site.at..site.at + site.bytes.len()];
            let expected_op = if i < 6 { 0xb8 } else { 0xb9 };
            // `mov r8d/r9d, 0x100` (`41 b8/b9 00 01 00 00`) and all trailing bytes identical.
            assert_eq!(&patched[..6], &[0x41, expected_op, 0x00, 0x01, 0x00, 0x00]);
            assert_eq!(&patched[6..], &site.bytes[6..]);
        }

        // Re-applying to already-patched bytes must detect `Differs` and leave untouched.
        let snapshot = buf.clone();
        let res2 = apply_ring_sites_in_slice(&mut buf, &local_sites);
        assert_eq!(res2, vec![Patched::Differs; 7]);
        assert_eq!(buf, snapshot);
    }

    #[test]
    fn sites_match_real_game_binary_if_present() {
        let path = std::path::Path::new(
            r"C:\Users\Admin\Downloads\GTA6.Xbox.v1.0.2.1-CYBERLEEK\game_scarlett_master.exe",
        );
        let Ok(file) = std::fs::File::open(path) else {
            return;
        };
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file;
        let mut hdr = [0u8; 0x1000];
        f.read_exact(&mut hdr).unwrap();
        let lfanew = u32::from_le_bytes(hdr[0x3c..0x40].try_into().unwrap()) as usize;
        let num_sec = u16::from_le_bytes(hdr[lfanew + 6..lfanew + 8].try_into().unwrap()) as usize;
        let opt_sz = u16::from_le_bytes(hdr[lfanew + 20..lfanew + 22].try_into().unwrap()) as usize;
        let sec_off = lfanew + 24 + opt_sz;
        let mut sections = Vec::with_capacity(num_sec);
        for i in 0..num_sec {
            let o = sec_off + i * 40;
            let vaddr = u32::from_le_bytes(hdr[o + 12..o + 16].try_into().unwrap()) as usize;
            let rsize = u32::from_le_bytes(hdr[o + 16..o + 20].try_into().unwrap()) as usize;
            let rptr = u32::from_le_bytes(hdr[o + 20..o + 24].try_into().unwrap()) as usize;
            sections.push((vaddr, rsize, rptr));
        }
        let rva_to_raw = |rva: usize| -> usize {
            sections
                .iter()
                .find_map(|&(va, rs, rp)| (va <= rva && rva < va + rs).then_some(rp + (rva - va)))
                .unwrap_or_else(|| panic!("RVA {rva:#x} not in any PE section"))
        };
        for site in &RING_SITES {
            let raw = rva_to_raw(site.at);
            f.seek(SeekFrom::Start(raw as u64)).unwrap();
            let mut got = vec![0u8; site.bytes.len()];
            f.read_exact(&mut got).unwrap();
            assert_eq!(got.as_slice(), site.bytes, "real binary mismatch at {}", site.name);
        }
        for site in &THUNK_SITES {
            let raw = rva_to_raw(site.at);
            f.seek(SeekFrom::Start(raw as u64)).unwrap();
            let mut got = vec![0u8; site.bytes.len()];
            f.read_exact(&mut got).unwrap();
            assert_eq!(got.as_slice(), site.bytes, "real binary mismatch at {}", site.name);
        }
    }

    #[test]
    fn thunk_sites_exact_bytes_and_clamp_stub() {
        assert_eq!(THUNK_SITES.len(), 2);
        for site in &THUNK_SITES {
            assert_eq!(&site.bytes[..5], &[0x48, 0x8b, 0x49, 0x08, 0xe9]);
            let rel = i32::from_le_bytes(site.bytes[5..9].try_into().unwrap());
            let target = (site.at + 9).wrapping_add_signed(rel as isize);
            assert_eq!(target, site.target, "thunk {} target mismatch", site.name);
        }

        let stub_addr = 0x1_0000_0000usize;
        let target_addr = 0x1_04d9_f3e0usize;
        let stub = thunk_clamp_stub(stub_addr, target_addr).expect("within rel32 range");
        assert_eq!(&stub[0..7], &[0x41, 0x81, 0xf8, 0x00, 0x01, 0x00, 0x00]); // cmp r8d, 0x100
        assert_eq!(&stub[7..9], &[0x73, 0x06]); // jae +6 (lands at offset 15)
        assert_eq!(&stub[9..15], &[0x41, 0xb8, 0x00, 0x01, 0x00, 0x00]); // mov r8d, 0x100
        assert_eq!(&stub[15..19], &[0x48, 0x8b, 0x49, 0x08]); // mov rcx, [rcx+8]
        assert_eq!(stub[19], 0xe9);
        let rel = i32::from_le_bytes(stub[20..24].try_into().unwrap());
        assert_eq!((stub_addr + 24).wrapping_add_signed(rel as isize), target_addr);
        // Out-of-range target (> 2 GiB) cleanly returns None.
        assert!(thunk_clamp_stub(0x1_0000_0000, 0x2_0000_0000).is_none());
    }
}
