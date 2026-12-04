# VIctory-AMD-4K

> **🇷🇺 [Полная инструкция по установке и запуску на русском языке → README.ru.md](README.ru.md)**

An **AMD Radeon-focused** Xbox Series X|S (Scarlett) compatibility layer for Windows x64 (`d3d12_xs` → host Direct3D 12, `xgameruntime` HLE, RDNA2 → DXIL shader translator), rebased onto [eikkapine/victory-amd](https://github.com/eikkapine/victory-amd) (`v2026.11.30.6`) with additional CPU descriptor, async texture readback, and 16 GB RAM / VRAM stability optimizations measured on mid-range AMD hardware.

> **Asset Policy & License:** This repository and its releases contain **no game files, executables, shaders, or proprietary assets**. Everything runs from files you supply locally. Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); see [THIRD-PARTY.md](THIRD-PARTY.md) and [docs/asset-policy.md](docs/asset-policy.md). Not affiliated with or endorsed by Microsoft, AMD, or any game publisher.

---

## What Changed vs Upstream (`eikkapine/victory-amd`)

Waves 14–30 deliver major CPU, GPU, shader, and 16 GB RAM / VRAM breakthroughs while keeping `VICTORY_RT_MODE=off` default 100% zero-regression:

1. **CPU Command Recording & Descriptor Fast Paths (`VICTORY_THIN` `470–750 ms` → `130–141 ms`, `State::tables` −40.8%):**
   - Lock-free cross-frame `ListViews` + **per-worker TLS `FrameTableCache` + 64-shard L2.5 shared cache + Stage-Union deduplication + O(1) uncacheable fast bypass** (`58–63%` hit rate).
   - **Root-Signature interning** + `Rec::raw()` + dirty-bit fixed-function filter + O(1) empty-prelude skip + `Flight`-owned shared prelude `ID3D12CommandAllocator`.
   - Pure no-op `SetThreadGroupAffinity` HLE hook (unpins 8 RAGE job workers across all host logical processors without breaking `SetProcessDefaultCpuSets`), `dstorage` `BELOW_NORMAL` 4-thread cap, and opt-in `VICTORY_TITLE_FPS=40|60` unlock.
2. **RX 6800 GPU & `victory-shader` DXIL Codegen (`TRANSLATOR_VERSION=5`, `VSH3` + Sharded `.plib`):**
   - **Enhanced Barriers** narrowing (74.5% of `+0x490` barriers narrowed out of `SYNC_ALL`, split-group `+0x490`, scoped `host/place.rs` & `send.rs` Enhanced Buffer Barriers, `VICTORY_JOIN_BARRIERS=1`).
   - Lock-free zero-LDS `indirect/batch.rs` `clamp_fast` PSO + `kind=0,1,2` passthrough, lazy `card_hash` (`37.9 → 1.1/f`, −97%), `card_steps` `GATHER_FILLS` CS, and idle-gated `awake.rs`.
   - **`victory-shader` DXIL optimizations:** `t255` (`SLOT_STRIDES`) dual-branch elision across 94.7% of COs, host-bounded `VIEW_LIMIT` clamp elision, RDNA2 0-ULP `FMad(46)` vertex normalization, cross-block VGPR `REUSE` cap, PS-derivative-safe BDD guard-run coalescing, `rdna::PKRTZ`, and `STORE_LATER=1` sharded `.plib` persistence (eliminating 200+ ms save hitches).
3. **16 GB RAM / 16 GB VRAM Tuning (Zero OOM on Windows 11 16 GB RAM):**
   - **2 MiB Tier-2 Tiled Texture Pool** (`VICTORY_TILED_POOL=1`, saving `~2.26 GB` of unheld 2K/4K mip levels with `0` steady-state `UpdateTileMappings` calls) + **FXC-safe `cs_5_1` GPU Compute Detiler (`gpudetile.rs`)**.
   - Fixed Frame-1 `sh_cp[2]` (`LazyPieces`) leak (`426 MB → 11 MB` Host RAM), `HostHeap` Zone 0+1 compaction, lazy `VirtualAlloc` for `ApuAlloc`/`XApuConnect`, RT-off `NullMemory` (`−20 MiB` VRAM / `−20 MiB` RAM), and async `texback` (`0.9–3.7 ms`).
4. **Experimental Native DXR 1.1 Hardware Ray Tracing (`VICTORY_RT_MODE=hw`, opt-in):**
   - Intercepts all 7 `XboxBvhBuilder.dll` imports, unpacks Rockstar custom vertex/index formats (`vfmt=16`, `ifmt=53`, `bit15`) via `RTAS_UNPACK_HLSL` into native `BuildRaytracingAccelerationStructure` + `CopyRTAS(COMPACT)` inside a `576–640 MiB` GPU-only `DEFAULT` sub-heap (`0 B` Host RAM), patches TLAS instance pointers via `TLAS_PATCH_HLSL`, and lifts RT compute shaders to SM 6.6 / DXIL 1.6 `RayQuery` (`bvh_lift.rs`).
   - Currently boots into open world on RX 6800 (`1,207` live BLAS, `5` TLAS, `538.6/640 MiB` GPU-only sub-heap, `vram_mb=7,939 MiB`); full 64/64 shader lift coverage and stability hardening are in active progress (default `VICTORY_RT_MODE=off`).

---

## Measured Performance (Real Hardware — Wave 30)

Tested on **AMD Ryzen 5 5600 (6c/12t) + AMD Radeon RX 6800 16 GB + 16 GB DDR4 RAM + Windows 11 x64** (`Series S` profile, `720p → 1080p` AMD FidelityFX **FSR 4.1.2** upscaling + **FSR 3.1.6 Frame Generation**, `VICTORY_RT_MODE=off`):

| Metric | Stock `v2026.11.30.6` (same PC) | Wave 30 Default / `VICTORY_TITLE_FPS=60` |
| :--- | :--- | :--- |
| World Render FPS (no FG, `WORLD_ALL` p50) | `6.5–10.8 fps` | **`32.1 fps`** (`p50 = 31.17 ms`, `avg = 37.98 ms`) |
| Steady 60Hz Unlocked (`LAST_30S`, no FG) | — | **`26.7 fps`** (`avg = 37.48 ms`, `p25 = 29.77 ms`, **`32.8%` `<33.33 ms`**, `p95 = 52.62 ms`) |
| Underwater / Light Scenes (no FG) | — | **`33.2+ fps`** (`p50 = 30.10 ms`) |
| Display FPS with AMD FSR 3 Frame Gen | `~18–21 fps` | **`52–67 fps`** (`2.00×`, `0` dropped frames) |
| `VICTORY_THIN` (all threads total) | `473–750 ms` | **`130–141 ms`** |
| Peak Bench VRAM / `sh_cp[2]` RAM / OOM | `>13 GB` / `426 MB` / frequent OOM | **`8.15 GB` VRAM** / **`11 MB`** / **`0` OOM on 16 GB RAM** |
| Automated Test Suite (`--offline --locked`) | — | **`1,210 passed, 0 failed, 0 warnings`** (incl. live RX 6800 DXR 1.1 & Enhanced Barrier tests) |

> *Note: Wave 28+ bumped `TRANSLATOR_VERSION` to `5` (`VSH3` + sharded `.plib`). Click **Warm Shaders** once after updating from older builds.*

---

## Requirements

| | Minimum | Recommended |
|---|---|---|
| **GPU** | AMD RDNA2 (RX 6000) with DX12 SM 6.6 + Mesh Shaders | AMD RDNA3 (RX 7000) or RDNA4 (RX 9000), SAM/ReBAR enabled |
| **VRAM** | 8 GB | 16 GB |
| **CPU** | 64-bit x86_64 with AVX2 (6c/12t) | 8c/16t+ (X3D recommended) |
| **RAM** | 16 GB (with SSD system-managed pagefile) | 32 GB |
| **OS** | Windows 10 64-bit | Windows 11 64-bit |
| **Driver** | Current AMD Adrenalin | Current AMD Adrenalin |

NVIDIA and Intel GPUs are not supported by this fork.

---

## Quick Start (Build From Source)

1. **One-time prerequisites:**
   - [Git for Windows](https://git-scm.com/download/win)
   - [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with **Desktop development with C++** (MSVC x64 + Windows 10/11 SDK)
   - [Rust (`rustup`)](https://rustup.rs/) (`rust-toolchain.toml` automatically installs the pinned toolchain `1.98.1`)
2. **Clone and build:**
   ```powershell
   git clone https://github.com/elaboratecl/VIctory-AMD-4K.git
   cd VIctory-AMD-4K
   cargo build --release --locked --bin victory
   ```
3. **Stage outside the git repository** *(required by `docs/asset-policy.md` — `victory.exe` refuses to place caches inside a `.victory-root` source tree)*:
   - Create a separate folder on an SSD, e.g. `C:\VIctory-Launcher\`.
   - Copy `target\release\victory.exe`, `release\VIctory Launcher.cmd`, and `release\VIctory.ps1` into `C:\VIctory-Launcher\`.
   - Optionally place `D3D12\D3D12Core.dll` (Agility SDK) and `fidelityfx\` (AMD FidelityFX FSR 4 / FSR 3 FG DLLs) next to `victory.exe` if you want FSR upscaling and Frame Generation.
4. **Launch:**
   - Run `VIctory Launcher.cmd`.
   - Click `...` next to **Game folder** and select your local folder containing `game_scarlett_master.exe` and `MicrosoftGame.config`.
   - Click **Warm Shaders** once (let both shader translation and pipeline compilation complete), then click **PLAY**.

---

## Launcher Options & Controls

- **Launcher buttons:** `PLAY`, `Warm Shaders`, `Fix Shaders`, `Import Save`, `Logs`, `Updates`.
- **Controls:**
  - `F3` — FPS / telemetry overlay
  - `F11` / `Alt+Enter` — Borderless fullscreen toggle
  - `F2` / `` ` `` — Mouse-look toggle (`Esc` frees cursor)
  - `F` — Enter / exit vehicle (`W`/`S` gas & brake, RMB aim, LMB shoot, mouse wheel = weapon wheel)
  - XInput controllers work natively (PlayStation controllers via DS4Windows in Xbox mode).

---

## Previous History

The earlier `AvatarManz`-based branch (`Stage 61` + PR #5/#6) is preserved intact on the [`archive/avatarmanz-stage61`](../../tree/archive/avatarmanz-stage61) branch.

---

## Credits & License

Built on [eikkapine/victory-amd](https://github.com/eikkapine/victory-amd), [Marvisak/VIctory](https://github.com/Marvisak/VIctory), [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA), and the community forks [RAZDA4A-XEN](https://github.com/crossducking/RAZDA4A-XEN), hazza, LibsMQG/hle-d3d12-amd, VIctory-RX7600, and OP-lite. See [THIRD-PARTY.md](THIRD-PARTY.md).

Licensed under **GPL-3.0-or-later** — see [LICENSE](LICENSE).
