# VIctory-AMD-4K

> **🇷🇺 [Полная инструкция по установке и запуску на русском языке → README.ru.md](README.ru.md)**

An **AMD Radeon-focused** Xbox Series X|S (Scarlett) compatibility layer for Windows x64 (`d3d12_xs` → host Direct3D 12, `xgameruntime` HLE, RDNA2 → DXIL shader translator), rebased onto [eikkapine/victory-amd](https://github.com/eikkapine/victory-amd) (`v2026.11.30.6`) with additional CPU descriptor, async texture readback, and 16 GB RAM / VRAM stability optimizations measured on mid-range AMD hardware.

> **Asset Policy & License:** This repository and its releases contain **no game files, executables, shaders, or proprietary assets**. Everything runs from files you supply locally. Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); see [THIRD-PARTY.md](THIRD-PARTY.md) and [docs/asset-policy.md](docs/asset-policy.md). Not affiliated with or endorsed by Microsoft, AMD, or any game publisher.

---

## What Changed vs Upstream (`eikkapine/victory-amd`)

Waves 14–34 + **Native Leap** deliver major CPU, GPU, shader, HWRT, and 16 GB RAM / VRAM breakthroughs while keeping `VICTORY_RT_MODE=off` default 100% zero-regression:

1. **CPU Command Recording & Descriptor Fast Paths (`O(1)` `FrameTableCache`, Zero-Alloc `State::tables`/`bind`):**
   - Lock-free cross-frame `ListViews` + **per-worker TLS `FrameTableCache` with O(1) per-slab generation counters (no `HashMap::retain`) + 64-shard L2.5 shared cache + Stage-Union deduplication + O(1) uncacheable fast bypass**.
   - **8-way cache-line PLRU MRUs** (`cbv_mru`, `placed_mru`), **stage-aware `VICTORY_W33_STAGE_SRV_FAST=1`**, **4-record SSE4.2 fused descriptor read+hash**, **single-word `bind_dirty == 0` fast return**, LPT thin scheduling, `VICTORY_PREFIX_STREAM=1`, lock-free `watch.rs`, and single-pass `land.rs`.
   - **Root-Signature interning** + `Rec::raw()` + dirty-bit fixed-function filter + O(1) empty-prelude skip + `Flight`-owned shared prelude `ID3D12CommandAllocator`.
   - Pure no-op `SetThreadGroupAffinity` HLE hook, `dstorage` `BELOW_NORMAL` 4-thread cap, and opt-in `VICTORY_TITLE_FPS=40|60` unlock.
2. **RX 6800 GPU, `victory-shader` DXIL Codegen & Stability (`TRANSLATOR_VERSION=5`, `VSH3` + Sharded `.plib`):**
   - **Enhanced Barriers** narrowing (74.5% of `+0x490` barriers narrowed out of `SYNC_ALL`, split-group `+0x490`, scoped `host/place.rs` & `send.rs` Enhanced Buffer Barriers, `VICTORY_JOIN_BARRIERS=1`).
   - Killed the `109.9 s` `amdxc64.dll` compiler hang (`39f0e9aeb156a61c` pre-cache CFG fan-in guard), fixed RDNA3/streaming committed-texture `CREATE_NOT_RESIDENT` PageFaults (#11), and added **Retail DRED** diagnostics (works on stock Windows 11 without `D3D12SDKLayers.dll`).
   - **`victory-shader` DXIL optimizations:** `t255` (`SLOT_STRIDES`) dual-branch elision across 94.7% of COs, host-bounded `VIEW_LIMIT` clamp elision, RDNA2 0-ULP `FMad(46)` vertex normalization, cross-block VGPR `REUSE` cap, PS-derivative-safe BDD guard-run coalescing, `rdna::PKRTZ`, and `STORE_LATER=1` sharded `.plib` persistence.
3. **16 GB RAM / 16 GB VRAM Tuning (Zero OOM on Windows 11 16 GB RAM):**
   - **2 MiB Tier-2 Tiled Texture Pool** (`VICTORY_TILED_POOL=1`, saving `~2.26 GB` of unheld 2K/4K mip levels) + **FXC-safe `cs_5_1` GPU Compute Detiler (`gpudetile.rs`)**.
   - **Pool-4 `op2` exclusion + `OP2_HOT_SLABS` anti-thrash LRU** (`−2.1 GB` Shared RAM on 16 GB PCs), Frame-1 `sh_cp[2]` leak fix (`426 MB → 11 MB`), `HostHeap` Zone 0+1 compaction, lazy `VirtualAlloc` for `ApuAlloc`/`XApuConnect`, RT-off `NullMemory`, and async `texback`.
4. **Native DXR 1.1 Hardware Ray Tracing (`VICTORY_RT_MODE=hw`, opt-in):**
   - **64/64 RT shaders lifted to SM 6.6 / DXIL 1.6 `RayQuery` (`hw_v3`, `0/64` `SLOT_MEMORY`)** with `6.5×` `ACCEPT_FIRST_HIT`, straight-line opaque `Proceed`, pooled `RayQuery` handles, and CSE live-range barrier.
   - **Async Compute Queue `Q[3]`** offloading `RTAS_UNPACK` + `BuildBLAS` + `CompactBLAS` (`0 B` Host RAM in GPU-only sub-heap), `MADE=0` steady HWRT (19,067 non-BVH shaders reuse RT-OFF cache), `0` `VirtualQuery` syscalls/frame, and `18–21+` real base FPS (`0` TDRs) on RX 6800.
5. **Opt-In Native Leap Architecture (RDNA2/3/4 SAM/ReBAR Experimental Flags, default OFF `0`):**
   - **`VICTORY_GPU_DESC_RELOC=1`**: `cs_5_1` **GPU Descriptor Relocator** writing 32B `s#` descriptors directly into live `ID3D12DescriptorHeap` VRAM (`~0.03–0.05 ms` for 50k descriptors on RX 6800; `28k–39k` descriptors/frame relocated on GPU with zero-`shadow::find` fast path and small-batch CPU BAR flush).
   - **`VICTORY_REBAR_POOL4=1` & `VICTORY_REBAR_DETILE=1`**: **WDDM 3.x ReBAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`, `498 GB/s` GPU read — `35×` faster than L0 Shared RAM)** for Pool-4 `Op-2` `256 MiB` slabs (async background pre-warm, `−1.1 to −1.5 GB` RAM+VRAM) and `32 MiB` `gpudetile` ring.
   - **`VICTORY_POOL2_ALIAS=1`**: single `5/4`-scaled Tier-2 `DEFAULT` heap (`371 MiB`) aliasing ~290 transient RT/UAV/DS textures via RX 6800 Enhanced `DISCARD` barriers (`−115 to −144 MiB` VRAM).
   - **`VICTORY_DIRECT_COM=1|all`**: **Direct-to-COM `ID3D12GraphicsCommandList`** title-thread recording bypassing `VICTORY_THIN` with strict `behind` FIFO ordering.
   - **`VICTORY_PORT_CBV=0` + `VICTORY_NATIVE_CBV_256=1`**: 7 byte-verified 256B CBV alignment patches + `shadow_mode=2` direct single-descriptor CBVs (`0` raw twins, native `K$` constant cache; pre-warm once with `VICTORY_PORT_CBV=0 VICTORY_SCALAR_SPLITS=0 victory warm --used`).

---

## Measured Performance (Real Hardware — Wave 33 / Wave 34 + Native Leap)

Tested on **AMD Ryzen 5 5600 (6c/12t) + AMD Radeon RX 6800 16 GB (SAM/ReBAR ON) + 16 GB DDR4 RAM + Windows 11 x64** (`Series S` profile, `720p → 1080p` AMD FidelityFX **FSR 4.1.2** + **FSR 3.1.6 Frame Generation**):

| Metric | Stock `v2026.11.30.6` (same PC) | Current `main` (RT-OFF) | Current `main` (`VICTORY_RT_MODE=hw`) |
| :--- | :--- | :--- | :--- |
| Steady World FPS (no FG, `LAST_20S/30S`) | `6.5–10.8 fps` | **`24.1 fps`** (`avg 41.54 ms`, `p99 69.32 ms`, `s100=0`, **`26.3%` `<33.3 ms`**) | **`19.9–21.1 fps`** (`avg 47.4–50.3 ms`, **`17.2%` `<33.3 ms`**) |
| Display FPS with AMD FSR 3 Frame Gen | `~18–21 fps` | **`43–55+ fps`** (`2.00×`, `0` dropped frames) | **`38–42+ fps`** (`2.00×`, `0` TDRs) |
| `VICTORY_THIN` (all threads total) | `473–750 ms` | **`155–165 ms`** (`148 ms` w/ `NATIVE_CBV_256=1`) | **`177–185 ms`** (`0` `VirtualQuery`/f) |
| VRAM / Shared RAM (`16 GB` PC, `0` OOM) | `>13 GB` / `>3.7 GB` | **`9.3–9.5 GB`** / **`1.6 GB`** (`7.8–8.9 GB` w/ ReBAR+Pool2) | **`9.4–9.8 GB`** / **`1.2–1.7 GB`** (`0 B` Host RAM BVH) |
| Build Speed (`release` / `dev-fast`) | ~3.5 min | **`3m 44s`** (`release`) / **`~31 s`** (`--profile dev-fast`) | `0` warnings, `asset policy: 341 files ok` |

> *Note: `TRANSLATOR_VERSION=5` (`VSH3` + sharded `.plib`). Click **Warm Shaders** once after updating from older builds. For fast local iteration when developing, use `cargo build --profile dev-fast --locked --bin victory` (`~31 s` warm rebuild).*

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
