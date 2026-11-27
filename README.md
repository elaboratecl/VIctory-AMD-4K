# VIctory-AMD-4K

A community **GDK compatibility layer** and **RDNA2 shader recompiler** fork of [Marvisak/VIctory](https://github.com/Marvisak/VIctory) focused on running an Xbox Series X (Scarlett) title natively on Windows x64 (`d3d12_xs` → host D3D12, `xgameruntime` HLE) at **native 4K (`--console series-x`, 100% scale, no resolution downgrade)** on **mid-range AMD RDNA2 hardware with 16 GB system RAM**.

> **Asset Policy & License:** **This repository contains no game files, executables, shaders, or proprietary assets.** Everything runs from files supplied locally by the user. Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); see [docs/asset-policy.md](docs/asset-policy.md). Not affiliated with or endorsed by any game developer or publisher.

---

## PortWatch VI Progress Breakdown (~73–76% Self-Reported)

Evaluated strictly against the [PortWatch VI](https://portwatch-vi.xyz/) two-part scale (`0–50%` Getting in + `50–100%` Playing well) using real telemetry on a **6-core / 16 GB RAM PC in Native 4K (`--console series-x`, RT off)**:

| Track (PortWatch VI Weight) | Status | Measured Evidence (Native 4K Series X · R5 5600 · RX 6800 16 GB · 16 GB RAM) |
|---|---|---|
| **Getting in (`50.0 pts`)** | **Playable (`50.0`)** | Boots cleanly, menus/intro at 30–600+ FPS, saves & checkpoints persist, full 3D gameplay with gamepad + native PC mouse camera (`F8` / MMB). |
| **Story progress (`17.5 pts`)** | **First missions (`0.25` → `4.4`)** | Opening cutscene, prison cellblock, yard/hallway, bank robbery prologue cleared, boat & open-world beach/city traversal reached on this branch. |
| **Rendering (`12.5 pts`)** | **Lit, minor/moderate glitches (`0.5–0.75` → `6.3–9.4`)** | Native 4K Series X output with **bank robbery whiteout fixed** (GPU `PS_CalculateExposure` EV clamp + progressive daylight-only bias + scene-aware `CLAMP_EXP`), indoor ceiling lamps & local lights restored, 3D fog & HDR/TAA/Bloom NaN scrubbers, violet/magenta probe filter, BCPack BC7 rotation fix, clean skin/hair/boat meshlets/HUD. **Known issue:** intermittent foliage/vegetation flicker under active investigation; RT GI off by default. |
| **Performance (`10.0 pts`)** | **13.0–16.1 FPS (`~4.8–5.4`)** | `13.0–16.1 fps` (`62–78 ms/frame`, CPU `preparing` `32–39 ms`, GPU wait `0–11 ms`) at **native 4K** on a 6-core Ryzen 5 5600; pure CPU floor (`skip_shaders = *`) is **`38.5 fps` (`26.0 ms/frame`)**. Round 55 adds `VICTORY_HELPER_PRIORITY` (`THREAD_PRIORITY_ABOVE_NORMAL` for helper pools) for 6-core CPUs. |
| **Stability (`10.0 pts`)** | **Rarely crashes / Stable (`0.8–1.0` → `8.0–10.0`)** | Zero D3D12 TDRs across 10+ minute sessions; eliminated 16 GB RAM pagefile cliff and `0x8007000E` commit OOMs via `pool::STAGING` 64 MiB cap, idle list pool trim, and balanced 16 GB VRAM budgets; `0` live shader compiles with warm cache. |
| **Estimated Total** | **~73.5–79.2%** | Honest self-reported estimate prior to independent PortWatch verification. |

### Comparison vs Leading Public Forks on PortWatch VI (2026-11-27)

| Fork | Target Hardware | Render Profile | Measured FPS | Key Focus |
|---|---|---|---:|---|
| **VIctory-AMD-4K (this repo)** | **R5 5600 (6c) · RX 6800 16 GB · 16 GB RAM** | **Native 4K Series X (100%, RT off)** | **13.0–16.1 fps** *(CPU prep `32–39 ms`)* | Native 4K on 16 GB RAM & 6-core CPU, Ports 1+2+5+6+7, AVX2 sync, Enhanced Barriers, `CARD_STEPS=2`, exposure/HDR scrub, live hot-reload |
| `Belobug/VIctory-Belobug-AMD` | i9-12900K · RX 7900 XTX 24 GB · 64 GB RAM | Series S / Series X (RT off) | 22 fps | High-FPS non-RT AMD tuning, ambient light (`91.3%` Verified) |
| `trustno1-coder/VIctory-NVIDIA` | R7 9800X3D · RTX 5070/5080 (also i5-12400F/3060) | Series S 540p / Series X | 20 fps (`9.6 fps` on 6c 12400F) | NVIDIA D3D12 fixes, helper priority, raw view clamp, DLSS/FG (`90%` Verified) |
| `avatarmanz/VIctory-7900XTX` | i9-12900K · RX 7900 XTX 24 GB · 64 GB RAM | 4K (1440p internal), RT off / on | 16 fps | Renderer ports 1–7, RT accuracy, disk texture store (`81.8%` Verified) |
| `DexNom/VIctory` | Core Ultra 9 285K · RX 7900 XTX 24 GB · 64 GB RAM | 1440p → FSR 4.1.2 4K (RT on) | 3 fps (~1 fps RT) | FSR 4.1.2 integration, RT & visual fidelity (`77.4%` Verified) |
| `fxceless/victory-fork` | i7-14700KF · RTX 4070 12 GB · 32 GB RAM | Series X | 3–14 fps | Broad compatibility, upstream PR aggregation (`59.8%` Self-reported) |
| `uiliannn/VItoriaBr` | R7 5700X · RTX 5060 Ti 16 GB · 40 GB RAM | Series X | 4 fps | Blackwell compatibility (`59.6%` Self-reported) |

---

## Tested Hardware

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 5 5600 (6 cores / 12 threads, AVX2) |
| GPU | AMD Radeon RX 6800 16 GB GDDR6 (RDNA2, Wave64, ReBAR enabled, SM 6.6 + Mesh Shaders) |
| RAM | 16 GB DDR4 (`15.92 GB` usable) |
| OS | Windows 11 x64 |
| Profile | `--console series-x` (Native 4K `3840x2160`, 100% render scale, RT off) |

---

## Architecture & Key Optimizations (Rounds 25–55)

Built as a native Rust (`victory-hle`, `victory-gpu`, `victory-shader`, `victory-formats`) Xbox Series X → Windows D3D12 translation layer implementing `d3d12_xs` command translation, `xgameruntime` / GDK HLE shims, and an RDNA2-to-DXIL shader recompiler.

### 1. Renderer Ports & 6-Core CPU Submit Pipeline
- **Renderer Ports 1, 2, 5, 6, 7**:
  - Port 1 (`VICTORY_PORT_CONSTANTS=1`, `VICTORY_PORT_CONSTANTS_ORDER=1`): In-place constants heap (zero CPU upload/copy for 185 MB constants region; fixes foliage pop-out & missing boat meshlets).
  - Port 2 (`VICTORY_PORT_DESCRIPTORS=1`): 7/7 patched descriptor-table store sites + disjoint sync (`#354`).
  - Port 5 (`VICTORY_PORT_CBV=1`): Direct CBV patching.
  - Port 6 (`VICTORY_PORT_GUARD=1`) & Port 7 (`VICTORY_PORT_JOURNAL=1`): Shared-lock fault opening & write journal.
- **Helper Thread Priority (`VICTORY_HELPER_PRIORITY=1`, Round 55)**: Raises `victory-wide`, `land::Pool`, `victory-heap-sync`, and `victory-aside` to `THREAD_PRIORITY_ABOVE_NORMAL` so 6-core CPUs don't starve the submitting thread.
- **Copy-Queue Relay & Card Steps (`VICTORY_CARD_STEPS=2`, `VICTORY_RELAY=2`)**: Moves buffer copy steps onto the card; Round 55 fixes missing `flight.texture_back_ranges` in `card_steps::writers()`, `D3D12_RESOURCE_STATE_GENERIC_READ` transition on `own.between`, and adds zero-leak `VICTORY_FETCH_CHECK` verification.
- **AVX2 Memory Diff & Merge + Enhanced Global Barriers**: Vectorized `Shadow::take`, `take_page`, and full-block landing merges; `ID3D12GraphicsCommandList7` (`VICTORY_ENHANCED_BARRIERS=1`, `VICTORY_SMART_BARRIERS=1`, `VICTORY_JOIN_BARRIERS=1`) preserving `SRV/COPY_SOURCE -> UAV` buffer barriers.
- **Descriptor & View Safety (Round 55)**: Monotonic `HostHeap` ID check on dynamic slot release (`fxceless#1324`), host-width `VICTORY_RAW_VIEW_CLAMP=1` on `raw_at`/`raw_uav_at` (`fxceless#1266`) with meter-line cut counters, readback pool (`#1340`), async `texback` (`trustno1 #7`).

### 2. 16 GB RAM & 16 GB VRAM Management (Rounds 42–55)
- **Zero Pagefile Thrashing on 16 GB RAM**: Hard-capped `pool::STAGING` RAM blocks (64 MiB), idle command-list pool trim (`avatarmanz #255`), `VICTORY_PIPELINE_LOW_MEMORY=1`, and balanced 16 GB RX 6800 VRAM mirror budgets (`VICTORY_MEMORY_CARD_MB`, `VICTORY_CARD_BUFFERS_MB`, `VICTORY_WINDOWS_BAR_MB`).
- **Fast Boot & Persistent Disk Mip Cache**: `VICTORY_TEXTURE_POOL=1` (16 MiB placed texture pool with safe `ALIASING` barrier gating), RAM-capped `VICTORY_TEXTURE_STORE` disk mip cache (`VICTORY_LEVELS_ON_DEMAND=0`, `VICTORY_HELD_LEVELS=1`), unmapped bindless slot reclaim (`reclaim_unmapped_slots`), and `4:1:1` fresh cutscene texture interleaving.
- **BCPack BC7 Fix (Round 55)**: Restricts BC7 channel rotation in `victory-formats/src/bcpack.rs` to modes 4 and 5 only (upstream `#3111`), fixing corrupted BCPack textures.

### 3. Lighting, Exposure & Shader Pipeline
- **Bank Robbery Whiteout Fixed & Outdoor/Indoor Exposure Balance (Rounds 45–55)**:
  - Automatic 1-thread GPU `PS_CalculateExposure` EV clamp + progressive daylight-only exposure bias (`0` darkening in dark cutscenes `>= -6.5 EV`, full `-3.0 EV` outdoors `<= -8.5 EV`).
  - Scene-aware ambient `CLAMP_EXP` (smoothly scales from `-4.0 EV` indoors to `-12.0 EV` outdoors).
  - GPU HDR/TAA/Bloom UAV NaN/Inf scrubber (`VICTORY_HDR_SCRUB`) and 3D volumetric fog NaN/Inf scrubber (`VICTORY_AMBIENT_AIR`).
  - Magenta + bluer violet probe garbage filters in `ambient.rs` (`trustno1 PR #29`) and indoor reflection hold (`VICTORY_AMBIENT_REFLECT`).
  - `CS_TransmissionVolumetrics_Tiled` restored on AMD Wave64; only dead BVH-dependent RT passes (`CS_RaytracingResolve`, `CS_RTDistantShadow`) are skipped.
- **DXIL Optimization**: `VICTORY_FAST_MATH=30`, `VICTORY_FAST_LEGACY=1`, `VICTORY_FAST_RCP=1`, `VICTORY_SHADER_OPT=63`, prelude alias copy deduplication, `catch_unwind` safety in `pipeline/make.rs`.

### 4. Controls & Live Hot-Reload Diagnostics
- **PC Mouse-to-Right-Stick Camera** (`VICTORY_MOUSE_CAMERA=1`, `VICTORY_GAMEPAD_MOUSE=1`): Toggle mouse capture with **`F8`** or **Middle Mouse Button** (hides host cursor via `WM_SETCURSOR`), `LMB` = `RT`, `RMB` = `LT`, `VICTORY_MOUSE_SENS=1.0`.
- **Live Hot-Reload Config ([victory_live.cfg](victory_live.cfg))**: Auto-reloads every ~1 second without restarting the game:
  - Tune `ambient_pct`, `ambient_air_pct`, `ambient_reflect_pct`, `exposure_ev_x10`, `exposure_bias_x10`, `hdr_cap`, `texture_room_pct`, `texture_stage_ms`, `windows_bar_mb`, `bury_lag`, `relay_copy`, `fetch_check`, and `card_steps` live.
  - Dynamic `skip_shaders` / `skip_compute` with `!KeepPrefix` allowlists and `*` wildcard across all 5 GPU execution paths for instant A/B shader profiling.

---

## Build & Run

### Prerequisites
- Windows 10/11 x64 with a Direct3D 12 GPU supporting **Shader Model 6.6** and **Mesh Shaders**
- CPU with **AVX2**
- [Rust toolchain](https://rustup.rs/) (pinned by `rust-toolchain.toml`) and **Visual Studio C++ Build Tools** (MSVC x64 + Windows 10/11 SDK)
- Your own legal dump of the Xbox Series X executable and game files (stored outside this repo)

### Quick Start

```powershell
# 1. Clone and enter the repository
git clone https://github.com/elaboratecl/VIctory-AMD-4K.git
cd VIctory-AMD-4K

# 2. Build the optimized release binary
cargo build --locked --release -p victory

# 3. Point the launcher to your local executable (gitignored)
copy victory.local.example.cmd victory.local.cmd
# Edit victory.local.cmd and set GAME_EXE to your local game_scarlett_master.exe path
```

Optional: warm shader caches ahead of time (keeps gameplay at `0` live shader compiles):

```powershell
target\release\victory.exe shaders <path-to-your-shader-archives>
target\release\victory.exe warm --used
```

Launch in Native 4K Series X mode:

```powershell
.\launch_gta6.cmd
# Or pass the path directly:
.\launch_gta6.cmd "D:\Games\XboxSeriesX\game_scarlett_master.exe"
```

---

## Known Issues & Roadmap

- **Intermittent foliage/vegetation flicker**: Actively being isolated (live `VICTORY_FETCH_CHECK=1` ruled out torn copy-queue reads at `0.00` torn pieces/frame; Round 55 adds `HostHeap` ID validation and `VICTORY_RAW_VIEW_CLAMP=1`).
- **CPU submit ceiling on 6-core CPUs (`~32–39 ms` preparing)**: RX 6800 has headroom in native 4K (`0–11 ms` GPU wait); next gains are cutting `copies` / `descriptor::sync` overhead on the single submit lane.
- **Ray tracing**: Disabled by default (`VICTORY_BVH_BUILDER` off) to preserve native 4K framerate and 16 GB RAM stability.

---

## Credits

This fork builds directly on the open-source VIctory ecosystem (history preserved and upstream authors credited in commit messages):

- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)** — original compatibility layer (loader, Xbox/GDK HLE, D3D12 backend, DXIL shader recompiler).
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)** — renderer ports 1–7, threading/relay architecture, `VICTORY_TEXTURE_LOOK_MS`, `VICTORY_PORT_CONSTANTS_ORDER`, idle pool trim (`#255`), persistent disk texture store.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)** — readback pool (`#1340`), alias pin (`#1336`), split-table slots (`#1320`), `make.rs` unwind safety (`#1353`), `HostHeap` dynamic slot ID (`#1324`), `VICTORY_RAW_VIEW_CLAMP` (`#1266`), BCPack BC7 rotation fix (`#3111`).
- **[trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)** — async `texback` writer (PR `#7`), native mouse device (PR `#9`), `VICTORY_HELPER_PRIORITY` (PR `#22`), violet probe filter (PR `#29`), RT-only compute skip lists.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)** — `VICTORY_AMBIENT_REFLECT` (`3b18355`), page-guard fixes.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)**, **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**, **[JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd)**, **[uiliannn/VItoriaBr](https://github.com/uiliannn/VItoriaBr)** — AMD tuning, ambient light, sparse texture work, and benchmarking references.

## License

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE) and [docs/asset-policy.md](docs/asset-policy.md).
