# VIctory-AMD-4K

A community fork of [Marvisak/VIctory](https://github.com/Marvisak/VIctory) focused on running an Xbox Series X title natively on Windows x64 at **native 4K (`--console series-x`, 100% scale, no resolution downgrade)** on **mid-range AMD RDNA2 hardware with 16 GB system RAM**.

> **Asset Policy & License:** **This repository contains no game files, executables, shaders, or proprietary assets.** Everything runs from files supplied locally by the user. Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); see [docs/asset-policy.md](docs/asset-policy.md). Not affiliated with or endorsed by any game developer or publisher.

---

## Overall Readiness Assessment (~71%)

Evaluated using the [PortWatch VI](https://portwatch-vi.xyz/) criteria and real hardware telemetry on a **16 GB RAM / 6-core PC in Native 4K (RT off)**:

| Category | Score | Measured Evidence (Native 4K Series X, RX 6800 16 GB, R5 5600, 16 GB RAM) |
|---|---:|---|
| **Playable** | **100%** (`1.00`) | Boots cleanly, menus/intro at 30–600+ FPS, saves & checkpoints persist, full 3D world gameplay with gamepad + built-in PC Mouse-to-Right-Stick camera (`F8` / MMB). |
| **Rendering Fidelity** | **85%** (`0.85`) | Native 4K Series X output with restored indoor ceiling lamps & local lights, sky-following anti-whiteout ambient (`VICTORY_AMBIENT=0.6`), 3D fog NaN/Inf scrub (`VICTORY_AMBIENT_AIR=0.8`), indoor reflection cap (`VICTORY_AMBIENT_REFLECT=0.5`), clean skin/hair/shadows, HUD & subtitles. Remaining gaps: bank robbery (`Hold LT to aim`) whiteout with vignette (suspected auto-exposure/bloom), RT GI off by default. |
| **Stability (16 GB RAM)** | **80%** (`0.80`) | Zero D3D12 device resets (TDR) across 10+ minute sessions; eliminated the 16 GB RAM pagefile cliff (`working` steady at `~6.8–7.1 GB`, no OOM); `0` live shader compiles with warm cache. Extended >30 min open-world soak tests pending. |
| **Performance (vs 30 FPS 4K)** | **54%** (`16.1 / 30 fps`) | `13.1–16.1 fps` (`62.0–76.2 ms/frame`) at `5,700–10,500 draws/frame` in **native 4K** on a 6-core Ryzen 5 5600; pure CPU floor (`skip_shaders = *`) is **`38.5 fps` (`26.0 ms/frame`)**. RX 6800 is `46–79%` busy (`0.0 ms` waiting for GPU) — bottleneck is the single CPU submit lane (`preparing`), not the GPU. |
| **Story Verified** | **25%** (`0.25`) | Opening cutscene, prison cellblock, yard/hallway sequence, and bank robbery prologue reached on this branch; later open-world and boat missions not yet re-verified. |
| **Overall Composite** | **~71%** | Fully bootable and playable in native 4K on 16 GB RAM hardware; primary remaining path to 30 FPS (90%+) is cutting CPU submit/descriptor sync (`62 ms → 33.3 ms`) and fixing the bank robbery whiteout. |

### Comparison vs Leading Community Forks (2026-11-27)

| Fork | Target Hardware | Render Profile | Measured FPS | Key Focus |
|---|---|---|---:|---|
| **VIctory-AMD-4K (this repo)** | **R5 5600 (6c) · RX 6800 16 GB · 16 GB RAM** | **Native 4K Series X (100%, RT off)** | **13–16.1 fps** (`38.5 fps` CPU floor) | Native 4K on 16 GB RAM, Ports 1+2+5+6+7, AVX2 sync, Enhanced Barriers, Mouse camera, Live hot-reload |
| `avatarmanz/VIctory-7900XTX` | i9-12900K · RX 7900 XTX 24 GB · 64 GB RAM | 4K (1440p internal), RT off / on | 16–20 fps (RT off) / 9–10 fps (RT on) | Renderer ports 1–7, RT accuracy, disk texture store |
| `Belobug/VIctory-Belobug-AMD` | i9-12900K · RX 7900 XTX 24 GB · 64 GB RAM | Series S / Series X (RT off) | 19–22 fps | High-FPS non-RT AMD tuning, ambient light |
| `DexNom/VIctory` | Core Ultra 9 285K · RX 7900 XTX 24 GB · 64 GB RAM | 1440p → FSR 4.1.2 4K (RT on) | RT baseline | FSR 4.1.2 integration, RT & sparse textures |
| `fxceless/victory-fork` | i7-14700KF · RTX 4070 12 GB · 32 GB RAM | Series X | 8–14 fps | Broad compatibility, upstream PR aggregation |
| `trustno1-coder/VIctory-NVIDIA` | NVIDIA GPU | Series X / Series S | NVIDIA-tuned | NVIDIA D3D12 fixes, async texback, native mouse |
| `uiliannn/VItoriaBr` | R7 5700X · RTX 5060 Ti 16 GB · 40 GB RAM | Series X / 1080p exp. | 4–6 fps (`22 fps` 1080p exp.) | Blackwell compatibility, PortWatch documentation |

---

## Tested Hardware

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 5 5600 (6 cores / 12 threads) |
| GPU | AMD Radeon RX 6800 16 GB GDDR6 (RDNA2, ReBAR enabled, SM 6.6 + Mesh Shaders) |
| RAM | 16 GB DDR4 (`15.92 GB` usable) |
| OS | Windows 11 x64 |
| Profile | `--console series-x` (Native 4K, 100% scale, RT off) |

---

## Key Features & Optimizations (Rounds 25–44)

### 1. Renderer Ports & CPU Submit Pipeline
- **Renderer Ports 1, 2, 5, 6, 7**:
  - Port 1 (`VICTORY_PORT_CONSTANTS=1`): In-place constants heap (zero CPU upload/copy for 185 MB constants region).
  - Port 2 (`VICTORY_PORT_DESCRIPTORS=1`): 7/7 patched descriptor-table store sites replacing full-heap scans.
  - Port 5 (`VICTORY_PORT_CBV=1`): Direct CBV patching.
  - Port 6 (`VICTORY_PORT_GUARD=1`) & Port 7 (`VICTORY_PORT_JOURNAL=1`): Shared-lock fault opening & write journal.
- **AVX2 Memory Diff & Merge**: Vectorized `Shadow::take`, `take_page`, and full-block landing merges; coalesced `VirtualProtect` unguarding; async `victory-bury` reaper.
- **Enhanced Global Barriers** (`ID3D12GraphicsCommandList7`, `VICTORY_ENHANCED_BARRIERS=1`, `VICTORY_SMART_BARRIERS=1`, `VICTORY_JOIN_BARRIERS=1`): Skips over 1M redundant non-UAV barriers per session.
- **Readback Pool & Async Texture Readback**: Reusable 128 MB readback pool (`VICTORY_READBACK_POOL=1`, from `fxceless #1340`) + non-blocking async `texback` writer (`VICTORY_TEXBACK_ASYNC=1`, from `trustno1 PR #7`).

### 2. 16 GB RAM & 16 GB VRAM Management (Round 42b + Round 44)
- **Zero Pagefile Thrashing on 16 GB RAM**: Balanced local VRAM mirror budgets (`VICTORY_MEMORY_CARD_MB=3072`, `VICTORY_CARD_BUFFERS_MB=1536`, `VICTORY_WINDOWS_BAR_MB=2048`) keep buffer mirrors in 16 GB RX 6800 VRAM instead of spilling into `host.shared_buffer` in system RAM.
- **Round 44 VRAM Unmapped-Slot Reclaim (`reclaim_unmapped_slots`)**: Breaks the circular deadlock where mapped cutscene textures at the head of `TextureQueue` hit `!room` and prevented older unmapped loading-screen textures from releasing `HostHeap::kept` references for `resource::let_go_idle()`. Also caps idle worker spin when `!room` (eliminating `17.7 ms/frame` of wasted worker CPU) and raises `VICTORY_TEXTURE_ROOM_PERCENT=95` with `VICTORY_TEXTURE_AWAY_MS=500`.
- **Fresh Cutscene Texture Interleaving**: `TextureQueue::in_order` interleaves brand-new `fresh` cutscene slots `4:1:1` after a 64-slot `again` head instead of starving behind thousands of stale slots.

### 3. Lighting, Visuals & Shader Optimization
- **Non-RT Lighting Stack**:
  - Keeps indoor ceiling lamps and GI bounce intact (only truly dead BVH-dependent passes `CS_RaytracingResolve` and `CS_RTDistantShadow` are skipped).
  - Sky-following ambient (`VICTORY_AMBIENT=0.6`) with anti-whiteout luminance cap (`VICTORY_AMBIENT_SETTLE=200,2.5,2.0`).
  - 3D volumetric fog NaN/Inf scrubber (`VICTORY_AMBIENT_AIR=0.8`).
  - Indoor reflection hold + NaN/Inf scrub (`VICTORY_AMBIENT_REFLECT=0.5`, ported from `myokex 3b18355`).
- **DXIL Optimization**: `VICTORY_FAST_MATH=30`, `VICTORY_FAST_LEGACY=1`, `VICTORY_FAST_RCP=1`, `VICTORY_SHADER_OPT=63`, prelude alias copy deduplication, `catch_unwind` safety in `pipeline/make.rs`.

### 4. Controls & Live Hot-Reload Diagnostics
- **PC Mouse-to-Right-Stick Camera** (`VICTORY_MOUSE_CAMERA=1`, `VICTORY_GAMEPAD_MOUSE=1`): Toggle mouse capture with **`F8`** or **Middle Mouse Button** (hides host cursor via `WM_SETCURSOR`), `LMB` = `RT`, `RMB` = `LT`, `VICTORY_MOUSE_SENS=1.0`.
- **Live Hot-Reload Config ([victory_live.cfg](victory_live.cfg))**: Auto-reloads every ~1 second without restarting the game:
  - Tune `ambient_pct`, `ambient_air_pct`, `ambient_reflect_pct`, `texture_room_pct`, `texture_stage_ms`, `windows_bar_mb`, `bury_lag` live.
  - Dynamic `skip_shaders` / `skip_compute` with `!KeepPrefix` allowlists and `*` wildcard across all 5 GPU execution paths (`dispatch`, `execute_indirect`, `dispatch_mesh`, `draw`, `draw_indexed`) for instant A/B shader profiling and glitch isolation.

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

- **Bank robbery (`Hold LT to aim`) whiteout**: Solid white screen with radial vignette in the bank scene despite `VICTORY_AMBIENT_REFLECT=0.5` and `clear_air`. Live `skip_shaders` probes for `PS_CalculateExposure` / `CS_ComputeLuminance` / `CS_Bloom` are ready in [victory_live.cfg](victory_live.cfg).
- **CPU submit ceiling (`~62 ms → 33.3 ms`)**: Next targets are cutting `descriptor::sync` (`18.2 ms` in `making` / `27.5 ms` total) and `copies`/`landing` overhead (`~21 ms` / `~15 ms`).
- **Disk mip cache (`VICTORY_TEXTURE_STORE`)**: Porting `avatarmanz`'s persistent mip store (`9386b82` + `7e82cf5`) for instant repeat-scene texture loading.

---

## Credits

This fork builds directly on the open-source VIctory ecosystem (history preserved and upstream authors credited in commit messages):

- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)** — original compatibility layer (loader, Xbox/GDK HLE, D3D12 backend, DXIL shader recompiler).
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)** — renderer ports 1–7, threading/relay architecture, `VICTORY_TEXTURE_LOOK_MS`, `VICTORY_PORT_CONSTANTS_ORDER`.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)** — readback pool (`#1340`), alias pin (`#1336`), split-table slots (`#1320`), `make.rs` unwind safety (`#1353`), and community PR integrations.
- **[trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)** — async `texback` writer (PR `#7`), native mouse device (PR `#9`), RT-only compute skip lists.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)** — `VICTORY_AMBIENT_REFLECT` (`3b18355`), page-guard fixes.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)**, **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**, **[JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd)**, **[uiliannn/VItoriaBr](https://github.com/uiliannn/VItoriaBr)** — AMD tuning, ambient light, sparse texture work, and benchmarking references.

## License

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE) and [docs/asset-policy.md](docs/asset-policy.md).
