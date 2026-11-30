# VIctory-AMD-4K

> **🇷🇺 [Полная инструкция по установке и запуску на русском языке → README.ru.md](README.ru.md)**

An **AMD Radeon-focused** Xbox Series X|S (Scarlett) compatibility layer for Windows x64 (`d3d12_xs` → host Direct3D 12, `xgameruntime` HLE, RDNA2 → DXIL shader translator), rebased onto [eikkapine/victory-amd](https://github.com/eikkapine/victory-amd) (`v2026.11.30.6`) with additional CPU descriptor, async texture readback, and 16 GB RAM / VRAM stability optimizations measured on mid-range AMD hardware.

> **Asset Policy & License:** This repository and its releases contain **no game files, executables, shaders, or proprietary assets**. Everything runs from files you supply locally. Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); see [THIRD-PARTY.md](THIRD-PARTY.md) and [docs/asset-policy.md](docs/asset-policy.md). Not affiliated with or endorsed by Microsoft, AMD, or any game publisher.

---

## What Changed vs Upstream (`eikkapine/victory-amd`)

All optimizations below are **100% lossless** (no forced mip-cap / asset stripping, `crates/victory-shader/` untouched so pre-warmed pipeline libraries remain compatible):

1. **`VICTORY_RAW_MOVE_AMD=1` fixed for current `D3D12Core.dll`:** relaxed the `amd_check()` address-order check when the driver places the second probe descriptor below the first, restoring AMD raw-twin descriptor patching (`0.0 null / 0.0 refused`, eliminating ~800+ null raw views/frame).
2. **Lock-free cross-frame `ListViews` descriptor cache (`65,536` slots):**
   - Persists across lists and frames instead of wiping on every `FORGET_GEN` or `BUFFERS_REMOVED` event (`clears/frame` reduced from `7.6–8.7` → `0.0–0.8`).
   - Validates table descriptors per-entry with lock-free `is_view_live()` and buffer views per-entry via atomic `Shadow::is_removed()`.
   - Adds a 32 KiB L1 direct-mapped `fast` front cache, an L2 `buf_content` dedup cache with `twin_same` 1-slot raw sharing, and a permanent pre-built null CBV at slot 0 (eliminating ~17k unaligned `CreateConstantBufferView(null)` COM calls/frame).
   - Cuts `VICTORY_THIN` translation CPU time by ~55% (`470–750 ms` → `240–260 ms` across 6 threads).
3. **Async texture readbacks (`VICTORY_TEXBACK_ASYNC=1`) + `SPARE` readback buffer pool:**
   - Moves texture readback `Map` + console tiling + `title_memory_reading()` lock off `victory-relay` onto a dedicated `texture read-backs` thread with zero-copy `land_owned()` handoff and per-address coalescing.
   - Reuses power-of-two readback buffers (up to 256 MiB pool, ~98% reuse rate), dropping `read-backs and lists` on `victory-relay` from `43–53 ms` → `0.9–3.7 ms` (-93%).
4. **Non-blocking bounded VRAM/RAM eviction & smooth driving pacing:**
   - Replaced blocking `r.host.made.lock()` inside `resource::let_go_idle()` with non-blocking `try_lock()`, moved `host::retire()` outside the global `textures()` mutex, and scaled the rolling pressure window (`8k–16k`), cutting worst-case texture-sweep pauses from `~3000 ms` → `<300 ms`.
   - Coordinated throttled `ListViews` pressure unpinning across `resource::let_go_idle()` and `shadow::let_go_idle()`, keeping `shared_copies` bounded on 16 GB RAM hosts without starving free `pool_tex` slices during mip upgrades.
   - Raised `VICTORY_LATE_WAIT_LISTS=384` and `VICTORY_LIST_IDLE_MOST=384` (eliminating the `22.4 ms` mid-frame `lists in the air` GPU stall), plus `VICTORY_SUBMIT_FRAMES=2`, `VICTORY_SUBMIT_DEPTH=128`, `VICTORY_PORT_CBV_SHADOW=2`, and `VICTORY_TEXTURE_STAGE_MS=12`.

---

## Measured Performance (Real Hardware)

Tested on **AMD Ryzen 5 5600 (6c/12t) + AMD Radeon RX 6800 16 GB + 16 GB DDR4 RAM + Windows 11 x64** (`Series S` profile, `720p → 1080p` AMD FidelityFX **FSR 4.1.2** upscaling + **FSR 3.1.6 Frame Generation**, pre-warmed 88,558-pipeline cache):

| Metric | Before (stock `v2026.11.30.6` on same PC) | After (VIctory-AMD-4K) |
| :--- | :--- | :--- |
| Open-world driving Render FPS (no FG) | `6.5–10.8 fps` | **`12.9–20.7 fps`** (`p50 = 49–68 ms`) |
| Display FPS with AMD FSR 3 Frame Gen | `~18–21 fps` | **`26–41 fps`** (`0` dropped generated frames) |
| Driving 1% low (`p99`) | `1.7–2.9 fps` (`346–571 ms`, spikes up to `3062 ms`) | **`5.4–10.6 fps`** (`94–184 ms`) |
| `VICTORY_THIN` (6 threads total) | `473–750 ms` | **`240–260 ms`** |
| `lists in the air` sync GPU stall | `22.4 ms` | **`0.0 ms`** |
| `read-backs and lists` (`victory-relay`) | `43.5–53.4 ms` | **`0.9–3.7 ms`** |
| Continuous stability | — | **18+ min open-world driving, 0 crashes** |

> *Higher-core CPUs (e.g. Ryzen 7 7800X3D / 9800X3D) and 32 GB RAM scale significantly higher since the RX 6800 stays ~35–55% GPU-busy on a 6-core Ryzen 5 5600.*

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
