# VIctory-AMD-4K

> **🇷🇺 [Полная инструкция по установке и запуску на русском языке → README.ru.md](README.ru.md)**

A community **GDK compatibility layer** and **AMD RDNA2/RDNA3/RDNA4 shader recompiler** fork of [Marvisak/VIctory](https://github.com/Marvisak/VIctory) focused on running an Xbox Series X|S (Scarlett) title natively on Windows x64 (`d3d12_xs` → host D3D12, `xgameruntime` HLE) on **AMD Radeon GPUs** — including **mid-range 6-core / 16 GB RAM PCs** — with a **one-click AMD launcher (`Play-AMD.cmd`)** and an **in-game `F1` settings menu**.

> **Asset Policy & License:** **This repository contains no game files, executables, shaders, or proprietary assets.** Everything runs from files supplied locally by the user. Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); see [docs/asset-policy.md](docs/asset-policy.md). Not affiliated with or endorsed by any game developer or publisher.

---

## Quick Jump
- [🇬🇧 Easy Step-by-Step Installation (For Beginners)](#-easy-step-by-step-installation-for-beginners)
- [🇷🇺 Пошаговая установка для новичков](#-пошаговая-установка-для-новичков)
- [🎮 Controls & Launcher Presets (`Play-AMD.cmd`)](#-controls--launcher-presets-play-amdcmd)
- [🛠️ Troubleshooting / Частые проблемы](#️-troubleshooting--частые-проблемы)
- [📊 Measured Performance & PortWatch VI Progress](#-measured-performance--portwatch-vi-progress)
- [⚙️ Architecture & Optimizations](#️-architecture--optimizations)

---

## 🇬🇧 Easy Step-by-Step Installation (For Beginners)

Follow these steps **in order**. You only need to install the 3 free tools once.

### What You Need
- **OS:** Windows 10 or Windows 11 (64-bit)
- **GPU:** AMD Radeon **RX 6000 / 7000 / 9000** (RDNA2/3/4 with DirectX 12 Shader Model 6.6 + Mesh Shaders, up-to-date AMD Adrenalin drivers; **12–16 GB VRAM** recommended; enable **Smart Access Memory / ReBAR** in BIOS if available)
- **CPU:** Any 64-bit CPU with **AVX2** (6 cores / 12 threads or higher recommended)
- **RAM:** **16 GB minimum** *(if you have 16 GB RAM, make sure Windows has a 16–24 GB pagefile on an SSD and close browser tabs before playing)*
- **Game files:** Your own local copy of the Xbox Series X game folder containing `game_scarlett_master.exe` *(not included here)*

---

### Step 1 — Install 3 Free Tools (One-Time Setup)

1. **Git for Windows** — download and install from [git-scm.com/download/win](https://git-scm.com/download/win) *(click Next → Next → Install with default options)*.
2. **Visual Studio Build Tools (C++ compiler)** — download from [visualstudio.microsoft.com/visual-cpp-build-tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/):
   - Run the installer.
   - Check the box **"Desktop development with C++"** (make sure **MSVC v143 C++ x64/x86 build tools** and **Windows 10/11 SDK** are checked on the right).
   - Click **Install** and wait until it finishes.
3. **Rust (`rustup`)** — download from [rustup.rs](https://rustup.rs/):
   - Run `rustup-init.exe`.
   - When asked, press **`1`** and hit **Enter** (default installation).
   - Wait until it says `Rust is installed now. Great!`, then **close the window**.

---

### Step 2 — Download & Build VIctory-AMD-4K

1. Press **Win + X** → open **Terminal** (or **PowerShell**).
2. Copy and paste these commands one by one (press **Enter** after each):

```powershell
cd C:\
git clone https://github.com/elaboratecl/VIctory-AMD-4K.git
cd C:\VIctory-AMD-4K
cargo build --release --locked -p victory
```

> **Note:**
> - `rust-toolchain.toml` automatically downloads the exact Rust version (`1.98.1`) on the first run.
> - The first compile takes **~5–10 minutes**. Wait until you see `Finished 'release' profile ...` with no red `error:` lines.
> - To **update** to newer commits later, simply run inside `C:\VIctory-AMD-4K`:
>   ```powershell
>   git pull
>   cargo build --release --locked -p victory
>   ```

---

### Step 3 — Point the Launcher to Your Game Folder

`Play-AMD.cmd` automatically searches common folders (`Downloads` and top-level folders on all drives) for `game_scarlett_master.exe`.

If you want to set the path explicitly (recommended):
1. Open the `C:\VIctory-AMD-4K` folder in File Explorer.
2. Create a new text file named **`game_dir.txt`**.
3. Open `game_dir.txt`, paste **only the folder path** that contains `game_scarlett_master.exe` on line 1, and save it. Example:
   ```text
   D:\Games\GTA6.Xbox
   ```

---

### Step 4 — Pre-Compile Shaders *(Optional, Strongly Recommended)*

Running this once prevents heavy stutters in gameplay (keeps gameplay at `0` live shader compiles):

```powershell
cd C:\VIctory-AMD-4K
.\target\release\victory.exe shaders "D:\Games\GTA6.Xbox\shaders.rpf"
.\target\release\victory.exe warm --used
```
*(Replace `D:\Games\GTA6.Xbox` with your actual game folder path. If you skip this, shaders still compile and cache automatically in `%LOCALAPPDATA%\victory` on your first playthrough.)*

---

### Step 5 — Launch the Game (`Play-AMD.cmd`)

1. Open `C:\VIctory-AMD-4K` and **double-click `Play-AMD.cmd`**.
2. First time: press **`C`** to verify your AMD GPU, RAM, binary, and game folder are all detected cleanly.
3. Choose a preset **`1`–`8`** (for example **`1`** for balanced Series X `1080p → 1440p`, **`2`** for sharp Native `1440p`, or **`6`** for faster Series S `720p → 1080p`).
4. Wait ~1–2 minutes on the first visit to a new scene while the local disk texture cache warms up (foliage/trees stream in and stay cached for future runs).

---

## 🇷🇺 Пошаговая установка для новичков

Выполняй шаги **строго по порядку**. Первые 3 программы ставятся **один раз**.

### Что понадобится
- **Система:** Windows 10 или Windows 11 (64-бит)
- **Видеокарта:** AMD Radeon **RX 6000 / 7000 / 9000** (RDNA2/3/4, свежие драйверы AMD Adrenalin; желательно **12–16 ГБ видеопамяти** и включённый **ReBAR / Smart Access Memory** в BIOS)
- **Процессор:** любой 64-битный CPU с поддержкой **AVX2** (рекомендуется от 6 ядер / 12 потоков)
- **Оперативная память:** минимум **16 ГБ ОЗУ** *(при 16 ГБ обязательно оставь файл подкачки Windows на SSD от 16–24 ГБ и закрой браузер перед игрой)*
- **Файлы игры:** твоя локальная папка с Xbox Series X файлами, внутри которой лежит `game_scarlett_master.exe` *(в репозитории файлов игры нет)*

---

### Шаг 1 — Установи 3 бесплатные программы (один раз)

1. **Git** — скачай и установи с [git-scm.com/download/win](https://git-scm.com/download/win) *(везде жми Next → Install)*.
2. **Visual Studio Build Tools (компилятор C++)** — скачай с [visualstudio.microsoft.com/visual-cpp-build-tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/):
   - Запусти установщик.
   - Поставь галочку **«Разработка классических приложений на C++»** (*Desktop development with C++*). Справа должны быть отмечены **MSVC v143** и **Windows 10/11 SDK**.
   - Нажми **Установить** и дождись окончания.
3. **Rust (`rustup`)** — скачай с [rustup.rs](https://rustup.rs/):
   - Запусти `rustup-init.exe`.
   - В чёрном окне нажми **`1`** и **Enter**.
   - Дождись надписи `Rust is installed now. Great!` и **закрой окно**.

---

### Шаг 2 — Скачай и собери проект

1. Нажми **Win + X** → открой **Терминал** (или **PowerShell**).
2. Вводи команды по очереди (после каждой жми **Enter**):

```powershell
cd C:\
git clone https://github.com/elaboratecl/VIctory-AMD-4K.git
cd C:\VIctory-AMD-4K
cargo build --release --locked -p victory
```

> **Важно:**
> - Нужная версия Rust (`1.98.1`) скачается сама автоматически благодаря `rust-toolchain.toml`.
> - Первая сборка займёт **5–10 минут**. Не закрывай окно, пока не появится зелёная строка `Finished 'release' profile ...`.
> - **Как обновляться потом** (когда выходят новые коммиты):
>   ```powershell
>   cd C:\VIctory-AMD-4K
>   git pull
>   cargo build --release --locked -p victory
>   ```

---

### Шаг 3 — Укажи папку с игрой

Лаунчер `Play-AMD.cmd` сам ищет `game_scarlett_master.exe` в `Загрузках` и корневых папках дисков. Чтобы не зависеть от автопоиска:
1. Зайди в папку `C:\VIctory-AMD-4K`.
2. Создай там обычный текстовый файл **`game_dir.txt`**.
3. Открой его и впиши **в первую строку только путь к папке**, где лежит `game_scarlett_master.exe`. Пример:
   ```text
   D:\Games\GTA6.Xbox
   ```
4. Сохрани файл.

---

### Шаг 4 — Прогрев кэша шейдеров *(по желанию, но сильно убирает фризы)*

```powershell
cd C:\VIctory-AMD-4K
.\target\release\victory.exe shaders "D:\Games\GTA6.Xbox\shaders.rpf"
.\target\release\victory.exe warm --used
```
*(Подставь свой путь вместо `D:\Games\GTA6.Xbox`. Если пропустить этот шаг — шейдеры всё равно скомпилируются и сохранятся в `%LOCALAPPDATA%\victory` при первом запуске.)*

---

### Шаг 5 — Запусти игру в один клик (`Play-AMD.cmd`)

1. Открой папку `C:\VIctory-AMD-4K` и **дважды кликни по `Play-AMD.cmd`**.
2. В первый раз нажми **`C`** — лаунчер проверит видеокарту AMD, ОЗУ, собранный `victory.exe` и путь к игре.
3. Выбери нужный пресет клавишей **`1`–`8`**:
   - **`1`** — Series X `1080p → 1440p` *(оптимальный баланс для RX 6800)*
   - **`2`** — Series X нативные `2K (2560×1440)` *(самая чёткая картинка в 1440p)*
   - **`5`** — Series X нативные `4K (3840×2160)`
   - **`6`** — Series S `720p → 1080p` *(максимум FPS при чистой картинке без шлейфов)*
   - **`7` / `8`** — Series S `626p / 540p → 1080p` *(для самых слабых видеокарт AMD)*
4. При первом входе в новую локацию дай игре 1–2 минуты догрузить листву и текстуры в дисковый кэш — дальше они будут грузиться мгновенно.

---

## 🎮 Controls & Launcher Presets (`Play-AMD.cmd`)

### Launcher Menu (`Play-AMD.cmd`)
| Key | Preset / Action | Best For |
|---|---|---|
| `1` | **Series X: `1080p → 1440p` SDR** | Recommended balanced preset for RX 6800 16 GB |
| `2` | **Series X: Native `2560×1440` (2K)** | Sharpest 1440p picture |
| `3` / `4` | **Series X: `900p` / `720p → 1440p`** | Lighter GPU load while keeping Series X assets |
| `5` | **Series X: Native `4K` (`3840×2160`)** | Stock 4K output |
| `6` | **Series S: `720p → 1080p` (Stock)** | Highest FPS with clean TAA2 resolve (no ghosting) |
| `7` / `8` | **Series S: `626p` / `540p → 1080p`** | Fastest sub-720p modes for entry-level AMD GPUs |
| `L` | Launch with saved settings | Uses `victory-amd-settings.txt` (shared with `F1` menu) |
| `S` | Edit saved AMD settings | Interactive console/resolution/lighting editor |
| `C` | System & config check | Verifies GPU, RAM, binary, and `game_dir.txt` |

### In-Game Controls
- **Gamepad (Xbox / DualSense via DS4Windows or Steam):** works natively.
- **PC Mouse Camera:** press **`F8`** or **Middle Mouse Button (MMB)** to toggle mouse look (`LMB` = `RT`, `RMB` = `LT`).
- **`F1` Settings Overlay:** opens the in-game AMD settings menu (profile, resolution, FPS cap, ambient light, exposure, VRAM headroom). Changes are saved to `victory-amd-settings.txt`.
- **Automatic Save Backups:** `Play-AMD.cmd` automatically creates SHA-256 verified backups of `%LOCALAPPDATA%\victory\data\7952987A` every 6 hours into `%USERPROFILE%\victory-save-backups`.

*(Advanced users can still launch directly with `.\launch_gta6.cmd` or edit [victory_live.cfg](victory_live.cfg) for 1-second hot-reload tuning without restarting.)*

---

## 🛠️ Troubleshooting / Частые проблемы

- **`linker 'link.exe' not found` during `cargo build`**
  - **EN:** Install Visual Studio Build Tools with **"Desktop development with C++"** + Windows 10/11 SDK, then close and reopen PowerShell.
  - **RU:** Не установлен C++ компилятор из Шага 1. Доустанови в Visual Studio Build Tools компонент **«Разработка классических приложений на C++»** + Windows SDK и перезапусти PowerShell.
- **`Game folder not found!`**
  - **EN:** Create `game_dir.txt` in the repo root and put the exact path to the folder containing `game_scarlett_master.exe` on line 1. Run `Play-AMD.cmd` → press `C` to check.
  - **RU:** Создай файл `game_dir.txt` в корне папки проекта и впиши туда путь к папке с `game_scarlett_master.exe` на 1-й строке. Проверь кнопкой `C` в `Play-AMD.cmd`.
- **`Binary not found at target\release\victory.exe`**
  - **EN:** You haven't built the project yet — run `cargo build --release --locked -p victory` first.
  - **RU:** Ты ещё не собрал проект — выполни команду `cargo build --release --locked -p victory` из Шага 2.
- **Foliage / trees look bare for 1–2 minutes after loading a save**
  - **EN:** Normal on first visit to an area while the texture queue catches up and populates the local disk mip cache; foliage streams in automatically.
  - **RU:** Это нормально при первом заходе в сцену, пока очередь текстур заполняет дисковый кэш — через 1–2 минуты вся листва прогружается.
- **Out-of-memory crash on 16 GB RAM**
  - **EN:** Close browsers/Discord/overlays and ensure a 16–24 GB Windows pagefile is enabled on an SSD.
  - **RU:** Закрой браузер/Discord и проверь, что на SSD включён файл подкачки Windows (16–24 ГБ).

---

## 📊 Measured Performance & PortWatch VI Progress

Tested on real mid-range hardware (**AMD Ryzen 5 5600 6c/12t · Radeon RX 6800 16 GB · 16 GB RAM · Windows 11 x64**, boat scene, RT off, no Frame Generation):

| Profile | Measured FPS | Frame Time | GPU Active (`stamps`) | Bottleneck |
|---|---:|---:|---:|---|
| **Series S `720p → 1080p`** *(Preset `6`, Stage 19b)* | **16.0–18.8 FPS** | **53.1–64.0 ms** | `37.0–38.3 ms` (`66–71%` GPU) | CPU-bound (6-core submit + recording) |
| **Series X Native `1440p` (2K)** *(Preset `2`, Stage 19b)* | **13.9–15.0 FPS** | **66.5–71.7 ms** | `56.8–59.5 ms` (`91–98%` GPU) | GPU-bound on RX 6800 (`6 450` draws/fr) |
| **Series X Native `4K`** *(Preset `5`)* | **13.0–16.1 FPS** | **62–78 ms** | — | Mixed CPU/GPU |

### PortWatch VI Breakdown (~73–79% Self-Reported)

Evaluated against the [PortWatch VI](https://portwatch-vi.xyz/) two-part scale (`0–50%` Getting in + `50–100%` Playing well):

| Track (Weight) | Status | Measured Evidence (R5 5600 · RX 6800 16 GB · 16 GB RAM) |
|---|---|---|
| **Getting in (`50.0 pts`)** | **Playable (`50.0`)** | Boots cleanly, menus/intro at 30–600+ FPS, saves & SHA-256 backups persist, full 3D gameplay with gamepad + PC mouse camera (`F8` / MMB) + in-game `F1` menu. |
| **Story progress (`17.5 pts`)** | **First missions (`4.4`)** | Opening cutscene, prison cellblock, yard/hallway, bank robbery prologue cleared, boat & open-world beach/city traversal reached. |
| **Rendering (`12.5 pts`)** | **Lit, minor/moderate glitches (`6.3–9.4`)** | Bank robbery whiteout fixed, indoor lamps restored, Series S `720p` ghosting fixed (routed to clean `CS_TAA2_Resolve`), HDR/TAA/Bloom & 3D fog NaN scrubbers, violet probe filter, BCPack BC7 rotation fix. RT GI off by default. |
| **Performance (`10.0 pts`)** | **14–19 FPS (`~5.0–5.8`)** | `16.0–18.8 fps` (`53–64 ms`) in Series S 720p and `13.9–15.0 fps` (`66–72 ms`, `91–98%` GPU) in Series X 1440p after Stages 16–20 `xperf`-guided CPU scalping (no Frame Generation). |
| **Stability (`10.0 pts`)** | **Stable (`8.0–10.0`)** | Zero D3D12 TDRs across 10+ minute sessions; 16 GB RAM pagefile cliff and commit OOMs resolved via staging cap, idle list trim, and balanced 16 GB VRAM budgets. |

---

## ⚙️ Architecture & Optimizations

Built as a native Rust (`victory-hle`, `victory-gpu`, `victory-shader`, `victory-formats`) Xbox Series X|S → Windows D3D12 translation layer implementing `d3d12_xs` command translation, `xgameruntime` / GDK HLE shims, and an RDNA2-to-DXIL shader recompiler.

### 1. Renderer Ports & `xperf`-Guided 6-Core CPU Pipeline (Stages 16–20)
- **Renderer Ports 1, 2, 5, 6, 7**: In-place constants heap (185 MB zero-copy), 7/7 patched descriptor-table store sites, direct CBV patching, shared-lock fault opening, and write journal.
- **Descriptor & Recording Hot Path (Stages 16–20)**:
  - Batched `ID3D12Device::CopyDescriptors` (`DescriptorCopyBatch`) in `State::tables` (cut `D3D12.dll` overhead by `-88%`).
  - Fused single-lookup `make_listed_step` + 32k-slot thread-local `ListViews` cache + stack header capture + O(1) monotonic table cursors.
  - Per-list dynamic slot ownership (`dynamic_keep`) + lock-free `KEEP_TLS` / `REFRESH_TLS` caches + 32 KiB `kept_any` bitset skipping the 21 MB per-slot mutex array.
  - Single-pass fused `watch::ask_once` (halving write-watch thread-pool barriers from `42 → 21` per frame) + O(1) `FOUND_CELLS` shadow cache without redundant `mfence`.
- **Helper Priority & Copy-Queue Relay**: `VICTORY_HELPER_PRIORITY=1`, `VICTORY_CARD_STEPS=2`, `VICTORY_RELAY=2`, AVX2 memory diff/merge, Enhanced Global Barriers (`ID3D12GraphicsCommandList7`).

### 2. 16 GB RAM & 16 GB VRAM Management
- Hard-capped `pool::STAGING` RAM blocks (64 MiB), idle command-list pool trim, `VICTORY_PIPELINE_LOW_MEMORY=1`, balanced 16 GB VRAM mirror budgets.
- `VICTORY_TEXTURE_POOL=1` (16 MiB placed texture pool), RAM-capped `VICTORY_TEXTURE_STORE` disk mip cache (`VICTORY_HELD_LEVELS=1`), BCPack BC7 mode 4/5 rotation fix.

### 3. Lighting, Exposure, Series S TAA2 & Hot-Reload
- Series S `720p/626p/540p` cleanly routed through GTA 6's `CS_TAA2_Resolve` (fixes broken Xbox FSR 4 ghosting on PC AMD drivers).
- Automatic GPU `PS_CalculateExposure` EV clamp, progressive daylight-only bias, HDR/TAA/Bloom & 3D fog NaN scrubbers, violet probe filter, and live 1-second hot-reload via [victory_live.cfg](victory_live.cfg).

---

## Credits

This fork builds directly on the open-source VIctory ecosystem (history preserved and upstream authors credited in commit messages):

- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)** — original compatibility layer (loader, Xbox/GDK HLE, D3D12 backend, DXIL shader recompiler).
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)** — renderer ports 1–7, threading/relay architecture, `VICTORY_TEXTURE_LOOK_MS`, `VICTORY_PORT_CONSTANTS_ORDER`, idle pool trim (`#255`), persistent disk texture store.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)** — readback pool (`#1340`), alias pin (`#1336`), split-table slots (`#1320`), `make.rs` unwind safety (`#1353`), `HostHeap` dynamic slot ID (`#1324`), `VICTORY_RAW_VIEW_CLAMP` (`#1266`), BCPack BC7 rotation fix (`#3111`).
- **[trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)** — launcher & F1 menu architecture, async `texback` writer (PR `#7`), native mouse device (PR `#9`), `VICTORY_HELPER_PRIORITY` (PR `#22`), violet probe filter (PR `#29`), RT-only compute skip lists.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)** — `VICTORY_AMBIENT_REFLECT` (`3b18355`), page-guard fixes.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)**, **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**, **[JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd)**, **[uiliannn/VItoriaBr](https://github.com/uiliannn/VItoriaBr)** — AMD tuning, ambient light, sparse texture work, and benchmarking references.

## License

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE) and [docs/asset-policy.md](docs/asset-policy.md).
