# VIctory-AMD-4K (Инструкция на русском)

> **🇬🇧 [English README → README.md](README.md)**

Форк слоя совместимости Xbox Series X|S (Scarlett) для Windows x64 под **видеокарты AMD Radeon (RDNA2 / RDNA3 / RDNA4)**, переведённый на чистую базу [eikkapine/victory-amd](https://github.com/eikkapine/victory-amd) (`v2026.11.30.6`) с дополнительными оптимизациями CPU-дескрипторов, асинхронных readback-ов текстур и стабильности на ПК с **16 GB ОЗУ**.

> **Политика ассетов и лицензия:** репозиторий не содержит файлов игры, исполняемых файлов игры или проприетарных ассетов — всё работает только с вашими локальными файлами. Лицензия **GPL-3.0-or-later** ([LICENSE](LICENSE)).

---

## Что улучшено поверх `eikkapine/victory-amd` (Waves 14–30)

1. **Ускорение CPU-потоков и дескрипторов (`VICTORY_THIN` `470–750 ms` → `130–141 ms`, `State::tables` −40.8%):**
   - Кросс-кадровый lock-free `ListViews` + **пер-поточный TLS `FrameTableCache` + 64-шардовый L2.5 кэш + Stage-Union дедупликация + O(1) обход некэшируемых таблиц** (`58–63%` hit rate).
   - **Интернинг Root Signature**, `Rec::raw()`, dirty-bit фильтр fixed-function состояния, O(1) пропуск пустых прелюдий и `Flight`-аллокатор прелюдий.
   - Чистый no-op хук `SetThreadGroupAffinity` (открывает все логические ядра для 8 воркеров RAGE без поломки `SetProcessDefaultCpuSets`), `dstorage` `BELOW_NORMAL` 4t и opt-in разлок `VICTORY_TITLE_FPS=40|60`.
2. **GPU (RX 6800) и кодогенерация `victory-shader` (`TRANSLATOR_VERSION=5`, `VSH3` + шардированный `.plib`):**
   - Сужение **Enhanced Barriers** (74.5% барьеров `+0x490` выведены из `SYNC_ALL`, split-group `+0x490`, scoped Enhanced Buffer Barriers в `place.rs`/`send.rs`, `VICTORY_JOIN_BARRIERS=1`).
   - Lock-free `clamp_fast` PSO в `indirect/batch.rs`, ленивый `card_hash` (`37.9 → 1.1/f`, −97%), `GATHER_FILLS` CS в `card_steps.rs` и idle-gated `awake.rs`.
   - **Оптимизации DXIL:** вырез мёртвой ветки `t255` (`SLOT_STRIDES`) в 94.7% COs, элизия `VIEW_LIMIT` clamp, 0-ULP RDNA2 `FMad(46)` нормализация вершин, кап кросс-блочного `REUSE` против VGPR-спиллов, склейка `guard`-блоков (с защитой PS-производных), `rdna::PKRTZ` и асинхронный шардированный `.plib` (`STORE_LATER=1`).
3. **Память под 16 GB RAM / 16 GB VRAM (0 OOM на Win11 16 GB RAM):**
   - **2 MiB Tier-2 Tiled Texture Pool** (`VICTORY_TILED_POOL=1`: экономит `~2.26 GB` неиспользуемых мипов 2K/4K текстур при `0` steady `UpdateTileMappings`) + **GPU Compute Detiler (`gpudetile.rs`, `cs_5_1`)**.
   - Убита Frame-1 утечка `sh_cp[2]` (`LazyPieces`: `426 MB → 11 MB` RAM), компакция Zone 0+1 `HostHeap`, ленивый `VirtualAlloc` в `ApuAlloc`/`XApuConnect`, RT-off `NullMemory` (`−20 MiB` VRAM / `−20 MiB` RAM) и асинхронный `texback`.
4. **Экспериментальный нативный DXR 1.1 Hardware Ray Tracing (`VICTORY_RT_MODE=hw`, opt-in):**
   - Перехват всех 7 импортов `XboxBvhBuilder.dll`, распаковка кастомных форматов Rockstar (`vfmt=16`, `ifmt=53`, `bit15`) через `RTAS_UNPACK_HLSL` -> нативные `BuildRaytracingAccelerationStructure` + `CopyRTAS(COMPACT)` в `576–640 MiB` GPU-only `DEFAULT` sub-heap (`0 B` Host RAM), GPU-патчер TLAS и лифтер `bvh_lift.rs` в DXIL 1.6 `RayQuery`.
   - Уже заходит в открытый мир на RX 6800 (`1,207` живых BLAS, `5` TLAS, `538.6/640 MiB` sub-heap, `vram_mb=7,939 MiB`); дожим покрытия 64/64 шейдеров и стабильности в процессе (по умолчанию `VICTORY_RT_MODE=off`).

---

## Измеренные результаты (Wave 30)

Железо теста: **AMD Ryzen 5 5600 (6c/12t) + AMD Radeon RX 6800 16 GB + 16 GB DDR4 + Windows 11 x64** (`Series S`, FSR 4.1.2 `720p → 1080p` + FSR 3.1.6 Frame Generation, `VICTORY_RT_MODE=off`):

- **Мир без FG (`WORLD_ALL` медиана):** **`32.1 render FPS`** (`p50 = 31.17 ms`, `avg = 37.98 ms`; было `6.5–10.8 fps`).
- **Разлок `VICTORY_TITLE_FPS=60` (`LAST_30S`, без FG):** **`26.7 render FPS`** (`avg = 37.48 ms`, `p25 = 29.77 ms`, **`32.8%` кадров `<33.33 ms`**, `p95 = 52.62 ms`).
- **С AMD FSR 3 Frame Generation:** **`52–67 display FPS`** (`2.00×`, `0` пропущенных кадров).
- **Память и тесты:** `vram_mb = 8.15 GB`, `sh_cp[2] = 11 MB`, **`0` OOM на 16 GB RAM**, **`1,210` автотестов (0 ошибок, 0 предупреждений)**.

> *После обновления с более старых сборок нажмите один раз **Warm Shaders** (`TRANSLATOR_VERSION=5`, формат кэша `VSH3` + шардированный `.plib`).*

---

## Требования

- **Видеокарта:** AMD Radeon **RX 6000 / 7000 / 9000** (RDNA2/3/4, DX12 SM 6.6 + Mesh Shaders, свежий AMD Adrenalin; желательно 16 GB VRAM и включённый SAM/ReBAR). NVIDIA и Intel не поддерживаются.
- **Процессор:** x86_64 с AVX2 (от 6 ядер / 12 потоков).
- **ОЗУ:** от **16 GB** (обязательно файл подкачки на SSD, управляемый системой; 32 GB рекомендуется).
- **ОС:** Windows 10 / Windows 11 (64-bit).

---

## Сборка из исходников и запуск

1. **Установите 3 бесплатных инструмента (один раз):**
   - [Git for Windows](https://git-scm.com/download/win)
   - [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) — галочка **«Разработка классических приложений на C++»** (MSVC x64 + Windows 10/11 SDK)
   - [Rust (`rustup`)](https://rustup.rs/) — нужная версия компилятора (`1.98.1`) подтянется сама из `rust-toolchain.toml`.
2. **Склонируйте и соберите:**
   ```powershell
   git clone https://github.com/elaboratecl/VIctory-AMD-4K.git
   cd VIctory-AMD-4K
   cargo build --release --locked --bin victory
   ```
3. **Разложите лаунчер ВНЕ git-репозитория** *(обязательно по `asset-policy`: `victory.exe` не запускает кэш внутри папки с `.victory-root`)*:
   - Создайте отдельную папку на SSD, например `C:\VIctory-Launcher\`.
   - Скопируйте туда `target\release\victory.exe`, `release\VIctory Launcher.cmd` и `release\VIctory.ps1`.
   - При желании положите рядом `D3D12\D3D12Core.dll` (Agility SDK) и `fidelityfx\` (DLL для AMD FSR 4 / FSR 3 FrameGen).
4. **Запуск:**
   - Запустите `VIctory Launcher.cmd`.
   - Нажмите `...` рядом с **Game folder** и укажите свою локальную папку с `game_scarlett_master.exe` и `MicrosoftGame.config`.
   - Один раз нажмите **Warm Shaders** и дождитесь завершения обоих шагов, затем жмите **PLAY**.

---

## Управление

- `F3` — оверлей FPS и статистики
- `F11` или `Alt+Enter` — переключение borderless fullscreen
- `F2` или `` ` `` — вкл/выкл обзор мышью (`Esc` освобождает курсор)
- `F` — сесть/выйти из транспорта (`W`/`S` газ и тормоз, ПКМ прицел, ЛКМ стрельба, колёсико — колесо оружия)
- Геймпады Xbox (XInput) работают напрямую; DualSense/DS4 — через DS4Windows в режиме Xbox.

---

## Архив старой ветки

Предыдущая ветка на базе `AvatarManz` (`Stage 61` + PR #5/#6) сохранена целиком в ветке [`archive/avatarmanz-stage61`](../../tree/archive/avatarmanz-stage61).
