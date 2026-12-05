# VIctory-AMD-4K (Инструкция на русском)

> **🇬🇧 [English README → README.md](README.md)**

Форк слоя совместимости Xbox Series X|S (Scarlett) для Windows x64 под **видеокарты AMD Radeon (RDNA2 / RDNA3 / RDNA4)**, переведённый на чистую базу [eikkapine/victory-amd](https://github.com/eikkapine/victory-amd) (`v2026.11.30.6`) с дополнительными оптимизациями CPU-дескрипторов, асинхронных readback-ов текстур и стабильности на ПК с **16 GB ОЗУ**.

> **Политика ассетов и лицензия:** репозиторий не содержит файлов игры, исполняемых файлов игры или проприетарных ассетов — всё работает только с вашими локальными файлами. Лицензия **GPL-3.0-or-later** ([LICENSE](LICENSE)).

---

## Что улучшено поверх `eikkapine/victory-amd` (Waves 14–34 + Native Leap)

1. **Ускорение CPU-потоков и дескрипторов (`O(1)` `FrameTableCache`, zero-alloc `State::tables`/`bind`):**
   - Кросс-кадровый lock-free `ListViews` + **пер-поточный TLS `FrameTableCache` с O(1) поколениями слэбов (без `HashMap::retain`) + 64-шардовый L2.5 кэш + Stage-Union дедупликация**.
   - **8-way cache-line PLRU MRU**, **stage-aware `VICTORY_W33_STAGE_SRV_FAST=1`**, **4-record SSE4.2 fused read+hash**, **быстрый выход `bind_dirty == 0` в `State::bind`**, LPT-планировщик `VICTORY_THIN`, `VICTORY_PREFIX_STREAM=1`, lock-free `watch.rs` и single-pass `land.rs`.
   - **Интернинг Root Signature**, `Rec::raw()`, dirty-bit фильтр, O(1) пропуск пустых прелюдий, no-op `SetThreadGroupAffinity`, `dstorage` `BELOW_NORMAL` 4t и opt-in `VICTORY_TITLE_FPS=40|60`.
2. **GPU (RX 6800), кодогенерация `victory-shader` и стабильность (`TRANSLATOR_VERSION=5`, `VSH3` + шардированный `.plib`):**
   - Сужение **Enhanced Barriers** (74.5% барьеров `+0x490` выведены из `SYNC_ALL`, split-group `+0x490`, scoped Enhanced Buffer Barriers, `VICTORY_JOIN_BARRIERS=1`).
   - Убито `109.9 с` зависание компилятора `amdxc64.dll` (`39f0e9aeb156a61c`), закрыт RDNA3/streaming PageFault нерезидентных текстур (#11) и включён **Retail DRED** (работает на обычной Win11 без `D3D12SDKLayers.dll`).
   - **Оптимизации DXIL:** вырез `t255` (`SLOT_STRIDES`) в 94.7% COs, элизия `VIEW_LIMIT`, 0-ULP `FMad(46)`, кап кросс-блочного `REUSE`, склейка `guard`-блоков, `rdna::PKRTZ` и шардированный `.plib` (`STORE_LATER=1`).
3. **Память под 16 GB RAM / 16 GB VRAM (0 OOM на Win11 16 GB RAM):**
   - **2 MiB Tier-2 Tiled Texture Pool** (`VICTORY_TILED_POOL=1`: `~2.26 GB` экономии VRAM) + **GPU Compute Detiler (`gpudetile.rs`, `cs_5_1`)**.
   - **Исключение Pool-4 `op2` + `OP2_HOT_SLABS` LRU** (`−2.1 GB` Shared RAM), фикс Frame-1 утечки `sh_cp[2]` (`426 MB → 11 MB`), компакция Zone 0+1 `HostHeap`, ленивый `VirtualAlloc`, RT-off `NullMemory` и асинхронный `texback`.
4. **Нативный DXR 1.1 Hardware Ray Tracing (`VICTORY_RT_MODE=hw`, opt-in):**
   - **64/64 RT-шейдеров подняты в SM 6.6 / DXIL 1.6 `RayQuery` (`hw_v3`, `0/64` `SLOT_MEMORY`)** с `6.5×` `ACCEPT_FIRST_HIT`, прямым `Proceed`, пулом `RayQuery`-хендлов и CSE-барьером.
   - **Async Compute Queue `Q[3]`** выносит `RTAS_UNPACK` + `BuildBLAS` + `CompactBLAS` (`0 B` Host RAM), `MADE=0` в игре (19 067 обычных шейдеров переиспользуют кэш RT-OFF), `0` `VirtualQuery`/кадр и **`19.9–21.1` реальных FPS (`0` TDR)** на RX 6800.
5. **Архитектура Native Leap (opt-in флаги под RDNA2/3/4 SAM/ReBAR, по умолчанию OFF `0`):**
   - **`VICTORY_GPU_DESC_RELOC=1`**: `cs_5_1` **GPU-релокатор дескрипторов**, пишущий 32B `s#` напрямую в VRAM `ID3D12DescriptorHeap` (`0.03–0.05 мс` на 50k дескрипторов; `28–39k` слотов/кадр на GPU с zero-`shadow::find` путём).
   - **`VICTORY_REBAR_POOL4=1` и `VICTORY_REBAR_DETILE=1`**: **ReBAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`, `498 ГБ/с` чтение с GPU — в `35×` быстрее L0 Shared RAM)** для Pool-4 `Op-2` (`256 MiB` слэбы с асинхронным прогревом, `−1.1…1.5 ГБ` RAM+VRAM) и `32 MiB` кольца `gpudetile`.
   - **`VICTORY_POOL2_ALIAS=1`**: единый `5/4` Tier-2 `DEFAULT` хип (`371 MiB`) с алиасингом ~290 RT/UAV/DS текстур через Enhanced `DISCARD`-барьеры (`−115…144 MiB` VRAM).
   - **`VICTORY_DIRECT_COM=1|all`**: **Direct-to-COM `ID3D12GraphicsCommandList`** запись с потоков игры мимо `VICTORY_THIN` со строгим FIFO `behind`.
   - **`VICTORY_PORT_CBV=0` + `VICTORY_NATIVE_CBV_256=1`**: 7 байт-верифицированных 256B CBV-патчей + `shadow_mode=2` нативные CBV без raw-twin (однократный прогрев: `VICTORY_PORT_CBV=0 VICTORY_SCALAR_SPLITS=0 victory warm --used`).

---

## Измеренные результаты (Wave 33 / Wave 34 + Native Leap)

Железо теста: **AMD Ryzen 5 5600 (6c/12t) + AMD Radeon RX 6800 16 GB (SAM/ReBAR ON) + 16 GB DDR4 + Windows 11 x64** (`Series S`, FSR 4.1.2 `720p → 1080p` + FSR 3.1.6 Frame Generation):

- **RT-OFF (без FG, `LAST_20S`):** **`24.1 render FPS`** (`avg 41.54 ms`, `p99 69.32 ms`, `s100=0`, **`26.3%` кадров `<33.3 ms`**; было `6.5–10.8 fps`), с FSR 3 FG **`48–58+ display FPS`**.
- **HWRT (`VICTORY_RT_MODE=hw`, без FG):** **`19.9–21.1 render FPS`** (`avg 47.4–50.3 ms`, **`17.2%` кадров `<33.3 ms`**, `0` TDR), с FSR 3 FG **`38–42+ display FPS`**.
- **Память (`16 GB` ОЗУ, `0` OOM):** `VRAM 9.3–9.8 GB`, `Shared 1.2–1.7 GB` (с ReBAR+Pool2 до `7.8–8.9 GB` VRAM, `0 B` Host RAM под BVH).
- **Быстрая сборка для разработки:** `cargo build --profile dev-fast --locked --bin victory` (`~31 с` инкрементально), финальный релиз `cargo build --release --locked --bin victory` (`3m 44s`, `0` ворнингов, `asset policy: 341 files ok`).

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
