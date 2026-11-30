# VIctory-AMD-4K (Инструкция на русском)

> **🇬🇧 [English README → README.md](README.md)**

Форк слоя совместимости Xbox Series X|S (Scarlett) для Windows x64 под **видеокарты AMD Radeon (RDNA2 / RDNA3 / RDNA4)**, переведённый на чистую базу [eikkapine/victory-amd](https://github.com/eikkapine/victory-amd) (`v2026.11.30.6`) с дополнительными оптимизациями CPU-дескрипторов, асинхронных readback-ов текстур и стабильности на ПК с **16 GB ОЗУ**.

> **Политика ассетов и лицензия:** репозиторий не содержит файлов игры, исполняемых файлов игры или проприетарных ассетов — всё работает только с вашими локальными файлами. Лицензия **GPL-3.0-or-later** ([LICENSE](LICENSE)).

---

## Что улучшено поверх `eikkapine/victory-amd`

Все изменения **без потери качества картинки** (`crates/victory-shader/` не менялся, прогретый кэш пайплайнов полностью совместим):

1. **Починен `VICTORY_RAW_MOVE_AMD=1` под актуальный `D3D12Core.dll`:** убрана ложная блокировка патча дескрипторов при обратном порядке адресов пробного буфера (`0.0 null`, убрано ~800+ нулевых raw-view за кадр).
2. **Кросс-кадровый lock-free кэш `ListViews` (`65 536` слотов):**
   - Кэш живёт между списками и кадрами без полных сбросов по `FORGET_GEN` и `BUFFERS_REMOVED` (`clears/frame`: `7.6–8.7` → `0.0–0.8`).
   - Точечная lock-free валидация (`is_view_live()` + `Shadow::is_removed()`), L1 direct-mapped кэш `fast`, L2 контентный кэш `buf_content`, оптимизация `twin_same` и постоянный null CBV в слоте `0` (минус ~17k вызовов `CreateConstantBufferView(null)` за кадр).
   - Ускоряет `VICTORY_THIN` примерно вдвое (`470–750 ms` → `240–260 ms` по 6 потокам).
3. **Асинхронные текстурные readback-и (`VICTORY_TEXBACK_ASYNC=1`) + пул `SPARE`:**
   - Тайлинг и запись текстур в память игры вынесены с потока `victory-relay` на отдельный фоновый поток (`land_owned`, коалесинг перезаписей, ~98% переиспользования буферов).
   - Время `read-backs and lists` упало с `43–53 ms` до **`0.9–3.7 ms` (−93%)**.
4. **Неблокирующая очистка памяти и ровный фреймтайм в езде:**
   - В `resource::let_go_idle()` блокирующий `.lock()` заменён на `try_lock()`, вызов `retire()` вынесен за пределы глобального лока `textures()` (максимальный стоп sweep упал с `~3000 ms` до `<300 ms`).
   - Согласованное освобождение ссылок `ListViews` при давлении RAM/VRAM без блокировки догрузки мипов в свободные слоты `pool_tex`.
   - `VICTORY_LATE_WAIT_LISTS=384`, `VICTORY_LIST_IDLE_MOST=384` (убран синхронный стоп GPU `lists in the air 22.4 ms → 0.0 ms`), `VICTORY_SUBMIT_FRAMES=2`, `VICTORY_SUBMIT_DEPTH=128`, `VICTORY_PORT_CBV_SHADOW=2`, `VICTORY_TEXTURE_STAGE_MS=12`.

---

## Измеренные результаты

Железо теста: **AMD Ryzen 5 5600 (6c/12t) + AMD Radeon RX 6800 16 GB + 16 GB DDR4 + Windows 11 x64** (`Series S`, FSR 4.1.2 `720p → 1080p` + FSR 3.1.6 Frame Generation):

- **Езда по открытому миру (без FG):** **`12.9–20.7 render FPS`** (`p50 = 49–68 ms`, было `6.5–10.8 fps`).
- **С AMD FSR 3 Frame Generation:** **`26–41 display FPS`** (`0` пропущенных кадров генерации).
- **1% low (`p99`) в езде:** **`5.4–10.6 fps`** (`94–184 ms` вместо `346–571 ms` и 3-секундных фризов).
- **Стабильность:** **18+ минут** непрерывной езды по городу без вылетов и device removed.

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
