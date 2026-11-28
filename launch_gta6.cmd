@echo off
setlocal
cd /d "%~dp0"

REM === Round 41: Native 4K, Ports 1+2+5+6+7, FAST_MATH=30, AliasDedup, -ActivateRays,                     ===
REM === + CPU Submit Overhaul + AVX2 take_page/merge + 16GB RAM caps + Readback Pool + Async Texback + Mouse ===
REM === + Unlocked FPS (VICTORY_FRAME_INTERVAL_MS=0: uncapped in menu & game; set 33.333 or remove for 30)   ===

REM === Series X 1440p SDR Output (1920x1080 scene -> 2560x1440 temporal upscale + sharp 1440p UI) ===
REM === Set VICTORY_RENDER_1080P=0 for native 2560x1440 scene, or both =0 for native 4K              ===
set "VICTORY_NATIVE_1440P=1"
set "VICTORY_RENDER_1080P=1"
set "VICTORY_FRAME_INTERVAL_MS=0"
set "VICTORY_TEARING=1"
set "VICTORY_ASK_NORESET=1"
set "VICTORY_ASK_SPREAD=0"
set "VICTORY_GUARD_HOT=0"
REM Ports 1+2+5+6+7+High restored (proven innocent of foliage dropout in Rounds 4-6)
set "VICTORY_PORT_CONSTANTS=1"
set "VICTORY_PORT_CBV=1"
set "VICTORY_PORT_CBV_PLACE=1"
set "VICTORY_PORT_GUARD=1"
set "VICTORY_PORT_JOURNAL=1"
set "VICTORY_PORT_HIGH=1"
set "VICTORY_PORT_HIGH_MB=512"
set "VICTORY_PORT_PRIVATE=1"
set "VICTORY_PORT_PRIVATE_MB=256"
set "VICTORY_PORT_PRIVATE_MAX_MB=16"
set "VICTORY_PORT_DESCRIPTORS=1"
set "VICTORY_LOG_TOP_COPIES=1"
set "VICTORY_SYNC_FINE=0"
set "VICTORY_HEAP_SYNC_EARLY=4"
set "VICTORY_THIN=0"
set "VICTORY_ASYNC_SUBMIT=1"
set "VICTORY_WIDE_THREADS=4"
set "VICTORY_WIDE_SPIN=0"
set "VICTORY_LAND_THREADS=4"
set "VICTORY_LAND_SKIP=1"
set "VICTORY_LAND_ASIDE=0"
set "VICTORY_GUARD_REST=3000"
set "VICTORY_REFRESH_FRONT=1"
set "VICTORY_HEAP_WORKER=1"
set "VICTORY_RESIDENCY=1"
set "VICTORY_PLANES=1"
set "VICTORY_FAST_MATH=31"
set "VICTORY_FAST_LEGACY=1"
set "VICTORY_FAST_RCP=1"
set "VICTORY_EARLY_DEPTH=1"
set "VICTORY_SHADER_KEY=source"
set "VICTORY_SHADER_OPT=127"
set "VICTORY_ALIAS_DEDUP=1"
REM Scoped D3D12_GLOBAL_BARRIER (list.rs includes COMPUTE_SHADING/NON_PIXEL_SHADING+SRV guards for indirect/mesh)
set "VICTORY_COALESCE_BARRIERS=1"
set "VICTORY_SMART_BARRIERS=1"
set "VICTORY_ENHANCED_BARRIERS=1"
set "VICTORY_JOIN_BARRIERS=1"
set "VICTORY_DEFER_RESIDENT=1"
set "VICTORY_LANE_CORE=1"
set "VICTORY_JOIN_PARTS=8"
REM CARD_STEPS=2: keep blocked fills on GPU (CARD_STEPS=0 still flickered in live test while costing 64 ms/frame!)
set "VICTORY_CARD_STEPS=2"
set "VICTORY_PLACED_ORDER=1"
set "VICTORY_CARD_AWAKE=1"
set "VICTORY_INDIRECT_BATCH=1"
set "VICTORY_INDIRECT_WINDOW=0"
set "VICTORY_INDIRECT_REST=0"
set "VICTORY_MESH_LAUNCH=1"
set "VICTORY_BVH_NO_HIT=1"
set "VICTORY_CARD_SPANS=1"
set "VICTORY_UNDER_WIDE=1"
set "VICTORY_LAND_ECHO=1"
set "VICTORY_RELAY=2"
set "VICTORY_RELAY_COPY=1"
set "VICTORY_FETCH_CHECK=0"
set "VICTORY_LATE_WAIT_LISTS=128"
set "VICTORY_SETTLE_ROOM=1"
set "VICTORY_TABLE_STAGES=1"
set "VICTORY_WIDE_BACK=1"
set "VICTORY_LAND=1"
set "VICTORY_JOIN_COPIES=1"
set "VICTORY_CARD_REHASH_RUNS=1"
REM Keep MAP_THREADS=1 so 6 mapping threads do not hold the title_memory remap write-lock (+24 ms/frame texture refresh stall!) + 128MB DirectStorage staging
set "VICTORY_MAP_THREADS=1"
set "VICTORY_DSTORAGE_STAGING_MB=128"
REM Keep VICTORY_TITLE_PRIORITIES=1 so GTA 6's 6 IDLE (-15) streaming/pager threads get lifted to BELOW_NORMAL instead of starving on 6c/12t!
set "VICTORY_TITLE_PRIORITIES=1"
set "VICTORY_D3D12_DRED=faults"

REM Proven 0-TDR dead-RT skips only (CS_RaytraceVBuffer/TraceRays populate ray-binning buffers read by Gather -> skipping caused 0x887A0007 TDR).
REM NOTE: NEVER skip CS_MainBlur/CS_GenerateDiffusion* (tiled VRAM garbage overlay),
REM       CS_GatherRaymarchedLocalLightsClassified (indoor lamps), CS_IrradianceCache_ (indoor GI),
REM       CS_GenerateShadowMasks_HairOnly (blocky hair), or CS_TransmissionVolumetrics_Tiled (near-boat water).
set "VICTORY_SKIP_COMPUTE_NAMES=CS_RaytracingResolve,CS_RTDistantShadow"

REM Balanced outdoor/indoor ambient + anti-whiteout EV ceiling + HDR bloom cap (live-tuned in Round 54)
set "VICTORY_AMBIENT=0.60"
set "VICTORY_AMBIENT_AIR=0.0"
set "VICTORY_AMBIENT_REFLECT=0.50"
set "VICTORY_AMBIENT_SETTLE=200,2.5,2.0"
set "VICTORY_HDR_SCRUB=1"
set "VICTORY_HDR_SCRUB_MAX=16"
set "VICTORY_EXPOSURE_MAX_EV_X10=120"
set "VICTORY_EXPOSURE_BIAS_X10=0"
set "VICTORY_EXPOSURE_TRACE=0"
set "VICTORY_PORT_CONSTANTS_ORDER=1"
set "VICTORY_PORT_CONSTANTS_ORDER_ALONE=1"
set "VICTORY_TABLED_REREAD=1"
set "VICTORY_HEAP_ROUND=64"
set "VICTORY_TEXTURE_BACK=1"
set "VICTORY_READBACK_POOL=1"
set "VICTORY_READBACK_POOL_MB=64"
set "VICTORY_TEXBACK_ASYNC=1"
set "VICTORY_GAMEPAD_MOUSE=1"
set "VICTORY_MOUSE_CAMERA=1"
set "VICTORY_MOUSE_SENS=1.0"

REM 16GB RAM + 16GB VRAM RX 6800 budgets:
REM Keep VRAM-side mirrors/BAR/textures in 16GB LOCAL VRAM (NOT capped low, because low caps spill
REM into host.shared_buffer in 16GB system RAM and trigger Windows working-set pagefile trims!).
REM TEXTURE_ROOM_PERCENT=95 + CARD_ROOM_FOR_TARGETS_MB=1024 + TEXTURE_AWAY_MS=500 prevents permanent
REM "!room" VRAM deadlock at 12.5/14.5 GB (86.5%) while letting unmapped loading-screen slots reclaim.
set "VICTORY_WINDOW_BUDGET_MB=384"
set "VICTORY_WINDOW_KB=512"
set "VICTORY_WINDOW_TAILS=1"
set "VICTORY_KEEP_FREED=0"
set "VICTORY_ALLOCATOR_TRIM=1"
set "VICTORY_ALLOCATOR_TRIM_S=120"
set "VICTORY_BUDGET_PACK=1"
set "VICTORY_LIST_POOL_IDLE_S=30"
set "VICTORY_MEMORY_CARD_MB=3072"
set "VICTORY_CARD_BUFFERS_MIN_KB=64"
set "VICTORY_CARD_BUFFERS_MB=1024"
set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=512"
set "VICTORY_TEXTURE_ROOM_PERCENT=93"
set "VICTORY_TEXTURE_AWAY_MS=500"
set "VICTORY_CARD_HASH_LEN=1"
set "VICTORY_WINDOWS_BAR_MB=1024"

REM Pooled 16 MiB placed texture blocks in VRAM + hard-capped 64 MiB staging pool in RAM (prevents 16GB E_OUTOFMEMORY)
set "VICTORY_TEXTURE_POOL=1"
set "VICTORY_RIPE_BLOCKS=6"
set "VICTORY_STAGING_POOL_BLOCKS=4"
set "VICTORY_STAGING_POOL=1"
set "VICTORY_STAGING_POOL_MB=32"
set "VICTORY_UPLOAD_AHEAD=1"
set "VICTORY_SHOW_AFTER=1"
REM LEVELS_ON_DEMAND=0 activates VICTORY_HELD_LEVELS=1 (4x less texture VRAM, full 16MiB pool coverage, enables VICTORY_TEXTURE_STORE disk hits)
set "VICTORY_LEVELS_ON_DEMAND=0"
set "VICTORY_HELD_LEVELS=1"
REM NO_WAIT=0 fixes rainbow/pixelated character skin and surfaces during heavy exterior streaming (trustno1)
set "VICTORY_TEXTURE_NO_WAIT=0"
set "VICTORY_TEXTURE_STAGE_MB=160"
set "VICTORY_TEXTURE_STAGE_MS=120"
set "VICTORY_TEXTURE_LOOK_MS=150"
set "VICTORY_EARLY_TEXTURES_MS=24"
set "VICTORY_TEXTURE_CATCHUP=1"
REM Persistent level-0 texture store (RAM-capped at 64 MB, disk-capped at 24 GB) for instant repeat-run high-res textures
set "VICTORY_TEXTURE_STORE=%LOCALAPPDATA%\victory\cache\textures"
set "VICTORY_TEXTURE_STORE_RAM_MB=64"
set "VICTORY_TEXTURE_STORE_MAX_MB=24576"
REM Keep GPU_DETILE=0 on 16GB RAM: per-staging committed UAV buffers spilled GPU shared to 7.48 GB (0x8007000E OOM) in cutscenes and added +20-70ms prelude overhead; CPU detile + 12GB texstore is ~3-4 ms/frame and clean
set "VICTORY_GPU_DETILE=0"
set "VICTORY_PAGE_WRITES=1"
set "VICTORY_PIPELINE_WAIT_MS=200"
set "VICTORY_PIPELINE_WORKERS=4"
set "VICTORY_PIPELINE_LOWEST=0"
REM Cap slow PSO compiles on first use too so 16GB RAM + 6c/12t stay smooth (avatarmanz PR #56)
set "VICTORY_PIPELINE_LOW_MEMORY=1"
set "VICTORY_LIBRARY_STORE_LATER=1"
set "VICTORY_BURY_LAG=8"

set "VICTORY_LIVE_CONFIG=%~dp0victory_live.cfg"
set "VICTORY_LOG_FILE=%~dp0victory_live.log"

set "VICTORY_EXE=%~dp0target\release\victory.exe"
if exist "%~dp0target\fast\victory.exe" (
    if not exist "%VICTORY_EXE%" (
        set "VICTORY_EXE=%~dp0target\fast\victory.exe"
    ) else (
        for /f "delims=" %%F in ('powershell -NoProfile -Command "if ((Get-Item '%~dp0target\fast\victory.exe').LastWriteTime -gt (Get-Item '%~dp0target\release\victory.exe').LastWriteTime) { 'fast' }"') do (
            if "%%F"=="fast" set "VICTORY_EXE=%~dp0target\fast\victory.exe"
        )
    )
)
if not exist "%VICTORY_EXE%" set "VICTORY_EXE=%~dp0target\diag\victory.exe"
if exist "%~dp0victory.local.cmd" call "%~dp0victory.local.cmd"
if not "%~1"=="" set "GAME_EXE=%~1"
if "%GAME_EXE%"=="" if not "%VICTORY_GAME_EXE%"=="" set "GAME_EXE=%VICTORY_GAME_EXE%"

if not exist "%VICTORY_EXE%" (
    echo [ERROR] Binary not found: "%VICTORY_EXE%"
    pause
    exit /b 1
)

if "%GAME_EXE%"=="" (
    echo [ERROR] Set GAME_EXE in victory.local.cmd, set VICTORY_GAME_EXE, or pass path as argument:
    echo         launch_gta6.cmd "D:\Path\To\Your\game_scarlett_master.exe"
    pause
    exit /b 1
)

if not exist "%GAME_EXE%" (
    echo [ERROR] Game executable not found: "%GAME_EXE%"
    pause
    exit /b 1
)

echo Launching GTA 6 ^(Series X Native 1440p [VICTORY_NATIVE_1440P=%VICTORY_NATIVE_1440P%], Stage 10^)...
echo Live log: "%VICTORY_LOG_FILE%"
"%VICTORY_EXE%" run "%GAME_EXE%" --execute --console series-x > "%VICTORY_LOG_FILE%" 2>&1
set "EC=%ERRORLEVEL%"
if not "%EC%"=="0" (
    echo [ERROR] victory.exe exited with code %EC%.
    pause
)
exit /b %EC%
