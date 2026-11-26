@echo off
setlocal
cd /d "%~dp0"

REM === GPU Per-Shader & Per-Pass Profiler (Native 4K, target\diag\victory.exe) ===
REM Runs synchronously per list with hardware GPU timestamps on EVERY draw/dispatch/mesh/copy
REM and prints Top-60 most expensive passes with exact Rockstar shader names (CS_*, PS_*, MS_*, VS_*).
REM FPS will be lower during capture (~3-8 fps) due to synchronous timestamp readback.
REM Run for ~15-30 seconds in gameplay, then close — log is saved to victory_gpu_profile.log.

set "VICTORY_GPU_TIMING=1"
set "VICTORY_D3D12_DRED=1"
set "VICTORY_FRAME_INTERVAL_MS=0"
set "VICTORY_ASK_NORESET=1"
set "VICTORY_GUARD_HOT=500"
set "VICTORY_PORT_CONSTANTS=1"
set "VICTORY_PORT_CBV=1"
set "VICTORY_PORT_GUARD=1"
set "VICTORY_PORT_JOURNAL=1"
set "VICTORY_PORT_HIGH=1"
set "VICTORY_PORT_HIGH_MB=512"
set "VICTORY_PORT_PRIVATE=0"
set "VICTORY_PORT_DESCRIPTORS=1"
set "VICTORY_SYNC_FINE=0"
set "VICTORY_HEAP_SYNC_EARLY=4"
set "VICTORY_THIN=0"
set "VICTORY_ASYNC_SUBMIT=1"
set "VICTORY_WIDE_THREADS=4"
set "VICTORY_WIDE_SPIN=0"
set "VICTORY_LAND_THREADS=3"
set "VICTORY_LAND_SKIP=1"
set "VICTORY_GUARD_REST=3000"
set "VICTORY_REFRESH_FRONT=1"
set "VICTORY_HEAP_WORKER=1"
set "VICTORY_RESIDENCY=1"
set "VICTORY_PLANES=1"
set "VICTORY_FAST_MATH=30"
set "VICTORY_FAST_LEGACY=1"
set "VICTORY_FAST_RCP=1"
set "VICTORY_SHADER_KEY=source"
set "VICTORY_SHADER_OPT=63"
set "VICTORY_ALIAS_DEDUP=1"
set "VICTORY_COALESCE_BARRIERS=1"
set "VICTORY_SMART_BARRIERS=1"
set "VICTORY_ENHANCED_BARRIERS=1"
set "VICTORY_JOIN_BARRIERS=1"
set "VICTORY_DEFER_RESIDENT=1"
set "VICTORY_LANE_CORE=1"
set "VICTORY_JOIN_PARTS=8"
set "VICTORY_CARD_STEPS=2"
set "VICTORY_PLACED_ORDER=0"
set "VICTORY_CARD_AWAKE=1"
set "VICTORY_INDIRECT_BATCH=2"
set "VICTORY_INDIRECT_WINDOW=1"
set "VICTORY_INDIRECT_REST=0"
set "VICTORY_UNDER_WIDE=1"
set "VICTORY_LAND_ECHO=1"
set "VICTORY_RELAY=2"
set "VICTORY_RELAY_COPY=1"
set "VICTORY_LATE_WAIT_LISTS=96"
set "VICTORY_SETTLE_ROOM=1"
set "VICTORY_TABLE_STAGES=1"
set "VICTORY_WIDE_BACK=1"
set "VICTORY_LAND=1"
set "VICTORY_JOIN_COPIES=1"
set "VICTORY_CARD_REHASH_RUNS=1"
set "VICTORY_MAP_THREADS=1"
set "VICTORY_TITLE_PRIORITIES=0"

set "VICTORY_SKIP_COMPUTE_NAMES=CS_RaytracingResolve"
set "VICTORY_AMBIENT=0.6"
set "VICTORY_AMBIENT_AIR=0.8"
set "VICTORY_AMBIENT_SETTLE=200,2.5,2.0"
set "VICTORY_TEXTURE_BACK=0"

set "VICTORY_WINDOW_BUDGET_MB=768"
set "VICTORY_WINDOW_KB=512"
set "VICTORY_WINDOW_TAILS=1"
set "VICTORY_KEEP_FREED=0"
set "VICTORY_CARD_BUFFERS_MIN_KB=256"
set "VICTORY_CARD_BUFFERS_MB=1536"
set "VICTORY_CARD_HASH_LEN=1"
set "VICTORY_WINDOWS_BAR_MB=1536"
set "VICTORY_TEXTURE_BUDGET_MB=4608"
set "VICTORY_TEXTURE_POOL=0"
set "VICTORY_STAGING_POOL=1"
set "VICTORY_STAGING_POOL_MB=64"
set "VICTORY_UPLOAD_AHEAD=0"
set "VICTORY_SHOW_AFTER=1"
set "VICTORY_LEVELS_ON_DEMAND=1"
set "VICTORY_TEXTURE_NO_WAIT=1"
set "VICTORY_TEXTURE_STAGE_MB=128"
set "VICTORY_TEXTURE_STAGE_MS=160"
set "VICTORY_TEXTURE_CATCHUP=1"
set "VICTORY_PAGE_WRITES=1"
set "VICTORY_PIPELINE_WAIT_MS=200"
set "VICTORY_PIPELINE_WORKERS=2"
set "VICTORY_BURY_LAG=8"

set "VICTORY_LIVE_CONFIG=%~dp0victory_live.cfg"
set "VICTORY_LOG_FILE=%~dp0victory_gpu_profile.log"
set "VICTORY_EXE=%~dp0target\diag\victory.exe"
if exist "%~dp0victory.local.cmd" call "%~dp0victory.local.cmd"
if not "%~1"=="" set "GAME_EXE=%~1"
if "%GAME_EXE%"=="" if not "%VICTORY_GAME_EXE%"=="" set "GAME_EXE=%VICTORY_GAME_EXE%"

if not exist "%VICTORY_EXE%" (
    echo [ERROR] Diag binary not found: "%VICTORY_EXE%"
    pause
    exit /b 1
)
if not exist "%GAME_EXE%" (
    echo [ERROR] Game executable not found. Set GAME_EXE in victory.local.cmd or pass path as argument.
    pause
    exit /b 1
)

echo Launching GTA 6 GPU Pass Profiler ^(Series X 4K, VICTORY_GPU_TIMING=1, Top-60 Named Shaders^)...
echo Profile log: "%VICTORY_LOG_FILE%"
"%VICTORY_EXE%" run "%GAME_EXE%" --execute --console series-x > "%VICTORY_LOG_FILE%" 2>&1
exit /b %ERRORLEVEL%
