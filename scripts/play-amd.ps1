# VIctory-AMD Launcher & Settings Manager (ported from VIctory-NVIDIA's launcher
# architecture and tuned specifically for AMD Radeon RDNA2/RDNA3/RDNA4 GPUs).
#
# Usage:
#   .\scripts\play-amd.ps1 -Mode 1..8      Launch a preset (saves choice to victory-amd-settings.txt)
#   .\scripts\play-amd.ps1 -UseSaved       Launch directly from victory-amd-settings.txt (used by F1 restart)
#   .\scripts\play-amd.ps1 -Settings       Interactive settings editor
#   .\scripts\play-amd.ps1 -Check          Print hardware, paths, and current saved settings
param(
    [ValidateSet('', '1', '2', '3', '4', '5', '6', '7', '8')][string]$Mode = '',
    [switch]$UseSaved,
    [switch]$Settings,
    [switch]$Check,
    [switch]$NoBackup,
    [string]$GameDir = '',
    [ValidateSet('release', 'diag')][string]$Build = 'release'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$settingsPath = Join-Path $repo 'victory-amd-settings.txt'

function Test-GameDir([string]$d) {
    if (-not $d -or -not (Test-Path (Join-Path $d 'game_scarlett_master.exe'))) { return $false }
    return (Test-Path (Join-Path $d 'shaders.rpf')) -or (Test-Path (Join-Path $d 'MicrosoftGame.config'))
}

function Find-GameDir {
    if ($env:VICTORY_GAME_DIR -and (Test-GameDir $env:VICTORY_GAME_DIR)) { return $env:VICTORY_GAME_DIR }
    $txt = Join-Path $repo 'game_dir.txt'
    if (Test-Path $txt) {
        $d = (Get-Content $txt -Encoding UTF8 -TotalCount 1).Trim().Trim('"')
        if (Test-GameDir $d) { return $d }
    }
    $known = @(
        (Join-Path $env:USERPROFILE 'Downloads\GTA6.Xbox.v1.0.2.1-CYBERLEEK'),
        (Join-Path $repo '..\GTA6.Xbox.v1.0.2.1'),
        (Join-Path $repo '..\GTA6.Xbox.v1.0.2.1-CYBERLEEK')
    )
    foreach ($k in $known) { if (Test-GameDir $k) { return (Resolve-Path $k).Path } }
    foreach ($drive in (Get-PSDrive -PSProvider FileSystem | Where-Object { $null -ne $_.Free })) {
        $cands = @(Get-ChildItem $drive.Root -Directory -ErrorAction SilentlyContinue)
        $cands += @($cands | ForEach-Object { Get-ChildItem $_.FullName -Directory -ErrorAction SilentlyContinue })
        foreach ($c in $cands) { if (Test-GameDir $c.FullName) { return $c.FullName } }
    }
    return $null
}

function Get-DefaultMenu {
    return [ordered]@{
        VICTORY_MENU_CONSOLE         = 'series-x'
        VICTORY_MENU_RES             = '1080to1440'
        VICTORY_MENU_S_RES           = '720'
        VICTORY_FRAME_INTERVAL_MS    = '0'
        VICTORY_FPS_LINE             = '1'
        VICTORY_ENHANCED_BARRIERS    = '1'
        VICTORY_EXACT_RAW_TWINS      = '1'
        VICTORY_MOUSE_CAMERA         = '1'
        VICTORY_AMBIENT              = '0.60'
        VICTORY_AMBIENT_REFLECT      = '0.50'
        VICTORY_EXPOSURE_MAX_EV_X10  = '120'
        VICTORY_HDR_SCRUB_MAX        = '16'
        VICTORY_TEXTURE_ROOM_PERCENT = '93'
        VICTORY_MENU_HIGH_PRIO       = '0'
    }
}

function Read-MenuFile {
    $m = Get-DefaultMenu
    if (Test-Path -LiteralPath $settingsPath) {
        foreach ($line in Get-Content -LiteralPath $settingsPath) {
            if ($line -match '^\s*(VICTORY_[A-Z0-9_]+)\s*=(.*)$') {
                $m[$Matches[1]] = $Matches[2].Trim()
            }
        }
    }
    return $m
}

function Save-MenuFile($m) {
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add('# VIctory-AMD saved settings (edited via Play-AMD.cmd or in-game F1 menu)')
    foreach ($k in $m.Keys) { $lines.Add("$k=$($m[$k])") }
    [IO.File]::WriteAllLines($settingsPath, $lines.ToArray(), (New-Object System.Text.UTF8Encoding($false)))
}

function Edit-SettingsInteractive {
    $defs = @(
        @{ Key = 'VICTORY_MENU_CONSOLE';         Label = 'Console Profile';          Vals = @('series-x', 'series-s') },
        @{ Key = 'VICTORY_MENU_RES';             Label = 'Series X Picture';         Vals = @('1080to1440', '1440', '900to1440', '720to1440', '4k') },
        @{ Key = 'VICTORY_MENU_S_RES';           Label = 'Series S Picture';         Vals = @('720', '626', '540', '900', '1080') },
        @{ Key = 'VICTORY_FRAME_INTERVAL_MS';    Label = 'FPS Cap (0=uncapped)';     Vals = @('0', '16.667', '25', '33.333') },
        @{ Key = 'VICTORY_FPS_LINE';             Label = 'Top-Left FPS Counter';     Vals = @('1', '0') },
        @{ Key = 'VICTORY_ENHANCED_BARRIERS';    Label = 'Enhanced Barriers (RDNA2)';Vals = @('1', '0') },
        @{ Key = 'VICTORY_EXACT_RAW_TWINS';      Label = 'Exact Raw Twins (Foliage)';Vals = @('1', '0') },
        @{ Key = 'VICTORY_MOUSE_CAMERA';         Label = 'Mouse Camera (F8/MMB)';    Vals = @('1', '0') },
        @{ Key = 'VICTORY_AMBIENT';              Label = 'Ambient Light';            Vals = @('0.60', '0.80', '0.50', '0.0') },
        @{ Key = 'VICTORY_AMBIENT_REFLECT';      Label = 'Ambient Reflections';      Vals = @('0.50', '0.70', '0.30', '0.0') },
        @{ Key = 'VICTORY_EXPOSURE_MAX_EV_X10';  Label = 'Exposure Ceiling (-EVx10)';Vals = @('120', '100', '140', '0') },
        @{ Key = 'VICTORY_HDR_SCRUB_MAX';        Label = 'HDR Bloom Cap';            Vals = @('16', '8', '32', '0') },
        @{ Key = 'VICTORY_TEXTURE_ROOM_PERCENT'; Label = 'VRAM Texture Room (%)';    Vals = @('93', '90', '95', '86') },
        @{ Key = 'VICTORY_MENU_HIGH_PRIO';       Label = 'High CPU Priority';        Vals = @('0', '1') }
    )
    $m = Read-MenuFile
    while ($true) {
        Clear-Host
        Write-Host '===================================================================='
        Write-Host "  VIctory-AMD Settings Editor  ($settingsPath)"
        Write-Host '===================================================================='
        for ($i = 0; $i -lt $defs.Count; $i++) {
            $d = $defs[$i]
            $cur = $m[$d.Key]
            Write-Host ("  {0,2}. {1,-28} : {2,-14}  [{3}]" -f ($i + 1), $d.Label, $cur, ($d.Vals -join ' | '))
        }
        Write-Host ''
        Write-Host '  Enter 1-14 to cycle a setting, R to reset defaults, S to save & exit, Q to cancel'
        $ans = (Read-Host 'Choice').Trim().ToUpperInvariant()
        if ($ans -eq 'Q') { return }
        if ($ans -eq 'R') { $m = Get-DefaultMenu; continue }
        if ($ans -eq 'S') { Save-MenuFile $m; Write-Host "Saved to $settingsPath"; Start-Sleep -Milliseconds 600; return }
        $num = 0
        if ([int]::TryParse($ans, [ref]$num) -and $num -ge 1 -and $num -le $defs.Count) {
            $d = $defs[$num - 1]
            $idx = [Array]::IndexOf($d.Vals, $m[$d.Key])
            $next = ($idx + 1) % $d.Vals.Count
            $m[$d.Key] = $d.Vals[$next]
        }
    }
}

if ($Settings) {
    Edit-SettingsInteractive
    exit 0
}

if (-not $GameDir) { $GameDir = Find-GameDir }
$victory = Join-Path $repo "target\$Build\victory.exe"
$amdGpu = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'AMD|Radeon' } | Select-Object -First 1
$gpuName = if ($amdGpu) { $amdGpu.Name } else { 'Unknown / Non-AMD GPU' }
$ramGb = [Math]::Round(((Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue).TotalPhysicalMemory / 1GB), 1)
$cpus = [Environment]::ProcessorCount
$menu = Read-MenuFile

# Apply preset overrides when -Mode 1..8 was chosen (and persist so F1 starts aligned).
$what = ''
if ($Mode -and -not $UseSaved) {
    switch ($Mode) {
        '1' { $menu.VICTORY_MENU_CONSOLE = 'series-x'; $menu.VICTORY_MENU_RES = '1080to1440'; $what = 'Series X 1080p -> 1440p SDR (recommended)' }
        '2' { $menu.VICTORY_MENU_CONSOLE = 'series-x'; $menu.VICTORY_MENU_RES = '1440';       $what = 'Series X Native 2560x1440 SDR' }
        '3' { $menu.VICTORY_MENU_CONSOLE = 'series-x'; $menu.VICTORY_MENU_RES = '900to1440';  $what = 'Series X 900p -> 1440p SDR' }
        '4' { $menu.VICTORY_MENU_CONSOLE = 'series-x'; $menu.VICTORY_MENU_RES = '720to1440';  $what = 'Series X 720p -> 1440p SDR' }
        '5' { $menu.VICTORY_MENU_CONSOLE = 'series-x'; $menu.VICTORY_MENU_RES = '4k';         $what = 'Series X Native 4K SDR' }
        '6' { $menu.VICTORY_MENU_CONSOLE = 'series-s'; $menu.VICTORY_MENU_S_RES = '720';      $what = 'Series S 720p -> 1080p (Stock Series S)' }
        '7' { $menu.VICTORY_MENU_CONSOLE = 'series-s'; $menu.VICTORY_MENU_S_RES = '626';      $what = 'Series S 626p -> 1080p (Sub-720p temporal)' }
        '8' { $menu.VICTORY_MENU_CONSOLE = 'series-s'; $menu.VICTORY_MENU_S_RES = '540';      $what = 'Series S 540p -> 1080p (Fastest sub-720p)' }
    }
    Save-MenuFile $menu
}

$seriesS = ($menu.VICTORY_MENU_CONSOLE -eq 'series-s')
if (-not $what) {
    $what = if ($seriesS) { "Series S ($($menu.VICTORY_MENU_S_RES)p -> 1080p, saved)" } else { "Series X ($($menu.VICTORY_MENU_RES), saved)" }
}

if ($Check) {
    Write-Host "Repo:      $repo"
    Write-Host "Binary:    $victory ($(if (Test-Path $victory) { 'ready' } else { 'NOT BUILT' }))"
    Write-Host "Game dir:  $(if ($GameDir) { $GameDir } else { 'NOT FOUND (put path in game_dir.txt)' })"
    Write-Host "GPU:       $gpuName"
    Write-Host "CPU/RAM:   $cpus logical cores, $ramGb GB RAM"
    Write-Host "Profile:   $what"
    Write-Host "Settings:  $settingsPath"
    foreach ($k in $menu.Keys) { Write-Host ("  {0,-30} = {1}" -f $k, $menu[$k]) }
    exit 0
}

if (-not (Test-GameDir $GameDir)) {
    Write-Host 'Game folder not found! Put the path to the folder containing game_scarlett_master.exe on line 1 of game_dir.txt.'
    exit 1
}
if (-not (Test-Path $victory)) {
    Write-Host "Binary not found at $victory. Run: cargo build --release --offline --locked -p victory"
    exit 1
}
if (Get-Process victory -ErrorAction SilentlyContinue) {
    Write-Host 'GTA VI (victory.exe) is already running. Close it first.'
    exit 1
}

$gameExe = Join-Path $GameDir 'game_scarlett_master.exe'

# Optional SHA-256 verified save backup (once per session, like VIctory-NVIDIA).
if (-not $NoBackup) {
    $src = Join-Path $env:LOCALAPPDATA 'victory\data\7952987A'
    if (Test-Path $src) {
        $backupRoot = Join-Path $env:USERPROFILE 'victory-save-backups'
        $latest = Get-ChildItem $backupRoot -Directory -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        $needBackup = ($null -eq $latest) -or (((Get-Date) - $latest.LastWriteTime).TotalHours -ge 6)
        if ($needBackup) {
            $dst = Join-Path $backupRoot ('7952987A-{0:yyyyMMdd-HHmmss}-amd' -f (Get-Date))
            New-Item -ItemType Directory -Force $backupRoot | Out-Null
            Copy-Item $src $dst -Recurse -Force
            $files = @(Get-ChildItem $src -Recurse -File)
            $bad = 0
            foreach ($f in $files) {
                $t = Join-Path $dst $f.FullName.Substring($src.Length)
                if (-not (Test-Path $t) -or (Get-FileHash $f.FullName).Hash -ne (Get-FileHash $t).Hash) { $bad++ }
            }
            if ($bad -gt 0) { Write-Host "Save backup verification failed ($bad/$($files.Count)). Aborting."; exit 1 }
            Write-Host "Saves backed up & SHA-256 verified: $dst ($($files.Count) files)"
        }
    }
}

# Clean inherited VICTORY_* except path overrides so F1 restarts never leak stale flags.
$keepEnv = @('VICTORY_HOME', 'VICTORY_ADAPTER', 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR')
Get-ChildItem Env:VICTORY_* -ErrorAction SilentlyContinue | Where-Object { $_.Name -notin $keepEnv } | ForEach-Object { Remove-Item "Env:$($_.Name)" }

# Auto-scale worker pools conservatively to avoid CPU oversubscription (proven on Ryzen 5 5600 6c/12t!).
$wideThreads = if ($cpus -ge 24) { '8' } elseif ($cpus -ge 16) { '6' } else { '4' }
$landThreads = if ($cpus -ge 24) { '8' } elseif ($cpus -ge 16) { '6' } else { '4' }
# Keep dedicated lane core ON even on 6c/12t: Stage 36+37 A/B showed LANE_CORE=0 caused
# victory-submit preemption (+4.5..6.5 ms submit_ms, +6 ms gpu_idle), erasing Stage 37's -4.5 ms GPU win.
$laneCore    = '1'

# Battle-tested AMD Radeon RX 6800 / RDNA2+ baseline (Stages 1-15).
$envMap = [ordered]@{
    VICTORY_FRAME_INTERVAL_MS      = $menu.VICTORY_FRAME_INTERVAL_MS
    VICTORY_TEARING                = '1'
    VICTORY_FPS_LINE               = $menu.VICTORY_FPS_LINE
    VICTORY_ASK_NORESET            = '1'
    # Stage 47 fixed the partial-chunk reset drop bug in watch.rs (`ask_once` / `ask_by_reservation`),
    # making parallel GetWriteWatch (`VICTORY_ASK_SPREAD=1`) safe with `ASK_NORESET=1`.
    VICTORY_ASK_SPREAD             = '1'
    VICTORY_GUARD_HOT              = '0'
    VICTORY_PORT_CONSTANTS         = '1'
    VICTORY_PORT_CBV               = '1'
    VICTORY_PORT_CBV_PLACE         = '1'
    VICTORY_PORT_GUARD             = '1'
    VICTORY_PORT_JOURNAL           = '1'
    VICTORY_PORT_HIGH              = '1'
    VICTORY_PORT_HIGH_MB           = '512'
    VICTORY_PORT_PRIVATE           = '1'
    VICTORY_PORT_PRIVATE_MB        = '256'
    VICTORY_PORT_PRIVATE_MAX_MB    = '16'
    VICTORY_PORT_DESCRIPTORS       = '1'
    VICTORY_PORT_CONSTANTS_ORDER   = '1'
    # Batch consecutive in-place indirect draws after the last buffer-writing shader
    # instead of 386 individual compute->graphics clamp flushes/frame (Option B).
    VICTORY_PORT_CONSTANTS_ORDER_ALONE = '0'
    VICTORY_LOG_TOP_COPIES         = '1'
    VICTORY_SYNC_FINE              = '1'
    VICTORY_HEAP_SYNC_EARLY        = '4'
    VICTORY_THIN                   = '0'
    VICTORY_ASYNC_SUBMIT           = '1'
    VICTORY_WIDE_THREADS           = $wideThreads
    VICTORY_WIDE_SPIN              = '50'
    VICTORY_LAND_THREADS           = $landThreads
    VICTORY_LAND_SKIP              = '1'
    VICTORY_LAND_ASIDE             = '0'
    VICTORY_GUARD_REST             = '3000'
    VICTORY_REFRESH_FRONT          = '1'
    VICTORY_HEAP_WORKER            = '1'
    VICTORY_RESIDENCY              = '1'
    VICTORY_PLANES                 = '1'
    VICTORY_FAST_MATH              = '31'
    VICTORY_FAST_LEGACY            = '1'
    VICTORY_FAST_RCP               = '1'
    VICTORY_EARLY_DEPTH            = '1'
    VICTORY_SHADER_KEY             = 'source'
    VICTORY_SHADER_OPT             = '127'
    VICTORY_ALIAS_DEDUP            = '1'
    VICTORY_COALESCE_BARRIERS      = '1'
    VICTORY_SMART_BARRIERS         = '1'
    VICTORY_ENHANCED_BARRIERS      = $menu.VICTORY_ENHANCED_BARRIERS
    VICTORY_JOIN_BARRIERS          = '1'
    VICTORY_EXACT_RAW_TWINS        = $menu.VICTORY_EXACT_RAW_TWINS
    VICTORY_EXACT_SYNC             = '1'
    VICTORY_SHADOW_POOL            = '1'
    VICTORY_DEFER_RESIDENT         = '1'
    VICTORY_LANE_CORE              = $laneCore
    # Stage 44 vs Stage 46 A/B proved 8/48 is optimal: 4/16 doubled card_before (+2.8ms),
    # while 16/96 bloated @sub#8 from [7L] to [33L-44L] and added +4.1ms max_gap / +6.6ms lane_empty.
    VICTORY_JOIN_PARTS             = '8'
    VICTORY_JOIN_LISTS             = '48'
    VICTORY_CARD_STEPS             = '2'
    VICTORY_PLACED_ORDER           = '1'
    VICTORY_CARD_AWAKE             = '1'
    VICTORY_INDIRECT_BATCH         = '2'
    VICTORY_INDIRECT_WINDOW        = '0'
    VICTORY_INDIRECT_REST          = '0'
    VICTORY_MESH_LAUNCH            = '1'
    VICTORY_BVH_NO_HIT             = '1'
    VICTORY_CARD_SPANS             = '1'
    VICTORY_UNDER_WIDE             = '1'
    VICTORY_LAND_ECHO              = '1'
    VICTORY_RELAY                  = '2'
    VICTORY_RELAY_COPY             = '1'
    VICTORY_FETCH_CHECK            = '0'
    VICTORY_LATE_WAIT_LISTS        = '128'
    VICTORY_SETTLE_ROOM            = '1'
    VICTORY_TABLE_STAGES           = '1'
    VICTORY_WIDE_BACK              = '1'
    VICTORY_LAND                   = '1'
    VICTORY_JOIN_COPIES            = '1'
    VICTORY_CARD_REHASH_RUNS       = '1'
    VICTORY_MAP_THREADS            = '1'
    VICTORY_DSTORAGE_STAGING_MB    = '128'
    VICTORY_TITLE_PRIORITIES       = '1'
    VICTORY_D3D12_DRED             = 'faults'
    VICTORY_SKIP_COMPUTE_NAMES     = 'CS_RaytracingResolve,CS_RTDistantShadow,CS_RaytraceVBuffer_RayBinning,CS_ScreenProbes_TraceRays'
    VICTORY_AMBIENT                = $menu.VICTORY_AMBIENT
    VICTORY_AMBIENT_AIR            = '0.0'
    VICTORY_AMBIENT_REFLECT        = $menu.VICTORY_AMBIENT_REFLECT
    VICTORY_AMBIENT_SETTLE         = '200,2.5,2.0'
    VICTORY_HDR_SCRUB              = if ($menu.VICTORY_HDR_SCRUB_MAX -ne '0') { '1' } else { '0' }
    VICTORY_HDR_SCRUB_MAX          = $menu.VICTORY_HDR_SCRUB_MAX
    VICTORY_EXPOSURE_MAX_EV_X10    = $menu.VICTORY_EXPOSURE_MAX_EV_X10
    VICTORY_EXPOSURE_BIAS_X10      = '0'
    VICTORY_EXPOSURE_TRACE         = '0'
    VICTORY_TABLED_REREAD          = '1'
    VICTORY_HEAP_ROUND             = '64'
    VICTORY_TEXTURE_BACK           = '1'
    VICTORY_READBACK_POOL          = '1'
    VICTORY_READBACK_POOL_MB       = '64'
    VICTORY_TEXBACK_ASYNC          = '1'
    VICTORY_GAMEPAD_MOUSE          = $menu.VICTORY_MOUSE_CAMERA
    VICTORY_MOUSE_CAMERA           = $menu.VICTORY_MOUSE_CAMERA
    VICTORY_MOUSE_SENS             = '1.0'
    VICTORY_WINDOW_BUDGET_MB       = '384'
    VICTORY_WINDOW_KB              = '512'
    VICTORY_WINDOW_TAILS           = '1'
    VICTORY_KEEP_FREED             = '0'
    VICTORY_ALLOCATOR_TRIM         = '1'
    VICTORY_ALLOCATOR_TRIM_S       = '120'
    VICTORY_BUDGET_PACK            = '1'
    VICTORY_LIST_POOL_IDLE_S       = '30'
    VICTORY_MEMORY_CARD_MB         = '3072'
    VICTORY_CARD_BUFFERS_MIN_KB    = '64'
    VICTORY_CARD_BUFFERS_MB        = '1024'
    VICTORY_CARD_ROOM_FOR_TARGETS_MB = '512'
    VICTORY_TEXTURE_ROOM_PERCENT   = $menu.VICTORY_TEXTURE_ROOM_PERCENT
    VICTORY_TEXTURE_AWAY_MS        = '500'
    VICTORY_CARD_HASH_LEN          = '1'
    VICTORY_WINDOWS_BAR_MB         = '1024'
    VICTORY_TEXTURE_POOL           = '1'
    VICTORY_RIPE_BLOCKS            = '6'
    VICTORY_STAGING_POOL_BLOCKS    = '4'
    VICTORY_STAGING_POOL           = '1'
    VICTORY_STAGING_POOL_MB        = '32'
    VICTORY_UPLOAD_AHEAD           = '1'
    VICTORY_SHOW_AFTER             = '1'
    VICTORY_LEVELS_ON_DEMAND       = '0'
    VICTORY_HELD_LEVELS            = '1'
    VICTORY_TEXTURE_NO_WAIT        = '0'
    VICTORY_TEXTURE_STAGE_MB       = '160'
    VICTORY_TEXTURE_STAGE_MS       = '120'
    VICTORY_TEXTURE_LOOK_MS        = '150'
    VICTORY_EARLY_TEXTURES_MS      = '24'
    VICTORY_TEXTURE_CATCHUP        = '1'
    VICTORY_TEXTURE_STORE          = (Join-Path $env:LOCALAPPDATA 'victory\cache\textures')
    VICTORY_TEXTURE_STORE_RAM_MB   = '64'
    VICTORY_TEXTURE_STORE_MAX_MB   = '24576'
    VICTORY_GPU_DETILE             = '0'
    VICTORY_PAGE_WRITES            = '1'
    VICTORY_PIPELINE_WAIT_MS       = '200'
    VICTORY_PIPELINE_WORKERS       = '4'
    VICTORY_PIPELINE_LOWEST        = '0'
    VICTORY_PIPELINE_LOW_MEMORY    = '1'
    VICTORY_LIBRARY_STORE_LATER    = '1'
    VICTORY_BURY_LAG               = '8'
    VICTORY_LIVE_CONFIG            = (Join-Path $repo 'victory_live.cfg')
    VICTORY_MENU_FILE              = $settingsPath
    VICTORY_MENU_PLAY              = (Join-Path $repo 'Play-AMD.cmd')
    VICTORY_MENU_ARGS              = 'last'
    VICTORY_LOG_FILE               = (Join-Path $repo 'victory_live.log')
}

# Console + Resolution mapping
$consoleArg = if ($seriesS) { 'series-s' } else { 'series-x' }
if ($seriesS) {
    # Always route Series S through GTA 6's CS_TAA2_Resolve (renderer 6) rather
    # than Xbox FSR 4 (renderer 7, whose ACO shaders fail 0x80004001 and ghost).
    $sHeight = if ($menu.VICTORY_MENU_S_RES) { $menu.VICTORY_MENU_S_RES } else { '720' }
    $envMap['VICTORY_SERIES_S_HEIGHT'] = $sHeight
} else {
    switch ($menu.VICTORY_MENU_RES) {
        '1440'       { $envMap['VICTORY_NATIVE_1440P'] = '1'; $envMap['VICTORY_SCENE_HEIGHT'] = '1440' }
        '1080to1440' { $envMap['VICTORY_NATIVE_1440P'] = '1'; $envMap['VICTORY_SCENE_HEIGHT'] = '1080' }
        '900to1440'  { $envMap['VICTORY_NATIVE_1440P'] = '1'; $envMap['VICTORY_SCENE_HEIGHT'] = '900' }
        '720to1440'  { $envMap['VICTORY_NATIVE_1440P'] = '1'; $envMap['VICTORY_SCENE_HEIGHT'] = '720' }
        '4k'         { $envMap['VICTORY_NATIVE_1440P'] = '0' }
        default      { $envMap['VICTORY_NATIVE_1440P'] = '1'; $envMap['VICTORY_SCENE_HEIGHT'] = '1080' }
    }
}

foreach ($k in $envMap.Keys) { Set-Item "Env:$k" $envMap[$k] }
$env:RUST_LOG = 'info'

Write-Host '===================================================================='
Write-Host "  VIctory-AMD  |  $what"
Write-Host "  GPU: $gpuName  |  CPU: $cpus threads (wide=$wideThreads, land=$landThreads)  |  RAM: $ramGb GB"
Write-Host '  In-game: F1 = Settings Menu (Save & Restart)   F8/MMB = Mouse Cam'
$logFile = $envMap['VICTORY_LOG_FILE']
Write-Host "  Live log: $logFile"
Write-Host '===================================================================='

if ($menu.VICTORY_MENU_HIGH_PRIO -eq '1') {
    $null = Start-Job -ArgumentList $repo -ScriptBlock {
        param($r)
        $end = (Get-Date).AddMinutes(10)
        while ((Get-Date) -lt $end) {
            $p = Get-Process victory -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$r*" }
            if ($p) { $p | ForEach-Object { $_.PriorityClass = 'High' }; break }
            Start-Sleep -Seconds 2
        }
    }
}

Push-Location $repo
try {
    # Redirect stdout/stderr to victory_live.log via cmd.exe (avoids PowerShell
    # pipeline overhead and slow synchronous Windows console writes).
    & cmd.exe /d /c "`"$victory`" run `"$gameExe`" --console $consoleArg --execute > `"$logFile`" 2>&1"
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
