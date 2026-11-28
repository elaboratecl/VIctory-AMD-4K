@echo off
rem One-click GTA VI Launcher for AMD Radeon GPUs (VIctory-AMD).
rem   Play-AMD.cmd            interactive menu
rem   Play-AMD.cmd 1..8       launch preset directly
rem   Play-AMD.cmd last       launch using saved victory-amd-settings.txt (F1 menu)
rem   Play-AMD.cmd settings   edit saved AMD settings
rem   Play-AMD.cmd check      show detected AMD GPU, RAM, CPU, game path & settings
setlocal
set "PS1=%~dp0scripts\play-amd.ps1"
set "PSH=powershell"
where pwsh >nul 2>nul && set "PSH=pwsh"
if not exist "%PS1%" (
  echo Not found: %PS1%
  pause
  exit /b 1
)
if /i "%~1"=="check" (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Check
  pause
  exit /b 0
)
if /i "%~1"=="settings" (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Settings
  exit /b %errorlevel%
)
if /i "%~1"=="last" (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -UseSaved
  pause
  exit /b %errorlevel%
)
set "PICK=%~1"
if not "%PICK%"=="" goto :run

:menu
cls
echo ====================================================================
echo   GTA VI  -  VIctory-AMD Launcher  (RDNA2 / RDNA3 / RDNA4)
echo   In-game: F1 = Settings Menu   F8 / MMB = Mouse Camera
echo ====================================================================
echo.
echo   --- Xbox Series X Profile (full assets, sharp 1440p UI) ---
echo   1. Series X: 1080p -^> 1440p SDR        (Recommended for RX 6800)
echo   2. Series X: Native 2560x1440 SDR       (Sharpest 1440p)
echo   3. Series X: 900p  -^> 1440p SDR        (Faster GPU, Series X look)
echo   4. Series X: 720p  -^> 1440p SDR        (Fastest Series X)
echo   5. Series X: Native 4K (3840x2160)      (Stock 4K output)
echo.
echo   --- Xbox Series S Profile (lighter shadows/assets, 1080p UI) ---
echo   6. Series S: 720p  -^> 1080p (Stock)     (1280x720 scene)
echo   7. Series S: 626p  -^> 1080p (Sub-720p)  (1113x626 temporal scale)
echo   8. Series S: 540p  -^> 1080p (Fastest!)  (960x540 temporal scale)
echo.
echo   --- Saved / Tools ---
echo   L. Launch with saved settings (victory-amd-settings.txt / F1 menu)
echo   S. Edit saved AMD settings
echo   C. System ^& config check
echo   Q. Quit
echo.
choice /c 12345678LSCQ /n /m "Choose 1-8, L, S, C or Q: "
if errorlevel 12 goto :end
if errorlevel 11 (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Check
  echo.
  pause
  goto :menu
)
if errorlevel 10 (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Settings
  goto :menu
)
if errorlevel 9 (
  echo.
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -UseSaved
  goto :done
)
if errorlevel 8 (set "PICK=8") else if errorlevel 7 (set "PICK=7") else if errorlevel 6 (set "PICK=6") else if errorlevel 5 (set "PICK=5") else if errorlevel 4 (set "PICK=4") else if errorlevel 3 (set "PICK=3") else if errorlevel 2 (set "PICK=2") else (set "PICK=1")

:run
echo.
%PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Mode %PICK%

:done
echo.
pause
:end
