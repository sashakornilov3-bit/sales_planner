@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "LOG=%~dp0build.log"
set "BUILD_LOG=%LOG%"

echo === Full build started %date% %time% === > "%LOG%"
echo Log: %LOG%
echo Log: %LOG%>>"%LOG%"

if /I "%~1"=="skip-build" (
  echo Skipping exe build - skip-build flag>>"%LOG%"
  echo Skipping exe build - skip-build flag
  goto :skip_build
)

echo === Building exe (PyInstaller) ===
echo === Building exe (PyInstaller) ===>>"%LOG%"
call "%~dp0build_windows.bat"
if errorlevel 1 (
  echo ERROR: build_windows.bat failed. See "%LOG%"
  echo --- last lines ---
  powershell -command "Get-Content '%LOG%' -Tail 80"
  echo === Full build FAILED %date% %time% ===>>"%LOG%"
  exit /b 1
)

:skip_build
if not exist "dist\SalesPlannerGUI\SalesPlannerGUI.exe" (
  echo ERROR: dist\SalesPlannerGUI\SalesPlannerGUI.exe not found. Build failed or was skipped.
  echo ERROR: missing dist\SalesPlannerGUI\SalesPlannerGUI.exe>>"%LOG%"
  exit /b 1
)
if not exist "dist\SalesPlanner\SalesPlanner.exe" (
  echo ERROR: dist\SalesPlanner\SalesPlanner.exe not found. Build failed or was skipped.
  echo ERROR: missing dist\SalesPlanner\SalesPlanner.exe>>"%LOG%"
  exit /b 1
)

if defined NSIS_PATH (
  if exist "%NSIS_PATH%\makensis.exe" (
    set "MAKENSIS=%NSIS_PATH%\makensis.exe"
  ) else if exist "%NSIS_PATH%" (
    set "MAKENSIS=%NSIS_PATH%"
  ) else (
    echo ERROR: NSIS_PATH is set but makensis.exe was not found there: %NSIS_PATH%
    echo ERROR: NSIS_PATH invalid: %NSIS_PATH%>>"%LOG%"
    exit /b 1
  )
) else (
  where makensis >nul 2>nul
  if errorlevel 1 (
    if exist "%ProgramFiles(x86)%\NSIS\makensis.exe" (
      set "MAKENSIS=%ProgramFiles(x86)%\NSIS\makensis.exe"
    ) else if exist "%ProgramFiles%\NSIS\makensis.exe" (
      set "MAKENSIS=%ProgramFiles%\NSIS\makensis.exe"
    ) else (
      echo ERROR: makensis.exe not found. Install NSIS, add it to PATH or set NSIS_PATH.
      echo ERROR: makensis.exe not found>>"%LOG%"
      exit /b 1
    )
  ) else (
    set "MAKENSIS=makensis"
  )
)

echo Using NSIS: %MAKENSIS%>>"%LOG%"
if not exist "dist\installer" mkdir "dist\installer"

echo === Building installer (NSIS) ===
echo === Building installer (NSIS) ===>>"%LOG%"
"%MAKENSIS%" /DAPP_VERSION=1.0.0 "installer\sales_planner.nsi" >>"%LOG%" 2>&1
if errorlevel 1 (
  echo ERROR: NSIS build failed. See "%LOG%"
  echo --- last lines ---
  powershell -command "Get-Content '%LOG%' -Tail 80"
  echo === Full build FAILED %date% %time% ===>>"%LOG%"
  exit /b 1
)

echo.
echo Built: dist\installer\SalesPlannerSetup.exe
echo Contains: SalesPlannerGUI.exe + SalesPlanner.exe (no Python required on target PC)
echo Log: %LOG%
echo === Full build OK %date% %time% ===>>"%LOG%"
endlocal
