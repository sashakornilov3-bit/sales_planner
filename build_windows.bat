@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set PYTHONUTF8=1

if not defined BUILD_LOG (
  set "LOG=%~dp0build.log"
  echo === Build started %date% %time% === > "%LOG%"
) else (
  set "LOG=%BUILD_LOG%"
  echo === EXE build started %date% %time% === >> "%LOG%"
)

set "PYCMD="
if defined PYTHON_EXE (
  "%PYTHON_EXE%" -c "import sys" >nul 2>nul
  if errorlevel 1 (
    echo ERROR: PYTHON_EXE is set but does not work: %PYTHON_EXE%
    echo ERROR: PYTHON_EXE is set but does not work: %PYTHON_EXE%>>"%LOG%"
    exit /b 1
  )
  set "PYCMD=%PYTHON_EXE%"
)

if not defined PYCMD (
  where py >nul 2>nul
  if %errorlevel%==0 (
    for /f "delims=" %%P in ('py -3 -c "import sys,tkinter; print(sys.executable)" 2^>nul') do (
      set "PYCMD=%%P"
    )
    if not defined PYCMD (
      for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
        set "PYCMD=%%P"
      )
    )
  )
)

if not defined PYCMD (
  for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)" 2^>nul') do (
    set "PYCMD=%%P"
  )
)

if not defined PYCMD (
  echo ERROR: Python not found. Install Python 3.10+ or set PYTHON_EXE.
  echo ERROR: Python not found>>"%LOG%"
  exit /b 1
)

echo Using Python: %PYCMD%
echo Using Python: %PYCMD%>>"%LOG%"
"%PYCMD%" --version >>"%LOG%" 2>&1

"%PYCMD%" -c "import tkinter" >nul 2>nul
if errorlevel 1 (
  echo ERROR: tkinter is not available in this Python.
  echo Install Python from python.org with "tcl/tk and IDLE", or set PYTHON_EXE to a Python that has tkinter.
  echo ERROR: tkinter is not available in %PYCMD%>>"%LOG%"
  "%PYCMD%" -c "import tkinter" >>"%LOG%" 2>&1
  exit /b 1
)
echo Tkinter: OK>>"%LOG%"

echo Installing dependencies...
"%PYCMD%" -m pip install -r requirements.txt pyinstaller >>"%LOG%" 2>&1
if errorlevel 1 (
  echo ERROR: pip install failed. See build.log
  echo --- last lines ---
  powershell -command "Get-Content '%LOG%' -Tail 40"
  exit /b 1
)

echo Building CLI...
"%PYCMD%" -m PyInstaller build_cli.spec --noconfirm --clean >>"%LOG%" 2>&1
if errorlevel 1 (
  echo ERROR: CLI build failed. See build.log
  powershell -command "Get-Content '%LOG%' -Tail 60"
  exit /b 1
)

echo Building GUI...
"%PYCMD%" -m PyInstaller build_gui.spec --noconfirm --clean >>"%LOG%" 2>&1
if errorlevel 1 (
  echo ERROR: GUI build failed. See build.log
  powershell -command "Get-Content '%LOG%' -Tail 60"
  exit /b 1
)

echo.
echo Built: dist\SalesPlanner\SalesPlanner.exe and dist\SalesPlannerGUI\SalesPlannerGUI.exe
echo Data:  %%LOCALAPPDATA%%\SalesPlanner\data
echo Installer: run build_all.bat (or build_installer.bat). Requires NSIS / makensis.
echo === EXE build OK %date% %time% ===>>"%LOG%"
endlocal
