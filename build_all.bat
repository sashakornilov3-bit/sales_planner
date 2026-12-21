@echo off
setlocal
cd /d "%~dp0"
set "LOG=%~dp0build.log"

echo === build_all ===
call "%~dp0build_installer.bat" %*
if errorlevel 1 (
  echo.
  echo ERROR: build_all failed. See "%LOG%"
  if exist "%LOG%" powershell -command "Get-Content '%LOG%' -Tail 60"
  exit /b 1
)

echo.
echo === All artifacts ready ===
echo   dist\SalesPlanner\SalesPlanner.exe
echo   dist\SalesPlannerGUI\SalesPlannerGUI.exe
echo   dist\installer\SalesPlannerSetup.exe
echo   log: %LOG%
endlocal
