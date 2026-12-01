@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
py -3 -m pip install -r requirements.txt pyinstaller || exit /b 1
py -3 -m PyInstaller build_cli.spec --noconfirm --clean || exit /b 1
py -3 -m PyInstaller build_gui.spec --noconfirm --clean || exit /b 1
echo.
echo Built: dist\SalesPlanner\SalesPlanner.exe and dist\SalesPlannerGUI\SalesPlannerGUI.exe
echo Data:  %%LOCALAPPDATA%%\SalesPlanner\data
endlocal
