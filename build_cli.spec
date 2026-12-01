from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = [("configs", "configs")]
for package in ("openpyxl", "lightgbm", "holidays", "statsmodels"):
    datas += collect_data_files(package)
binaries = collect_dynamic_libs("lightgbm")
hidden = [
    "pandas",
    "pandas._libs",
    "openpyxl",
    "openpyxl.styles",
    "tkinter",
    "lightgbm",
    "yaml",
    "holidays",
    "pyarrow",
    "pyarrow.parquet",
    "statsmodels.tsa.holtwinters",
]

a = Analysis(
    ["app_cli.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SalesPlanner",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="SalesPlanner",
)
