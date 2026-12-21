from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = [("configs", "configs"), ("src/templates", "src/templates")]
for package in ("openpyxl", "lightgbm", "holidays", "statsmodels", "plotly"):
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
    "jinja2",
    "src.report",
    "src.dashboard_data",
    "src.registry",
    "plotly",
    "plotly.graph_objects",
    "plotly.offline",
]

a = Analysis(
    ["app_gui.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    hookspath=["pyinstaller_hooks"],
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
    name="SalesPlannerGUI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="SalesPlannerGUI",
)
