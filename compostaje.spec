# -*- mode: python ; coding: utf-8 -*-
# Configuración de PyInstaller para generar el ejecutable de la aplicación (RNF-02).
# Uso (en Windows, con el entorno del proyecto activado):
#     pip install pyinstaller
#     python -m PyInstaller compostaje.spec
# El ejecutable queda en dist/FasesCompostaje/FasesCompostaje.exe
from PyInstaller.utils.hooks import collect_submodules

a = Analysis(
    ["app/main.py"],
    pathex=["."],
    datas=[("app/recursos/modelo_fases.npz", "app/recursos"),
           ("app/recursos/duraciones_fases.json", "app/recursos")],
    hiddenimports=collect_submodules("tslearn") + collect_submodules("ruptures")
                  + collect_submodules("sklearn.neighbors"),
    excludes=["tensorflow", "torch", "h5py"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="FasesCompostaje", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="FasesCompostaje")
