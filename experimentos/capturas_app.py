"""
capturas_app.py — Tesis INFO-1197, Etapa 4
Genera las capturas de la aplicación que se usan en el informe final:
  app_principal.png     una pila identificada con el híbrido (modelo de la Etapa 4)
  app_comparacion.png   comparación de tres pilas, con fechas
  app_aviso.png         pila que no supera 40 °C: aviso de validación
  reporte_pdf.png       primera página del reporte PDF exportado
  app_anotaciones.png   Pila 15 con sus anotaciones de campo importadas como manejos
  app_proyeccion.png    Pila 23 truncada al día 20 (proceso en curso) con la proyección
  reporte_comparacion.png  primera página del PDF de comparación
Los archivos CSV se generan desde la compilación de datos, tal como se registran
en terreno (fecha y temperatura con coma decimal).

Uso: QT_QPA_PLATFORM=offscreen python experimentos/capturas_app.py [ruta.xlsx]
"""

import subprocess

import pandas as pd
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.controlador import ControladorPrincipal  # noqa: E402
from app.vista import VentanaPrincipal  # noqa: E402
from compostaje.compilacion import cargar_todo  # noqa: E402


def csv_de_pila(crudo, pila, carpeta, notas=None, hasta_dia=None, sufijo=""):
    g = crudo[crudo.serie_id == pila].sort_values("fecha")
    if hasta_dia is not None:
        g = g[(g.fecha - g.fecha.min()).dt.days <= hasta_dia]
    obs = {}
    if notas is not None:
        for _, r in notas[notas.serie_id == pila].iterrows():
            obs[pd.Timestamp(r.fecha_o_rango).normalize()] = str(r.diagnostico)
    ruta = Path(carpeta) / f"{pila}{sufijo}.csv"
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("Fecha;Temperatura" + (";Observación" if notas is not None else "") + "\n")
        for fe, t in zip(g.fecha, g.temp_c):
            linea = f"{fe:%d-%m-%Y};{t:.1f}".replace(".", ",")
            if notas is not None:
                linea += ";" + obs.get(pd.Timestamp(fe).normalize(), "")
            f.write(linea + "\n")
    return str(ruta)


def esperar(app, ms=400):
    import time
    fin = time.time() + ms / 1000
    while time.time() < fin:
        app.processEvents()


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else "Compilacion_temperatura_compost.xlsx"
    out = Path("salida_etapa4") / "figuras"
    out.mkdir(parents=True, exist_ok=True)
    crudo, notas, _ = cargar_todo(ruta)
    tmp = tempfile.mkdtemp()
    app = QApplication.instance() or QApplication([])
    c = ControladorPrincipal(VentanaPrincipal)
    v = c.vista
    v.resize(1400, 820)
    v.show()
    tecnica = list(c.tecnicas)[0]

    c.abrir_archivo(csv_de_pila(crudo, "PILA_16", tmp))
    c.identificar_fases(tecnica)
    esperar(app)
    v.grab().save(str(out / "app_principal.png"))
    c.exportar(str(Path(tmp) / "reporte.pdf"))
    subprocess.run(["pdftoppm", "-r", "110", "-png", "-singlefile", str(Path(tmp) / "reporte.pdf"),
                    str(out / "reporte_pdf")], check=True)

    c.comparar([csv_de_pila(crudo, p, tmp) for p in ("PILA_9", "PILA_16", "PILA_23")], tecnica)
    esperar(app)
    v.grab().save(str(out / "app_comparacion.png"))
    c.exportar_comparacion(str(Path(tmp) / "comparacion.pdf"))
    subprocess.run(["pdftoppm", "-r", "80", "-png", "-singlefile", "-f", "1", "-l", "1",
                    str(Path(tmp) / "comparacion.pdf"), str(out / "reporte_comparacion")], check=True)

    c.abrir_archivo(csv_de_pila(crudo, "PILA_15", tmp, notas=notas))
    c.identificar_fases(tecnica)
    esperar(app)
    v.grab().save(str(out / "app_anotaciones.png"))

    c.abrir_archivo(csv_de_pila(crudo, "PILA_23", tmp, hasta_dia=20, sufijo="_en_curso"))
    c.identificar_fases(tecnica)
    esperar(app)
    v.grab().save(str(out / "app_proyeccion.png"))

    v.pestanas.setCurrentIndex(0) if hasattr(v, "pestanas") else None
    c.abrir_archivo(csv_de_pila(crudo, "PILA_21", tmp))
    c.identificar_fases(tecnica)
    esperar(app)
    v.grab().save(str(out / "app_aviso.png"))
    print("Capturas en", out)


if __name__ == "__main__":
    main()
