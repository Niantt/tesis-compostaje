"""
validar_proyeccion.py — Tesis INFO-1197, Etapa 4
Evalúa la proyección de la fecha de inicio de la maduración (compostaje/proyeccion.py)
dejando una curva fuera: para cada curva etiquetada con enfriamiento y maduración, se
proyecta la maduración desde el inicio del enfriamiento con las duraciones de las demás
curvas y se compara con la fecha etiquetada.
Uso: python experimentos/validar_proyeccion.py [ruta.xlsx]
"""
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))
from compostaje.proyeccion import inicios  # noqa: E402
import conjunto_etapa4 as conj  # noqa: E402

ruta = sys.argv[1] if len(sys.argv) > 1 else "Compilacion_temperatura_compost.xlsx"
oficial, _, _ = conj.cargar(ruta, "base")
casos = []
for s in oficial:
    i = inicios(s.fase_ref)
    if i["Enfriamiento"] is not None and i["Maduración"] is not None:
        casos.append((s.nombre, i["Enfriamiento"], i["Maduración"] - i["Enfriamiento"]))
err, dentro = [], 0
for k, (n, e, d) in enumerate(casos):
    otros = np.array([x[2] for j, x in enumerate(casos) if j != k], float)
    p25, p50, p75 = np.percentile(otros, [25, 50, 75])
    err.append(abs(p50 - d))
    dentro += p25 <= d <= p75
print(f"Curvas: {len(casos)} · error medio de la mediana: {np.mean(err):.1f} días "
      f"(mediana {np.median(err):.1f}) · dentro del rango 25-75 %: {dentro} de {len(casos)}")
