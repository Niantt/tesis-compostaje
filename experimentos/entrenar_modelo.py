"""
entrenar_modelo.py — Tesis INFO-1197, Etapa 4
Construye el modelo de fases de DTW (ventanas etiquetadas de cada fase) con el
conjunto oficial de la Etapa 4 (5 series de referencia + pilas de campo
etiquetadas con el criterio del co-guía, sin las dudosas) y lo guarda para la
aplicación de escritorio.

Requiere haber ejecutado antes experimentos/etiquetado_criterio.py.
Uso: python experimentos/entrenar_modelo.py [ruta.xlsx]
Salidas: app/recursos/modelo_fases.npz y app/recursos/duraciones_fases.json
"""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))
from compostaje import ModeloFases, proyeccion  # noqa: E402
import conjunto_etapa4 as conj  # noqa: E402

ruta = sys.argv[1] if len(sys.argv) > 1 else "Compilacion_temperatura_compost.xlsx"
oficial, atipicas, _ = conj.cargar(ruta, "base")
modelo = ModeloFases(ventana=21).entrenar(oficial)
destino = RAIZ / "app" / "recursos" / "modelo_fases.npz"
destino.parent.mkdir(parents=True, exist_ok=True)
modelo.guardar(destino)
# duración de las fases en las curvas etiquetadas: base de la proyección de la maduración
duraciones = proyeccion.duraciones_desde_etiquetas(oficial)
proyeccion.guardar(duraciones, destino.with_name("duraciones_fases.json"))
print("Duraciones guardadas: " + ", ".join(f"{k} ({len(v)} curvas)" for k, v in duraciones.items()))
print(f"Modelo con {len(modelo.y)} ventanas de {len(oficial)} series "
      f"({len(atipicas)} pilas atípicas excluidas) -> {destino}")
