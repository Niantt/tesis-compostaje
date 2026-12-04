"""Resumen de varias pilas para compararlas (US-10, RF-08)."""

import numpy as np
import pandas as pd

from .resultado import ResultadoFases
from .indicadores import calcular as calcular_indicadores
from .serie import FASES, SerieTemperatura


def resumir(serie: SerieTemperatura, resultado: ResultadoFases) -> dict:
    """Indicadores de una pila: duración, temperatura máxima y días e inicio de cada fase.

    `serie` es la serie preprocesada (periodo diario) sobre la que se identificaron las fases.
    """
    fases = resultado.fase_por_dia
    fila = dict(pila=serie.nombre, dias=int(round(serie.duracion())),
                t_max=round(float(np.max(serie.temperaturas)), 1),
                dia_t_max=int(np.argmax(serie.temperaturas)),
                dias_sobre_40=int(np.sum(serie.temperaturas >= 40)))
    for f in FASES:
        idx = np.flatnonzero(fases == f)
        fila[f"inicio_{f.lower()}"] = int(idx[0]) if len(idx) else None
        fila[f"dias_{f.lower()}"] = int(len(idx))
    fila["fecha_inicio_registro"] = (serie.fecha_de_dia(0).strftime("%d-%m-%Y")
                                     if serie.fecha_inicio is not None else None)
    for f in FASES:
        d = fila[f"inicio_{f.lower()}"]
        fila[f"fecha_inicio_{f.lower()}"] = (serie.fecha_de_dia(d).strftime("%d-%m-%Y")
                                             if d is not None and serie.fecha_inicio is not None else None)
    fila["recalentamientos"] = max(0, sum(1 for s in resultado.segmentos() if s[0] == "Termófila") - 1)
    ind = calcular_indicadores(serie, resultado)
    fila["higienizacion_55"] = "Sí" if ind.higienizacion else "No"
    fila["arranque_tardio"] = "Sí" if ind.inicio_tardio else "No"
    fila["fase_actual"] = resultado.fase_actual()
    fila["coherente"] = resultado.es_coherente()
    return fila


def tabla_comparacion(pares) -> pd.DataFrame:
    """Tabla con una fila por pila a partir de pares (serie, resultado)."""
    return pd.DataFrame([resumir(s, r) for s, r in pares])
