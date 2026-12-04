"""Proyección de la fecha de inicio de la maduración en una pila en curso.

Se basa en cuánto duraron las fases en las curvas etiquetadas del conjunto oficial:
  - si la pila está en enfriamiento, maduración = inicio del enfriamiento + duración
    del enfriamiento;
  - si está en la fase termófila, maduración = inicio de la termófila + duración de la
    termófila + duración del enfriamiento.
Se informa la mediana y el rango entre los percentiles 25 y 75. Es una estimación de
orientación: la variabilidad entre pilas es grande (Etapa 4, informe final).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .resultado import ResultadoFases
from .serie import FASES, SerieTemperatura


@dataclass
class Proyeccion:
    disponible: bool
    mensaje: str
    dia_p25: float | None = None
    dia_mediana: float | None = None
    dia_p75: float | None = None


def inicios(fases) -> dict:
    f = np.asarray(fases, dtype=object)
    return {x: (int(np.flatnonzero(f == x)[0]) if np.any(f == x) else None) for x in FASES}


def duraciones_desde_etiquetas(series) -> dict:
    """Duración (días) de la termófila y del enfriamiento en cada curva etiquetada completa."""
    term, enf, term_enf = [], [], []
    for s in series:
        i = inicios(s.fase_ref)
        t, e, m = i["Termófila"], i["Enfriamiento"], i["Maduración"]
        if t is not None and e is not None:
            term.append(e - t)
        if e is not None and m is not None:
            enf.append(m - e)
            if t is not None:
                term_enf.append(m - t)
    return {"termofila": term, "enfriamiento": enf, "termofila_enfriamiento": term_enf}


def guardar(duraciones: dict, ruta) -> None:
    Path(ruta).write_text(json.dumps(duraciones), encoding="utf-8")


def cargar(ruta) -> dict | None:
    ruta = Path(ruta)
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def proyectar(resultado: ResultadoFases, duraciones: dict, serie: SerieTemperatura | None = None) -> Proyeccion:
    actual = resultado.fase_actual()
    ultimo = len(resultado.fase_por_dia) - 1
    if actual == "Maduración":
        return Proyeccion(False, "La pila ya está en maduración.")
    if actual == "Mesófila":
        return Proyeccion(False, "Aún no comienza la fase termófila: no hay base para proyectar.")
    # inicio de la fase en curso (último tramo)
    ini = int(resultado.segmentos()[-1][1])
    clave = "enfriamiento" if actual == "Enfriamiento" else "termofila_enfriamiento"
    d = np.asarray(duraciones.get(clave, []), dtype=float)
    if len(d) < 3:
        return Proyeccion(False, "No hay suficientes curvas etiquetadas para proyectar.")
    p25, p50, p75 = (ini + np.percentile(d, q) for q in (25, 50, 75))

    def cuando(x):
        x = int(round(x))
        if serie is not None and serie.fecha_inicio is not None:
            return f"{serie.fecha_de_dia(x):%d-%m-%Y}"
        return f"día {x}"

    if ultimo > p75:
        return Proyeccion(True, f"La fase actual ya dura más que en el 75 % de las pilas de referencia: "
                                f"la maduración debería comenzar pronto (mediana: {cuando(p50)}).", p25, p50, p75)
    return Proyeccion(True, f"Maduración estimada hacia el {cuando(p50)} "
                            f"(rango habitual: {cuando(p25)} a {cuando(p75)}).", p25, p50, p75)
