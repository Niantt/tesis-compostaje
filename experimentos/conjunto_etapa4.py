"""
conjunto_etapa4.py — Tesis INFO-1197, Etapa 4
Arma el conjunto de curvas etiquetadas de la Etapa 4:

  oficial   = 5 series de referencia (tesis doctoral y Peñailillo)
              + pilas de campo etiquetadas con el criterio del co-guía,
              excepto las marcadas como dudosas. Entrena y evalúa.
  atipicas  = pilas dudosas. No entrenan ni entran en las métricas; se analizan aparte.

Etiquetas de campo: salida_etapa4/etiquetado/propuesta_etiquetas.csv. Si existe
salida_etapa4/etiquetado/Etiquetado_revisado.xlsx (la planilla revisada por el
estudiante), se aplican sus decisiones: OK, Corregir (con los días corregidos) o
Dudosa. Las pilas sin revisión conservan la propuesta.

Variantes de los datos (sugeridas por el co-guía, evaluadas por separado y juntas):
  base       curva suavizada (Savitzky-Golay) y etiquetas del criterio
  limpieza   después del pico principal, la curva se reemplaza por su ajuste
             monótono decreciente (regresión isotónica): elimina los
             recalentamientos y deja la forma de la literatura (un solo pico)
  alargada   los recalentamientos sobre 40 °C se consideran parte de la fase
             termófila: el enfriamiento comienza después del último día >= 40 °C
             (sin pasar del inicio de la maduración)
  ambas      limpieza + alargada
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from compostaje import FASES
from compostaje.compilacion import cargar_conjunto

CARPETA = Path("salida_etapa4") / "etiquetado"
VARIANTES = ["base", "limpieza", "alargada", "ambas"]
UMBRAL = 40.0


def fases_por_dia(n, t, e, m):
    f = np.array(["Mesófila"] * n, dtype=object)
    for fase, ini in (("Termófila", t), ("Enfriamiento", e), ("Maduración", m)):
        if ini is not None and ini < n:
            f[int(ini):] = fase
    return f


def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else int(float(v))


def etiquetas_campo(carpeta=CARPETA):
    """{pila: dict(t, e, m, estado)} con la propuesta y, si existe, la revisión."""
    prop = pd.read_csv(carpeta / "propuesta_etiquetas.csv")
    et = {r.pila: dict(t=_num(r.termofila_dia), e=_num(r.enfriamiento_dia), m=_num(r.maduracion_dia),
                       estado=r.estado_sugerido, revisada=False) for r in prop.itertuples()}
    rev = carpeta / "Etiquetado_revisado.xlsx"
    if rev.exists():
        h = pd.read_excel(rev, sheet_name=0)
        for _, r in h.iterrows():
            pila, dec = r["Pila"], str(r.get("Revisión", "")).strip().capitalize()
            if pila not in et or dec in ("", "Nan"):
                continue
            et[pila]["revisada"] = True
            if dec == "Dudosa":
                et[pila]["estado"] = "Dudosa"
            else:
                et[pila]["estado"] = "OK"
                for k, col in (("t", "Corrección termófila (día)"), ("e", "Corrección enfriamiento (día)"),
                               ("m", "Corrección maduración (día)")):
                    if _num(r.get(col)) is not None:
                        et[pila][k] = _num(r.get(col))
    return et


def limpiar(y):
    """Curva con forma de la literatura: sin cambios hasta el pico principal y
    ajuste monótono decreciente desde ahí."""
    y = np.asarray(y, float).copy()
    p = int(np.argmax(y))
    if p < len(y) - 2:
        x = np.arange(len(y) - p)
        y[p:] = IsotonicRegression(increasing=False).fit_transform(x, y[p:])
    return y


def alargar(y, t, e, m):
    """Enfriamiento después del último día >= 40 °C (antes de la maduración)."""
    if t is None or e is None:
        return t, e, m
    fin = m if m is not None else len(y)
    arriba = np.flatnonzero(np.asarray(y[:fin]) >= UMBRAL)
    if len(arriba) and arriba[-1] + 1 > e:
        e = int(arriba[-1]) + 1
        if m is not None and e >= m:
            e = m
    return t, e, m


def _con_curva(s, y):
    s2 = copy.copy(s)
    s2.temperaturas = np.asarray(y, float)
    s2.metadatos = dict(s.metadatos)
    return s2


def cargar(ruta_xlsx, variante="base", preprocesador=None, carpeta=CARPETA):
    """Devuelve (oficial, atipicas, todas) para la variante indicada."""
    series, _, _ = cargar_conjunto(ruta_xlsx, preprocesador)
    et = etiquetas_campo(carpeta)
    limpia = variante in ("limpieza", "ambas")
    larga = variante in ("alargada", "ambas")
    oficial, atipicas = [], []
    for s in series:
        y = limpiar(s.temperaturas) if limpia else s.temperaturas
        s2 = _con_curva(s, y)
        if limpia:
            s2.metadatos["temp_interp"] = y
        if s.etiquetada:
            ref = s.fase_ref
            t, e, m = [int(np.flatnonzero(ref == f)[0]) if (ref == f).any() else None for f in FASES[1:]]
        elif s.nombre in et:
            t, e, m = et[s.nombre]["t"], et[s.nombre]["e"], et[s.nombre]["m"]
        else:
            continue
        if larga:
            t, e, m = alargar(s.temperaturas, t, e, m)
        s2.fase_ref = fases_por_dia(len(y), t, e, m)
        s2.metadatos["origen"] = "referencia" if s.etiquetada else "campo"
        if s.etiquetada or et[s.nombre]["estado"] != "Dudosa":
            oficial.append(s2)
        else:
            atipicas.append(s2)
    return oficial, atipicas, series
