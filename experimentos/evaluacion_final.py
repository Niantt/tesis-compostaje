"""
evaluacion_final.py — Tesis INFO-1197, Etapa 4
Validación final con el conjunto oficial de la Etapa 4 (conjunto_etapa4.py).

  1. Tamaño de los conjuntos: curvas, días por fase y fragmentos de entrenamiento.
  2. Comparación de técnicas (validación dejando una curva fuera, LOO):
     puntos de cambio, DTW, híbrido y KNN-DTW, con las mismas métricas de la Etapa 3.
  3. Variantes de los datos sugeridas por el co-guía (base, limpieza, fases
     alargadas y ambas), evaluadas con las mismas técnicas.
  4. Comparación con la Etapa 3: el híbrido entrenado solo con las 5 series de
     referencia, evaluado en las pilas de campo.
  5. Casos atípicos: las pilas dudosas se pasan por el modelo final entrenado con
     todo el conjunto oficial y se registra qué asigna cada técnica.

Uso: python experimentos/evaluacion_final.py [ruta.xlsx] [--variantes base,limpieza,alargada,ambas]
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))
from compostaje import (COLORES, FASES, IdentificadorDTW, IdentificadorHibrido,  # noqa: E402
                        IdentificadorPuntosCambio, ModeloFases)
from compostaje.knn_dtw import ClasificadorKNNDTW, IdentificadorKNNDTW, PlantillasFase  # noqa: E402
import conjunto_etapa4 as conj  # noqa: E402

warnings.filterwarnings("ignore")
VENTANA, RADIO = 21, 2
NOMBRES = {"base": "Sin cambios", "limpieza": "Limpieza", "alargada": "Fases alargadas", "ambas": "Limpieza + alargadas"}


def tecnicas(entrenamiento, con_knn=True):
    modelo = ModeloFases(VENTANA).entrenar(entrenamiento)
    t = {"Puntos de cambio": IdentificadorPuntosCambio(),
         "DTW": IdentificadorDTW(modelo, RADIO),
         "Híbrido": IdentificadorHibrido(modelo, RADIO, "derivada", umbral_derivada=1.0)}
    if con_knn:
        # KNN-DTW: la mitad de las curvas construye las plantillas y la otra entrena KNN
        orden = sorted(entrenamiento, key=lambda s: s.nombre)
        a, b = orden[::2], orden[1::2]
        plant = PlantillasFase().entrenar(a)
        t["KNN-DTW"] = IdentificadorKNNDTW(ClasificadorKNNDTW(plant, (3, 7, 14), k=3).entrenar(b))
    return t


def inicios(f):
    return [float(np.argmax(f == x)) if np.any(f == x) else np.nan for x in FASES[1:]]


def metricas(curvas, pred):
    yr, yp, err = [], [], []
    for s in curvas:
        p = np.asarray(pred[s.nombre], dtype=object)
        yr += list(s.fase_ref)
        yp += list(p)
        a, b = np.array(inicios(p)), np.array(inicios(s.fase_ref))
        err.append(np.where(np.isnan(a) & np.isnan(b), np.nan, np.abs(a - b)))
    f1s = f1_score(np.array(yr, str), np.array(yp, str), labels=FASES, average=None, zero_division=0)
    e = np.nanmean(np.array(err, float), axis=0)
    coh = np.mean([np.all(np.diff([FASES.index(x) for x in pred[s.nombre]]) >= 0) for s in curvas])
    return dict(exactitud=accuracy_score(np.array(yr, str), np.array(yp, str)), f1_macro=f1s.mean(),
                **{f"f1_{f.lower()}": v for f, v in zip(FASES, f1s)},
                error_termofila=e[0], error_enfriamiento=e[1], error_maduracion=e[2],
                error_medio_dias=np.nanmean(e), pct_sin_retrocesos=100 * coh)


def loo(oficial, con_knn=True):
    """Predicción de cada técnica en cada curva, entrenando con las demás."""
    pred = {}
    for i, s in enumerate(oficial):
        resto = [o for o in oficial if o is not s]
        for nombre, tec in tecnicas(resto, con_knn).items():
            pred.setdefault(nombre, {})[s.nombre] = np.asarray(tec.identificar(s).fase_por_dia, dtype=object)
    return pred


def tamanos(oficial, atipicas):
    filas = []
    for grupo, curvas in (("Referencia", [s for s in oficial if s.metadatos["origen"] == "referencia"]),
                          ("Campo (oficial)", [s for s in oficial if s.metadatos["origen"] == "campo"]),
                          ("Total oficial", oficial), ("Atípicas", atipicas)):
        fila = dict(grupo=grupo, curvas=len(curvas), dias=sum(len(s) for s in curvas))
        for f in FASES:
            fila[f"dias_{f.lower()}"] = int(sum((s.fase_ref == f).sum() for s in curvas))
        # fragmentos de entrenamiento: uno por día (DTW: ventana de 21 días centrada;
        # KNN-DTW: fragmentos causales de 3, 7 y 14 días que terminan en cada día)
        fila["ventanas_dtw"] = fila["dias"]
        fila["fragmentos_knn"] = 3 * fila["dias"]
        filas.append(fila)
    return pd.DataFrame(filas)


def figura_variantes(tabla, ruta):
    tec = ["Puntos de cambio", "DTW", "Híbrido", "KNN-DTW"]
    var = list(NOMBRES.values())
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(tec))
    w = 0.2
    colores = ["#444444", "#2b8cbe", "#e6550d", "#31a354"]
    for j, v in enumerate(var):
        sub = tabla[tabla.variante == v].set_index("tecnica").reindex(tec)
        axs[0].bar(x + (j - 1.5) * w, sub.f1_macro, w, label=v, color=colores[j])
        axs[1].bar(x + (j - 1.5) * w, sub.error_medio_dias, w, label=v, color=colores[j])
    for ax, t in zip(axs, ("F1 macro", "Error medio en el inicio de las fases (días)")):
        ax.set_xticks(x, tec)
        ax.set_title(t, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylim(0, 1)
    axs[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_atipicas(atipicas, pred, ruta):
    tec = list(pred)
    fig, axs = plt.subplots(len(atipicas), 1, figsize=(10, 2.1 * len(atipicas)), squeeze=False)
    for ax, s in zip(axs[:, 0], atipicas):
        n = len(s)
        y0 = 0
        for k, nombre in enumerate(["Criterio"] + tec):
            f = s.fase_ref if nombre == "Criterio" else pred[nombre][s.nombre]
            ini = 0
            for d in range(1, n + 1):
                if d == n or f[d] != f[ini]:
                    ax.axvspan(ini, d, ymin=1 - (k + 1) / (len(tec) + 1), ymax=1 - k / (len(tec) + 1),
                               color=COLORES[f[ini]], alpha=0.75, lw=0)
                    ini = d
        ax2 = ax.twinx()
        ax2.plot(np.arange(n) + 0.5, s.temperaturas, color="k", lw=1.3)
        ax2.axhline(40, color="firebrick", ls=":", lw=1)
        ax2.set_ylim(5, 75)
        ax2.set_ylabel("°C", fontsize=8)
        ax.set_yticks(1 - (np.arange(len(tec) + 1) + 0.5) / (len(tec) + 1), ["Criterio"] + tec, fontsize=7)
        ax.set_xlim(0, n)
        ax.set_title(s.nombre, fontsize=9, loc="left")
    axs[-1, 0].set_xlabel("Días")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORES[f], alpha=0.75) for f in FASES]
    fig.legend(handles, FASES, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", default="Compilacion_temperatura_compost.xlsx")
    ap.add_argument("--variantes", default=",".join(conj.VARIANTES))
    ap.add_argument("--salida", default="salida_etapa4")
    args = ap.parse_args()
    out = Path(args.salida)
    (out / "figuras").mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    oficial, atipicas, todas = conj.cargar(args.xlsx, "base")
    tam = tamanos(oficial, atipicas)
    tam.to_csv(out / "tamano_conjuntos.csv", index=False)
    print("Tamaño de los conjuntos:\n", tam.to_string(index=False))

    # 2 y 3. LOO por variante
    filas, preds = [], {}
    for v in args.variantes.split(","):
        t0 = time.perf_counter()
        of, _, _ = conj.cargar(args.xlsx, v)
        pred = loo(of)
        preds[v] = (of, pred)
        for nombre, p in pred.items():
            filas.append(dict(variante=NOMBRES[v], tecnica=nombre, **metricas(of, p)))
            campo = [s for s in of if s.metadatos["origen"] == "campo"]
            filas[-1].update({"f1_macro_campo": metricas(campo, p)["f1_macro"],
                              "error_medio_campo": metricas(campo, p)["error_medio_dias"]})
        print(f"  variante {v}: {time.perf_counter() - t0:.0f} s")
    tabla = pd.DataFrame(filas)
    tabla.round(3).to_csv(out / "evaluacion_loo.csv", index=False)
    print("\n", tabla[["variante", "tecnica", "exactitud", "f1_macro", "error_termofila", "error_enfriamiento",
                       "error_maduracion", "error_medio_dias", "pct_sin_retrocesos", "f1_macro_campo"]]
          .round(2).to_string(index=False))
    if len(tabla.variante.unique()) > 1:
        figura_variantes(tabla, out / "figuras" / "variantes.png")

    # 4. Etapa 3: híbrido entrenado solo con las 5 series de referencia, en las pilas de campo
    ref = [s for s in oficial if s.metadatos["origen"] == "referencia"]
    campo = [s for s in oficial if s.metadatos["origen"] == "campo"]
    antes = tecnicas(ref, con_knn=False)["Híbrido"]
    p_antes = {s.nombre: np.asarray(antes.identificar(s).fase_por_dia, dtype=object) for s in campo}
    p_ahora = {s.nombre: preds["base"][1]["Híbrido"][s.nombre] for s in campo} if "base" in preds else None
    comp = [dict(modelo="Etapa 3 (5 series de referencia)", **metricas(campo, p_antes))]
    if p_ahora:
        comp.append(dict(modelo="Etapa 4 (referencia + campo, LOO)", **metricas(campo, p_ahora)))
    comp = pd.DataFrame(comp)
    comp.round(3).to_csv(out / "etapa3_vs_etapa4_campo.csv", index=False)
    print("\nHíbrido en las pilas de campo:\n", comp.round(2).to_string(index=False))

    # 5. Casos atípicos con el modelo final (todo el conjunto oficial, variante base)
    final = tecnicas(oficial)
    p_at = {n: {s.nombre: np.asarray(t.identificar(s).fase_por_dia, dtype=object) for s in atipicas}
            for n, t in final.items()}
    filas = []
    for s in atipicas:
        fila = dict(pila=s.nombre, temp_max=round(float(s.temperaturas.max()), 1))
        for n in p_at:
            f = p_at[n][s.nombre]
            fila[f"{n}: fases"] = " → ".join(dict.fromkeys(f))
            fila[f"{n}: días termófila"] = int((f == "Termófila").sum())
        filas.append(fila)
    at = pd.DataFrame(filas)
    at.to_csv(out / "casos_atipicos.csv", index=False)
    print("\nCasos atípicos:\n", at.to_string(index=False))
    figura_atipicas(atipicas, p_at, out / "figuras" / "casos_atipicos.png")


if __name__ == "__main__":
    main()
