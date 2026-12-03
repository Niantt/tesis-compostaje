"""
bootstrap_final.py — Tesis INFO-1197, Etapa 4
Validación bootstrap con curvas fuera de la bolsa (OOB) sobre el conjunto oficial
de la Etapa 4 (conjunto_etapa4.py), con el mismo protocolo de la Etapa 3:

  1. De las N curvas se sortean N con reemplazo (entrenamiento).
  2. Las curvas no sorteadas (OOB) se usan para evaluar.
  3. KNN-DTW: las curvas sorteadas distintas se dividen en dos grupos; el grupo A
     construye las plantillas de cada fase y el grupo B entrena KNN. Todas las
     copias de una curva quedan en el mismo grupo.
  4. DTW e híbrido se entrenan con todas las curvas sorteadas.
  5. Se repite R veces y se informa la media y el intervalo del 95 % (percentiles 2,5 y 97,5).

Uso: python experimentos/bootstrap_final.py [ruta.xlsx] [--repeticiones 1000] [--inicio 0]
     (--inicio permite repartir las repeticiones en varios procesos; resumir con --resumir)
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
from sklearn.metrics import f1_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))
from compostaje import FASES, IdentificadorDTW, IdentificadorHibrido, ModeloFases  # noqa: E402
from compostaje.knn_dtw import ClasificadorKNNDTW, PlantillasFase  # noqa: E402
import conjunto_etapa4 as conj  # noqa: E402

warnings.filterwarnings("ignore")
SEMILLA = 2026


def metricas(y, p):
    f1s = f1_score(y, p, labels=FASES, average=None, zero_division=0)
    return dict(f1_macro=f1s.mean(), exactitud=float(np.mean(y == p)),
                **{f"f1_{f.lower()}": v for f, v in zip(FASES, f1s)})


def correr(args, out):
    curvas, _, _ = conj.cargar(args.xlsx, "base")
    N = len(curvas)
    rng = np.random.default_rng(SEMILLA)
    sorteos = [rng.integers(0, N, N) for _ in range(args.repeticiones)]
    perm = [rng.permutation(N) for _ in range(args.repeticiones)]
    fin = min(args.repeticiones, args.inicio + (args.cantidad or args.repeticiones))
    registro, filas = [], []
    t0 = time.perf_counter()
    for rep in range(args.inicio, fin):
        sorteo = sorteos[rep]
        copias = np.bincount(sorteo, minlength=N)
        distintas = np.flatnonzero(copias)
        oob = np.flatnonzero(copias == 0)
        info = dict(rep=rep, distintas=len(distintas), oob=len(oob), pct_prueba=100 * len(oob) / N,
                    dias_entrenamiento=int(sum(copias[i] * len(curvas[i]) for i in distintas)),
                    dias_prueba=int(sum(len(curvas[i]) for i in oob)), evaluable=True)
        if len(oob) == 0 or len(distintas) < 2:
            info["evaluable"] = False
            registro.append(info)
            continue
        orden = [i for i in perm[rep] if copias[i] > 0]
        a, b = orden[:len(orden) // 2], orden[len(orden) // 2:]
        info.update(grupo_plantillas=len(a), grupo_knn=len(b))
        registro.append(info)
        y = np.concatenate([curvas[i].fase_ref for i in oob]).astype(str)

        plant = PlantillasFase().entrenar([curvas[i] for i in a for _ in range(copias[i])])
        knn = ClasificadorKNNDTW(plant, (3, 7, 14), k=3).entrenar([curvas[i] for i in b for _ in range(copias[i])])
        p = np.concatenate([knn.predecir(curvas[i]) for i in oob]).astype(str)
        filas.append(dict(rep=rep, metodo="KNN-DTW", **metricas(y, p)))

        modelo = ModeloFases(21).entrenar([curvas[i] for i in distintas for _ in range(copias[i])])
        for nombre, tec in (("DTW", IdentificadorDTW(modelo, 2)),
                            ("Híbrido", IdentificadorHibrido(modelo, 2, "derivada", umbral_derivada=1.0))):
            p = np.concatenate([tec.identificar(curvas[i]).fase_por_dia for i in oob]).astype(str)
            filas.append(dict(rep=rep, metodo=nombre, **metricas(y, p)))
        if (rep + 1) % 10 == 0 or rep + 1 == fin:
            print(f"  {rep + 1} · {time.perf_counter() - t0:.0f} s", flush=True)
            guardar(out, args.inicio, registro, filas)
    guardar(out, args.inicio, registro, filas)


def guardar(out, inicio, registro, filas):
    """Guarda lo avanzado: si el proceso se interrumpe, las repeticiones hechas no se pierden."""
    sufijo = f"_{inicio:04d}"
    pd.DataFrame(registro).to_csv(out / f"bootstrap_registro{sufijo}.csv", index=False)
    pd.DataFrame(filas).to_csv(out / f"bootstrap_resultados{sufijo}.csv", index=False)


def resumir(out):
    reg = pd.concat([pd.read_csv(f) for f in sorted(out.glob("bootstrap_registro_*.csv"))])
    res = pd.concat([pd.read_csv(f) for f in sorted(out.glob("bootstrap_resultados_*.csv"))])
    ev = reg[reg.evaluable]
    print(f"Repeticiones: {len(reg)} · evaluables: {len(ev)} · curvas OOB medias: {ev.oob.mean():.1f} "
          f"· % de prueba medio: {ev.pct_prueba.mean():.0f} % (rango {ev.pct_prueba.min():.0f}–{ev.pct_prueba.max():.0f} %)")
    cols = ["f1_macro"] + [f"f1_{f.lower()}" for f in FASES] + ["exactitud"]
    filas = []
    for m, g in res.groupby("metodo"):
        fila = dict(metodo=m, repeticiones=len(g))
        for c in cols:
            fila[f"{c}_media"] = g[c].mean()
            fila[f"{c}_p2.5"] = g[c].quantile(0.025)
            fila[f"{c}_p97.5"] = g[c].quantile(0.975)
        filas.append(fila)
    r = pd.DataFrame(filas).sort_values("f1_macro_media", ascending=False).round(3)
    r.to_csv(out / "bootstrap_resumen.csv", index=False)
    pd.DataFrame([dict(repeticiones=len(reg), evaluables=len(ev), oob_media=ev.oob.mean(),
                       pct_prueba_media=ev.pct_prueba.mean(), pct_prueba_min=ev.pct_prueba.min(),
                       pct_prueba_max=ev.pct_prueba.max(), dias_entrenamiento_media=ev.dias_entrenamiento.mean(),
                       dias_prueba_media=ev.dias_prueba.mean())]).round(1).to_csv(out / "bootstrap_particiones.csv", index=False)
    pd.set_option("display.width", 250)
    print(r[["metodo", "repeticiones", "f1_macro_media", "f1_macro_p2.5", "f1_macro_p97.5", "exactitud_media"]].to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for m, color in (("KNN-DTW", "#31a354"), ("DTW", "#2b8cbe"), ("Híbrido", "#e6550d")):
        ax.hist(res.loc[res.metodo == m, "f1_macro"], bins=np.linspace(0, 1, 41), alpha=0.6, color=color, label=m)
    ax.set_xlabel("F1 macro en las curvas fuera de la bolsa")
    ax.set_ylabel("Repeticiones")
    ax.legend()
    ax.set_title(f"Bootstrap OOB: {len(ev)} repeticiones evaluables de {len(reg)}", fontsize=10)
    fig.tight_layout()
    (out.parent / "figuras").mkdir(exist_ok=True)
    fig.savefig(out.parent / "figuras" / "bootstrap_final.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", default="Compilacion_temperatura_compost.xlsx")
    ap.add_argument("--repeticiones", type=int, default=1000)
    ap.add_argument("--inicio", type=int, default=0)
    ap.add_argument("--cantidad", type=int, default=0)
    ap.add_argument("--resumir", action="store_true")
    ap.add_argument("--salida", default="salida_etapa4")
    args = ap.parse_args()
    out = Path(args.salida) / "bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    if args.resumir:
        resumir(out)
    else:
        correr(args, out)


if __name__ == "__main__":
    main()
