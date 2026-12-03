"""
detalle_por_curva.py — Tesis INFO-1197, Etapa 4
Resultados de la validación LOO (variante base) curva por curva, y métricas
restringidas a las 5 series de referencia (para compararlas con las Etapas 2 y 3,
que solo se evaluaron en esas series).

Salidas (salida_etapa4/): loo_por_curva.csv, loo_referencia.csv
Uso: python experimentos/detalle_por_curva.py [ruta.xlsx]
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))
from compostaje import FASES  # noqa: E402
import conjunto_etapa4 as conj  # noqa: E402
from evaluacion_final import loo, metricas  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else "Compilacion_temperatura_compost.xlsx"
    out = Path("salida_etapa4")
    oficial, _, _ = conj.cargar(ruta, "base")
    pred = loo(oficial)
    filas = []
    for s in oficial:
        for t, p in pred.items():
            pp = np.asarray(p[s.nombre], dtype=str)
            filas.append(dict(curva=s.nombre, origen=s.metadatos["origen"], tecnica=t, dias=len(s),
                              exactitud=float(np.mean(pp == np.asarray(s.fase_ref, dtype=str))),
                              f1_macro=f1_score(np.asarray(s.fase_ref, dtype=str), pp, labels=FASES,
                                                average="macro", zero_division=0)))
    pc = pd.DataFrame(filas).round(3)
    pc.to_csv(out / "loo_por_curva.csv", index=False)
    ref = [s for s in oficial if s.metadatos["origen"] == "referencia"]
    r = pd.DataFrame([dict(tecnica=t, **metricas(ref, p)) for t, p in pred.items()]).round(3)
    r.to_csv(out / "loo_referencia.csv", index=False)
    pd.set_option("display.width", 220)
    print(r[["tecnica", "exactitud", "f1_macro", "error_medio_dias"]].to_string(index=False))
    print(pc[pc.tecnica == "Híbrido"].sort_values("exactitud").to_string(index=False))


if __name__ == "__main__":
    main()
