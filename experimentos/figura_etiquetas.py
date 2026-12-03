"""
figura_etiquetas.py — Tesis INFO-1197, Etapa 4
Figura del anexo: las 28 pilas de campo con las fases del criterio del co-guía
(conjunto oficial y casos atípicos).
Uso: python experimentos/figura_etiquetas.py [ruta.xlsx]
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))
from compostaje import COLORES, FASES  # noqa: E402
import conjunto_etapa4 as conj  # noqa: E402

warnings.filterwarnings("ignore")
ruta = sys.argv[1] if len(sys.argv) > 1 else "Compilacion_temperatura_compost.xlsx"
oficial, atipicas, _ = conj.cargar(ruta, "base")
campo = [s for s in oficial if s.metadatos["origen"] == "campo"] + atipicas
campo.sort(key=lambda s: int(s.nombre.split("_")[1]))
fig, axs = plt.subplots(7, 4, figsize=(11, 13), sharey=True)
for ax, s in zip(axs.ravel(), campo):
    n = len(s)
    for k in range(n):
        ax.axvspan(k, k + 1, color=COLORES[s.fase_ref[k]], alpha=0.75, lw=0)
    ax.plot(np.arange(n) + 0.5, s.temperaturas, "k", lw=1)
    ax.axhline(40, color="firebrick", ls=":", lw=0.8)
    at = s in atipicas
    ax.set_title(s.nombre.replace("_", " ").title() + ("  (atípica)" if at else ""), fontsize=8,
                 color="firebrick" if at else "k")
    ax.set_xlim(0, 80)
    ax.set_ylim(10, 72)
    ax.tick_params(labelsize=7)
for ax in axs.ravel()[len(campo):]:
    ax.axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORES[f], alpha=0.75) for f in FASES]
fig.legend(handles, FASES, loc="lower center", ncol=4, fontsize=9)
fig.tight_layout(rect=(0, 0.025, 1, 1))
fig.savefig("salida_etapa4/figuras/etiquetas_campo.png", dpi=150)
