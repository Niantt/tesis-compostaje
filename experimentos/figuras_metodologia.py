"""
figuras_metodologia.py — Tesis INFO-1197, Etapa 4
Figuras de la metodología del informe final (pedidas en la retroalimentación de la Etapa 3):
  esquema_hibrido.png       diagrama de bloques del enfoque híbrido
  hibrido_paso_a_paso.png   el híbrido aplicado a una pila real, paso a paso
  fragmentos.png            cómo se generan los ejemplos (ventanas DTW y fragmentos KNN-DTW)
  particiones.png           cómo se dividen las curvas en LOO y en el bootstrap OOB

Uso: python experimentos/figuras_metodologia.py [ruta.xlsx]
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))
from compostaje import COLORES, FASES, IdentificadorHibrido, ModeloFases  # noqa: E402
from compostaje.compilacion import cargar_todo  # noqa: E402
from compostaje.identificadores import detectar_cambios, episodios_de_cambio, n_cambios_por_derivada  # noqa: E402
import conjunto_etapa4 as conj  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("salida_etapa4") / "figuras"
plt.rcParams.update({"font.size": 9})


def caja(ax, x, y, w, h, titulo, texto, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=color, ec="0.25", lw=1))
    ax.text(x + w / 2, y + h - 0.035, titulo, ha="center", va="top", weight="bold", fontsize=9)
    ax.text(x + w / 2, y + h - 0.1, texto, ha="center", va="top", fontsize=7.6, linespacing=1.35)


def flecha(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color="0.25", lw=1.2))


def esquema():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h, y = 0.175, 0.4, 0.45
    xs = [0.005, 0.205, 0.405, 0.605, 0.805]
    datos = [
        ("1. Curva diaria", "Mediciones de terreno\n→ un valor por día\n(interpolación PCHIP)\n→ suavizado\nSavitzky-Golay", "#eeeeee"),
        ("2. ¿Cuántos tramos?", "Derivada discreta\nΔT = T(d+1) − T(d)\nCada racha de ≥ 2 días\ncon |ΔT| ≥ 1 °C/día\naporta 2 límites", "#dbe9f6"),
        ("3. Puntos de cambio", "Binseg con costo\nlineal corta la curva\nen esos tramos.\nNo decide la fase:\nsolo dónde cortar", "#dbe9f6"),
        ("4. DTW por tramo", "Cada día se compara con\nlas ventanas de 21 días\nde las curvas etiquetadas.\nCosto del tramo = suma\nde sus distancias por fase", "#fde0cf"),
        ("5. Decisión final", "Viterbi elige la secuencia\nde menor costo que respeta\nel orden del proceso\n+ regla: termófila solo\nsi el tramo llega a 40 °C", "#d9f0d3"),
    ]
    for x, (t, s, c) in zip(xs, datos):
        caja(ax, x, y, w, h, t, s, c)
    for a, b in zip(xs[:-1], xs[1:]):
        flecha(ax, a + w, y + h / 2, b, y + h / 2)
    ax.text(0.392, 0.33, "Puntos de cambio: DÓNDE cambia la curva", ha="center", fontsize=9, color="#2b6cb0", weight="bold")
    ax.plot([0.205, 0.58], [0.4, 0.4], color="#2b6cb0", lw=2)
    ax.text(0.792, 0.33, "DTW + orden del proceso: QUÉ fase es cada tramo", ha="center", fontsize=9, color="#c05621", weight="bold")
    ax.plot([0.605, 0.98], [0.4, 0.4], color="#c05621", lw=2)
    ax.text(0.5, 0.2, "Transiciones permitidas: Mesófila → Termófila → Enfriamiento → Maduración, y Enfriamiento → Termófila "
            "(recalentamiento).\nLa serie debe comenzar en Mesófila. Resultado: una fase para cada día de la curva.",
            ha="center", fontsize=8.5, color="0.2")
    fig.savefig(OUT / "esquema_hibrido.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def paso_a_paso(oficial, crudo, pila="PILA_16"):
    s = next(x for x in oficial if x.nombre == pila)
    modelo = ModeloFases(21).entrenar([x for x in oficial if x is not s])   # sin la pila mostrada
    hib = IdentificadorHibrido(modelo, 2, "derivada", umbral_derivada=1.0)
    y = s.temperaturas
    n = len(y)
    d = np.arange(n)
    nc = n_cambios_por_derivada(y, 1.0)
    cambios = detectar_cambios(y, nc, "linear", "Binseg", 2)
    bordes = [0] + list(cambios) + [n]
    D = modelo.distancias(s, 2)
    costo = np.array([D[a:b].sum(axis=0) for a, b in zip(bordes[:-1], bordes[1:])])
    yi = s.metadatos.get("temp_interp", y)
    frio = np.array([yi[a:b].max() < 40 for a, b in zip(bordes[:-1], bordes[1:])])
    res = hib.identificar(s)

    fig = plt.figure(figsize=(11, 11))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 0.8, 1.7, 1], width_ratios=[1.6, 1], hspace=0.55, wspace=0.18)
    g = crudo[crudo.serie_id == pila]
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(g.t_dias, g.temp_c, "o", color="0.4", ms=4, label="Mediciones")
    ax1.plot(d + 0.5, y, "k", lw=1.5, label="Curva diaria suavizada")
    ax1.axhline(40, color="firebrick", ls=":", lw=1)
    ax1.set_title(f"Paso 1 · {pila}: {len(g)} mediciones en terreno → {n} días", loc="left", weight="bold")
    ax1.legend(fontsize=8)
    ax1.set_ylabel("°C")

    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    dy = np.diff(y)
    ax2.bar(d[:-1] + 1, dy, color=np.where(np.abs(dy) >= 1, "#2b6cb0", "0.75"), width=0.8)
    ax2.axhline(1, color="#2b6cb0", ls="--", lw=0.8)
    ax2.axhline(-1, color="#2b6cb0", ls="--", lw=0.8)
    eps = episodios_de_cambio(y, 1.0)
    for a, b in eps:
        ax2.axvspan(a + 0.5, b + 1.5, color="#2b6cb0", alpha=0.12)
    ax2.set_ylabel("ΔT (°C/día)")
    ax2.set_title(f"Paso 2 · derivada discreta: {len(eps)} rachas con |ΔT| ≥ 1 °C/día → {nc} puntos de cambio "
                  f"({nc + 1} tramos)", loc="left", weight="bold")

    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax3.plot(d + 0.5, y, "k", lw=1.5)
    for i, (a, b) in enumerate(zip(bordes[:-1], bordes[1:])):
        ax3.axvspan(a, b, color=["#f2f2f2", "#dedede"][i % 2], lw=0)
        ax3.text((a + b) / 2, 66, f"T{i + 1}", ha="center", fontsize=8, weight="bold")
    for c in cambios:
        ax3.axvline(c, color="#2b6cb0", lw=1)
    ax3.axhline(40, color="firebrick", ls=":", lw=1)
    ax3.set_ylim(10, 70)
    ax3.set_ylabel("°C")
    ax3.set_title("Paso 3 · puntos de cambio: dónde cortar", loc="left", weight="bold")

    ax4 = fig.add_subplot(gs[2, 1])
    rel = costo / costo.min(axis=1, keepdims=True)
    rel_m = np.where(np.isinf(rel), np.nan, rel)
    ax4.imshow(np.minimum(rel_m, 3), cmap="Oranges_r", aspect="auto", vmin=1, vmax=3)
    for i in range(len(costo)):
        for j in range(4):
            txt = "×" if (frio[i] and j == 1) else f"{rel[i, j]:.1f}"
            ax4.text(j, i, txt, ha="center", va="center", fontsize=6.8,
                     weight="bold" if rel[i, j] == 1 else "normal")
    ax4.set_xticks(range(4), [f[:5] + "." for f in FASES], fontsize=8)
    ax4.set_yticks(range(len(costo)), [f"T{i + 1}" for i in range(len(costo))], fontsize=8)
    ax4.set_title("Paso 4 · costo DTW de cada tramo\n(1,0 = fase más parecida; × = bajo 40 °C)", loc="left",
                  weight="bold", fontsize=9)

    ax5 = fig.add_subplot(gs[3, :], sharex=ax1)
    for fase, a, b in res.segmentos():
        ax5.axvspan(a, b, color=COLORES[fase], alpha=0.75, lw=0)
    ax5.plot(d + 0.5, y, "k", lw=1.5)
    ax5.axhline(40, color="firebrick", ls=":", lw=1)
    ref = s.fase_ref
    for k in range(n):
        ax5.add_patch(Rectangle((k, 8), 1, 4, color=COLORES[ref[k]], lw=0))
    ax5.text(n + 0.5, 10, "etiqueta", fontsize=7, va="center")
    ax5.set_ylim(8, 70)
    ax5.set_ylabel("°C")
    ax5.set_xlabel("Días")
    acierto = np.mean(res.fase_por_dia == ref)
    ax5.set_title(f"Paso 5 · Viterbi con el orden del proceso → fase de cada día ({acierto:.0%} de los días "
                  "coincide con la etiqueta, franja inferior)", loc="left", weight="bold")
    handles = [Rectangle((0, 0), 1, 1, color=COLORES[f], alpha=0.75) for f in FASES]
    ax5.legend(handles, FASES, fontsize=8, ncol=4, loc="upper right")
    ax1.set_xlim(0, n + 4)
    fig.savefig(OUT / "hibrido_paso_a_paso.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return dict(pila=pila, n=n, mediciones=len(g), rachas=len(eps), cambios=nc, acierto=acierto)


def fragmentos(oficial, pila="PILA_16", dia=20):
    s = next(x for x in oficial if x.nombre == pila)
    y = s.temperaturas
    n = len(y)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axs[0]
    for k in range(n):
        ax.add_patch(Rectangle((k, 10), 1, 3, color=COLORES[s.fase_ref[k]], lw=0))
    ax.plot(np.arange(n) + 0.5, y, "k", lw=1.3)
    a, b = max(0, dia - 10), min(n, dia + 11)
    ax.axvspan(a, b, color="#c05621", alpha=0.15)
    ax.plot(np.arange(a, b) + 0.5, y[a:b], color="#c05621", lw=3)
    for L, col, off in ((14, "#2f855a", 0), (7, "#38a169", 1.5), (3, "#68d391", 3)):
        ax.plot([dia - L + 1, dia + 1], [72 - off * 2] * 2, color=col, lw=4, solid_capstyle="butt")
        ax.text(dia - L + 0.6, 72 - off * 2, f"{L} d", ha="right", va="center", fontsize=7.5, color=col)
    ax.axvline(dia + 0.5, color="k", ls="--", lw=0.8)
    ax.text(dia + 1, 15, f"día {dia}\n({s.fase_ref[dia].lower()})", fontsize=8)
    ax.text((a + b) / 2, 62, "ventana DTW\n21 días centrada", ha="center", color="#c05621", fontsize=8)
    ax.set_ylim(8, 76)
    ax.set_xlim(0, n)
    ax.set_xlabel("Días")
    ax.set_ylabel("°C")
    ax.set_title(f"Ejemplos que aporta el día {dia} de la {pila}", loc="left", weight="bold")

    ax = axs[1]
    ax.axis("off")
    filas = [["", "DTW / híbrido", "KNN-DTW"],
             ["Ejemplo", "ventana de 21 días\ncentrada en el día", "fragmentos de 3, 7 y\n14 días que terminan\nen el día (causales)"],
             ["Etiqueta", "fase del día central", "fase del último día"],
             ["Por curva de\nn días", "n ventanas", "3·n fragmentos"],
             [f"{pila}\n({n} días)", f"{n} ventanas", f"{3 * n} fragmentos"],
             ["Conjunto oficial\n(28 curvas)", "2.046 ventanas", "6.138 fragmentos"]]
    t = ax.table(cellText=filas, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 2.9)
    for (r, c), cel in t.get_celld().items():
        if r == 0 or c == 0:
            cel.set_facecolor("#eeeeee")
    fig.tight_layout()
    fig.savefig(OUT / "fragmentos.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def particiones(oficial):
    N = len(oficial)
    orig = [s.metadatos["origen"] for s in oficial]
    rng = np.random.default_rng(7)
    sorteo = rng.integers(0, N, N)
    copias = np.bincount(sorteo, minlength=N)
    fig, axs = plt.subplots(2, 1, figsize=(11, 3.9))
    ax = axs[0]
    k = 9
    for i in range(N):
        col = "#fc9272" if i == k else "#9ecae1"
        ax.add_patch(Rectangle((i, 0), 0.85, 0.85, fc=col, ec="0.3" if orig[i] == "referencia" else "none", lw=1.2))
    ax.text(N + 0.5, 0.42, "×28 vueltas", va="center", fontsize=9)
    ax.set_title("Validación dejando una curva fuera (LOO): en cada vuelta 27 curvas entrenan (azul) y 1 se evalúa "
                 "(rojo); cada curva se evalúa una vez", loc="left", fontsize=9, weight="bold")
    ax = axs[1]
    perm = [i for i in rng.permutation(N) if copias[i] > 0]
    grupo_a = set(perm[:len(perm) // 2])
    for i in range(N):
        if copias[i] == 0:
            col = "#fc9272"
        else:
            col = "#c6dbef" if i in grupo_a else "#6baed6"
        ax.add_patch(Rectangle((i, 0), 0.85, 0.85, fc=col, ec="0.3" if orig[i] == "referencia" else "none", lw=1.2))
        if copias[i] > 1:
            ax.text(i + 0.42, 0.42, f"×{copias[i]}", ha="center", va="center", fontsize=7)
    oob = int((copias == 0).sum())
    ax.text(N + 0.5, 0.42, "×1.000\nrepeticiones", va="center", fontsize=9)
    ax.set_title(f"Bootstrap OOB (una repetición): se sortean 28 con reemplazo; {N - oob} distintas entrenan "
                 f"(claro: plantillas, oscuro: KNN) y las {oob} no sorteadas se evalúan (rojo)", loc="left",
                 fontsize=9, weight="bold")
    for a in axs:
        a.set_xlim(-0.2, N + 4)
        a.set_ylim(-0.3, 1.1)
        a.axis("off")
    fig.text(0.01, 0.01, "Borde negro: las 5 series de referencia. Las demás son pilas de campo. Todas las ventanas y "
             "fragmentos de una curva quedan siempre en el mismo grupo.", fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "particiones.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else "Compilacion_temperatura_compost.xlsx"
    OUT.mkdir(parents=True, exist_ok=True)
    oficial, _, _ = conj.cargar(ruta, "base")
    crudo, _, _ = cargar_todo(ruta)
    esquema()
    print(paso_a_paso(oficial, crudo))
    fragmentos(oficial)
    particiones(oficial)


if __name__ == "__main__":
    main()
