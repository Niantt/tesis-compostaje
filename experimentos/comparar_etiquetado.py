"""
comparar_etiquetado.py — Tesis INFO-1197, Etapa 4
Compara, pila por pila, las fases que asignaba el software al cierre de la Etapa 3
(enfoque híbrido entrenado con las 5 series etiquetadas) con la propuesta de
etiquetas según el criterio del profesor co-guía (etiquetado_criterio.py).

Sirve para revisar el etiquetado: donde ambos coinciden, la propuesta es
confiable; donde difieren, conviene mirar la curva con más cuidado.

Salidas (salida_etapa4/etiquetado/):
  comparacion_antes_despues.csv   coincidencia por pila y diferencia de días por fase
  Comparacion_etiquetado.pdf      resumen y una página por pila con ambas propuestas

Requiere haber ejecutado antes experimentos/etiquetado_criterio.py.
Uso: python experimentos/comparar_etiquetado.py [ruta.xlsx]
"""

import sys
import textwrap
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))
from compostaje import COLORES, FASES, IdentificadorHibrido, ModeloFases  # noqa: E402
from compostaje.compilacion import cargar_conjunto, cargar_todo  # noqa: E402
from etiquetado_criterio import fases_por_dia  # noqa: E402

warnings.filterwarnings("ignore")
ORDEN = {f: i for i, f in enumerate(FASES)}


def inicios(fpd):
    """Primer día de cada fase en una secuencia diaria (None si no aparece)."""
    return {f: (int(np.flatnonzero(fpd == f)[0]) if (fpd == f).any() else None) for f in FASES[1:]}


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else "Compilacion_temperatura_compost.xlsx"
    out = Path("salida_etapa4") / "etiquetado"
    prop = pd.read_csv(out / "propuesta_etiquetas.csv")
    crudo, _, _ = cargar_todo(ruta)
    series, _, _ = cargar_conjunto(ruta)
    etiquetadas = [s for s in series if s.etiquetada]
    modelo = ModeloFases().entrenar(etiquetadas)
    hibrido = IdentificadorHibrido(modelo, n_tramos="derivada", umbral_derivada=1.0)

    filas, paginas = [], []
    for s in series:
        if s.nombre not in set(prop.pila):
            continue
        p = prop[prop.pila == s.nombre].iloc[0]
        n = len(s.temperaturas)
        dia = lambda v: None if pd.isna(v) else int(v)  # noqa: E731
        nuevo = fases_por_dia(n, dia(p.termofila_dia), dia(p.enfriamiento_dia), dia(p.maduracion_dia))
        antes = np.asarray(hibrido.identificar(s).fase_por_dia, dtype=object)[:n]
        coincide = float(np.mean(antes == nuevo))
        ia, inu = inicios(antes), inicios(nuevo)
        # El híbrido puede volver a termófila (recalentamiento): se cuenta aparte
        vueltas = int(sum(ORDEN[b] < ORDEN[a] for a, b in zip(antes[:-1], antes[1:])))
        fila = dict(pila=s.nombre, estado_sugerido=p.estado_sugerido,
                    coincidencia=round(100 * coincide), retrocesos_hibrido=vueltas)
        for f in FASES[1:]:
            a, b = ia[f], inu[f]
            fila[f"antes_{f}"] = a
            fila[f"criterio_{f}"] = b
            fila[f"dif_{f}"] = (abs(a - b) if a is not None and b is not None
                                else ("solo antes" if a is not None else ("solo criterio" if b is not None else "")))
        filas.append(fila)
        paginas.append((s, p, antes, nuevo, fila))

    tabla = pd.DataFrame(filas).sort_values("coincidencia")
    tabla.to_csv(out / "comparacion_antes_despues.csv", index=False)
    print(tabla.to_string(index=False))

    c_fecha = crudo.groupby("serie_id")["fecha"].min()
    with PdfPages(out / "Comparacion_etiquetado.pdf") as pdf:
        # Resumen
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        orden = tabla.sort_values("coincidencia")
        colores = ["#c0392b" if v < 70 else ("#e67e22" if v < 85 else "#27ae60") for v in orden.coincidencia]
        ax.barh(orden.pila, orden.coincidencia, color=colores)
        for y, (v, est) in enumerate(zip(orden.coincidencia, orden.estado_sugerido)):
            ax.text(v + 1, y, f"{v} %" + ("  (dudosa)" if est == "Dudosa" else ""), va="center", fontsize=8)
        ax.set_xlim(0, 112)
        ax.set_xlabel("Días en que coinciden ambas propuestas (%)")
        ax.set_title("Software de la Etapa 3 (híbrido) frente al criterio del profesor Andrés", loc="left", fontsize=14)
        ax.axvline(85, color="0.5", ls=":", lw=1)
        ax.axvline(70, color="0.5", ls=":", lw=1)
        ax.grid(axis="x", alpha=0.3)
        media = tabla.coincidencia.mean()
        fig.text(0.07, 0.025,
                 f"Coincidencia media: {media:.0f} %.  Verde: 85 % o más (revisión rápida).  Naranjo: 70–84 %.  "
                 "Rojo: menos de 70 % (mirar con cuidado).\nLas pilas están ordenadas de menor a mayor coincidencia: "
                 "en ese mismo orden aparecen en las páginas siguientes.", fontsize=10)
        fig.subplots_adjust(left=0.1, bottom=0.12)
        pdf.savefig(fig)
        plt.close(fig)

        for nombre in orden.pila:
            s, p, antes, nuevo, fila = next(x for x in paginas if x[0].nombre == nombre)
            f0 = pd.Timestamp(c_fecha[nombre]).normalize()
            n = len(s.temperaturas)
            fechas = f0 + pd.to_timedelta(np.arange(n), unit="D")
            c = crudo[crudo.serie_id == nombre]
            fig = plt.figure(figsize=(11.7, 8.3))
            gs = fig.add_gridspec(3, 1, height_ratios=[6, 0.8, 0.8], hspace=0.08)
            ax = fig.add_subplot(gs[0])
            ax.plot(c["fecha"], c["temp_c"], "o", color="0.35", ms=5)
            ax.plot(fechas + pd.Timedelta(hours=12), s.temperaturas, color="k", lw=1.4)
            ax.axhline(40, color="firebrick", ls=":", lw=1)
            ax.axhline(55, color="0.4", ls=":", lw=1)
            ax.set_ylim(5, 75)
            ax.set_ylabel("Temperatura (°C)")
            ax.grid(alpha=0.3)
            ax.tick_params(labelbottom=False)
            ax.set_title(f"{nombre}   ·   coinciden {fila['coincidencia']} % de los días"
                         + ("   ·   propuesta: dudosa" if p.estado_sugerido == "Dudosa" else ""),
                         loc="left", fontsize=13)
            difiere = antes != nuevo
            for k in np.flatnonzero(difiere):
                ax.axvspan(fechas[k], fechas[k] + pd.Timedelta(days=1), color="0.85", lw=0, zorder=0)
            for i, (etq, fpd) in enumerate((("Antes: software Etapa 3", antes), ("Ahora: criterio Andrés", nuevo))):
                b = fig.add_subplot(gs[1 + i], sharex=ax)
                ini = 0
                for k in range(1, n + 1):
                    if k == n or fpd[k] != fpd[ini]:
                        b.axvspan(fechas[ini], fechas[k - 1] + pd.Timedelta(days=1), color=COLORES[fpd[ini]], alpha=0.8, lw=0)
                        ini = k
                b.set_yticks([])
                b.set_ylabel(etq, rotation=0, ha="right", va="center", fontsize=10)
                if i == 0:
                    b.tick_params(labelbottom=False)
            b.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
            b.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m"))
            ax.set_xlim(fechas[0], fechas[-1] + pd.Timedelta(days=1))
            handles = [plt.Rectangle((0, 0), 1, 1, color=COLORES[f], alpha=0.8) for f in FASES]
            handles.append(plt.Rectangle((0, 0), 1, 1, color="0.85"))
            ax.legend(handles, FASES + ["Días en que difieren"], loc="upper right", fontsize=9)
            lineas = []
            for f in FASES[1:]:
                a, bb = fila[f"antes_{f}"], fila[f"criterio_{f}"]
                fa = lambda d: "—" if d is None else f"día {d} ({(f0 + pd.Timedelta(days=d)):%d-%m})"  # noqa: E731
                lineas.append(f"{f}: antes {fa(a)}, ahora {fa(bb)}")
            texto = "Inicio de cada fase  →  " + "\n".join(lineas)
            if fila["retrocesos_hibrido"]:
                texto += (f"\nEl software de la Etapa 3 vuelve {fila['retrocesos_hibrido']} vez/veces a una fase anterior "
                          "(por ejemplo, un recalentamiento marcado como termófila).")
            if isinstance(p.observaciones, str):
                texto += "\n" + "\n".join(textwrap.wrap("Observaciones del criterio: " + p.observaciones, 150))
            fig.text(0.13, 0.02, texto, fontsize=9.5, va="bottom")
            fig.subplots_adjust(left=0.2, right=0.97, top=0.94, bottom=0.17)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"\nCoincidencia media: {tabla.coincidencia.mean():.1f} %")


if __name__ == "__main__":
    main()
