"""Exportación del resultado (RF-07, US-07): fases por día en CSV y reporte en PDF."""

from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from .resultado import ResultadoFases  # noqa: E402
from .serie import COLORES, FASES, SerieTemperatura  # noqa: E402


class ExportadorReporte:

    def exportar_csv(self, serie: SerieTemperatura, resultado: ResultadoFases, ruta) -> None:
        df = pd.DataFrame({"dia": serie.tiempos.astype(int),
                           "temperatura_suavizada_c": serie.temperaturas.round(2),
                           "fase": resultado.fase_por_dia})
        if serie.fecha_inicio is not None:
            df.insert(0, "fecha", [serie.fecha_de_dia(d).strftime("%d-%m-%Y") for d in serie.tiempos])
        df.to_csv(ruta, index=False, encoding="utf-8-sig")

    def tabla_tramos(self, serie: SerieTemperatura, resultado: ResultadoFases) -> pd.DataFrame:
        """Un tramo por fila: fase, día de inicio y de término, duración y fechas si existen."""
        filas = []
        for fase, ini, fin in resultado.segmentos():
            fila = {"Fase": fase, "Desde (día)": int(ini), "Hasta (día)": int(fin) - 1, "Días": int(fin - ini)}
            if serie.fecha_inicio is not None:
                fila["Desde"] = serie.fecha_de_dia(ini).strftime("%d-%m-%Y")
                fila["Hasta"] = serie.fecha_de_dia(fin - 1).strftime("%d-%m-%Y")
            filas.append(fila)
        return pd.DataFrame(filas)

    def exportar_pdf(self, serie: SerieTemperatura, resultado: ResultadoFases, ruta,
                     cruda: SerieTemperatura | None = None, avisos=(), nombre: str = "",
                     indicadores=None, manejos=(), proyeccion=None) -> None:
        """Reporte de una página: curva con las fases, resumen, tramos y avisos de validación."""
        tramos = self.tabla_tramos(serie, resultado)
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 vertical
        fig.text(0.07, 0.955, "Reporte de fases del compostaje", fontsize=17, weight="bold")
        fig.text(0.07, 0.932, f"Registro: {nombre or serie.nombre}    ·    Técnica: {resultado.tecnica}    ·    "
                 f"Generado: {datetime.now():%d-%m-%Y %H:%M}", fontsize=9, color="0.3")

        ax = fig.add_axes([0.09, 0.56, 0.86, 0.34])
        f = resultado.fase_por_dia
        t = resultado.tiempos
        for fase, ini, fin in resultado.segmentos():
            ax.axvspan(ini, fin, color=COLORES[fase], alpha=0.7, lw=0)
        if cruda is not None:
            ax.plot(cruda.tiempos, cruda.temperaturas, "o", color="0.35", ms=3.5, label="Mediciones")
        ax.plot(serie.tiempos + 0.5, serie.temperaturas, color="k", lw=1.4, label="Curva suavizada")
        ax.axhline(40, color="firebrick", ls=":", lw=1)
        ax.axhline(55, color="0.4", ls=":", lw=1)
        for m in manejos:                       # manejos registrados: línea vertical con su tipo
            if m.tipo == "Anotación de campo":
                ax.axvline(m.dia + 0.5, color="#7fa7d4", lw=0.8, ls=":")
                continue
            ax.axvline(m.dia + 0.5, color="#2b6cb0", lw=1, ls="--")
            ax.text(m.dia + 0.8, ax.get_ylim()[1], m.tipo, rotation=90, va="top", fontsize=7, color="#2b6cb0")
        ax.set_xlim(t[0], t[-1] + 1)
        ax.set_xlabel("Días desde el inicio del registro")
        ax.set_ylabel("Temperatura (°C)")
        ax.grid(alpha=0.3)
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORES[x], alpha=0.7) for x in FASES]
        ax.legend(handles, FASES, loc="upper right", fontsize=8, ncol=2)

        dur = resultado.duracion_por_fase()
        resumen = [f"Fase actual (último día registrado): {resultado.fase_actual()}",
                   f"Días registrados: {len(f)}" + (f"  (desde el {serie.fecha_de_dia(0):%d-%m-%Y})"
                                                     if serie.fecha_inicio is not None else ""),
                   "Días en cada fase: " + ", ".join(f"{x} {dur[x]}" for x in FASES),
                   "Secuencia coherente con el orden del proceso: " + ("sí" if resultado.es_coherente() else "no"),
                   f"Temperatura máxima: {np.max(serie.temperaturas):.1f} °C"]
        if indicadores is not None:
            resumen.append("Higienización (más de 55 °C durante 3 días): "
                           + indicadores.texto_higienizacion(serie))
        if proyeccion is not None:
            resumen.append("Proyección: " + proyeccion.mensaje)
        if manejos:
            resumen.append(f"Manejos registrados: {len(manejos)} (líneas azules en el gráfico)")
        fig.text(0.07, 0.515, "Resumen", fontsize=12, weight="bold")
        fig.text(0.07, 0.505, "\n".join(resumen), fontsize=9.5, va="top", linespacing=1.6)

        fig.text(0.07, 0.38, "Tramos identificados", fontsize=12, weight="bold")
        ax_t = fig.add_axes([0.07, 0.17, 0.86, 0.2])
        ax_t.axis("off")
        if len(tramos):
            tabla = ax_t.table(cellText=tramos.values, colLabels=list(tramos.columns), loc="upper left",
                               cellLoc="center")
            tabla.auto_set_font_size(False)
            tabla.set_fontsize(8.5)
            tabla.scale(1, 1.3)
            for (r, c), celda in tabla.get_celld().items():
                if r == 0:
                    celda.set_facecolor("#dddddd")
                elif c == 0:
                    celda.set_facecolor(COLORES[tramos.iloc[r - 1]["Fase"]])
        textos = [f"• {a.mensaje}" for a in avisos] or ["• Sin observaciones de validación."]
        textos += [f"• Manejo — {m.texto(serie)}" for m in manejos]
        fig.text(0.07, 0.13, "Avisos de validación", fontsize=12, weight="bold")
        import textwrap
        fig.text(0.07, 0.12, "\n".join(textwrap.fill(x, 110) for x in textos), fontsize=8.5, va="top")
        fig.text(0.07, 0.025, "Fases identificadas automáticamente a partir de la temperatura. Son una ayuda "
                 "para el seguimiento del proceso y no reemplazan un análisis de madurez (p. ej., índice de "
                 "germinación).", fontsize=7, color="0.4", wrap=True)
        with PdfPages(ruta) as pdf:
            pdf.savefig(fig)
        plt.close(fig)

    def exportar_comparacion_pdf(self, elementos, resumen: pd.DataFrame, ruta, tecnica: str = "") -> None:
        """Comparación de varias pilas: gráficos (6 por página) y tabla resumen."""
        cols = [("Pila", "pila"), ("Inicio", "fecha_inicio_registro"), ("Días", "dias"),
                ("T máx", "t_max"), ("Días ≥40", "dias_sobre_40"), ("Ini. term.", "inicio_termófila"),
                ("Ini. enfr.", "inicio_enfriamiento"), ("Ini. mad.", "inicio_maduración"),
                ("55 °C×3d", "higienizacion_55"), ("Fase actual", "fase_actual")]
        x_max = max(p.tiempos.max() for _, p, _ in elementos) + 1
        with PdfPages(ruta) as pdf:
            for k in range(0, len(elementos), 6):
                grupo = elementos[k:k + 6]
                fig, axs = plt.subplots(6, 1, figsize=(8.27, 11.69), sharex=True)
                fig.suptitle(f"Comparación de pilas · {tecnica} · {datetime.now():%d-%m-%Y}", fontsize=12,
                             weight="bold", x=0.07, ha="left", y=0.985)
                for ax in axs[len(grupo):]:
                    ax.axis("off")
                for ax, (cruda, serie, res) in zip(axs, grupo):
                    for fase, ini, fin in res.segmentos():
                        ax.axvspan(ini, fin, color=COLORES[fase], alpha=0.7, lw=0)
                    ax.plot(cruda.tiempos, cruda.temperaturas, "o", color="0.35", ms=2.5)
                    ax.plot(serie.tiempos + 0.5, serie.temperaturas, color="k", lw=1.2)
                    ax.axhline(40, color="firebrick", ls=":", lw=0.8)
                    ax.set_xlim(0, x_max)
                    ax.set_ylim(5, 75)
                    desde = f" · desde {serie.fecha_de_dia(0):%d-%m-%Y}" if serie.fecha_inicio is not None else ""
                    ax.set_title(f"{cruda.nombre}{desde} · fase actual: {res.fase_actual()}", fontsize=9, loc="left")
                    ax.set_ylabel("°C", fontsize=8)
                    ax.tick_params(labelsize=7)
                axs[len(grupo) - 1].set_xlabel("Días desde el inicio de cada registro")
                axs[len(grupo) - 1].tick_params(labelbottom=True)
                handles = [plt.Rectangle((0, 0), 1, 1, color=COLORES[x], alpha=0.7) for x in FASES]
                fig.legend(handles, FASES, loc="lower center", ncol=4, fontsize=8)
                fig.tight_layout(rect=(0, 0.03, 1, 0.97))
                pdf.savefig(fig)
                plt.close(fig)
            # tabla resumen (hasta 28 filas por página)
            for k in range(0, max(len(resumen), 1), 28):
                fig = plt.figure(figsize=(11.69, 8.27))
                fig.text(0.04, 0.95, "Resumen de la comparación", fontsize=13, weight="bold")
                ax = fig.add_axes([0.03, 0.05, 0.94, 0.86])
                ax.axis("off")
                filas = []
                for _, r in resumen.iloc[k:k + 28].iterrows():
                    fila = []
                    for _, c in cols:
                        v = r.get(c)
                        if v is None or (isinstance(v, float) and np.isnan(v)):
                            fila.append("—")
                        elif c.startswith("inicio_"):
                            fe = r.get("fecha_" + c)
                            fila.append(f"{fe} (d{int(v)})" if isinstance(fe, str) else f"día {int(v)}")
                        elif isinstance(v, (float, np.floating)) and c != "t_max":
                            fila.append(str(int(v)))
                        else:
                            fila.append(str(v))
                    filas.append(fila)
                tabla = ax.table(cellText=filas, colLabels=[n for n, _ in cols], loc="upper center",
                                 cellLoc="center")
                tabla.auto_set_font_size(False)
                tabla.set_fontsize(7.5)
                tabla.scale(1, 1.35)
                for (r, c), celda in tabla.get_celld().items():
                    if r == 0:
                        celda.set_facecolor("#dddddd")
                    elif cols[c][1] == "fase_actual":
                        celda.set_facecolor(COLORES.get(filas[r - 1][c], "white"))
                pdf.savefig(fig)
                plt.close(fig)
