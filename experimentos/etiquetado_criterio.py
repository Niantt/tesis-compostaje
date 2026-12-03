"""
etiquetado_criterio.py — Tesis INFO-1197, Etapa 4
Propuesta de etiquetas de fase para las pilas de campo, aplicando el criterio
común acordado con el profesor co-guía (reunión del 5 de noviembre de 2026).

Reglas (sobre la curva diaria suavizada):
  Termófila     comienza el primer día con T >= 40 °C.
  Enfriamiento  comienza el primer día, después del pico principal, que inicia
                3 días seguidos bajo 40 °C (mesófila II).
  Maduración    comienza el primer día del enfriamiento desde el cual la curva
                se estabiliza: en los 7 días siguientes varía a lo más 3 °C y
                nunca vuelve a subir más de 8 °C sobre ese día.
  Mesófila      desde el inicio hasta la termófila.
Los parámetros se calibraron con las 5 series etiquetadas (molde): error medio
de 1,2 días en la termófila, 2,4 en el enfriamiento y 6,0 en la maduración.

Casos que se marcan para revisión:
  - la pila no llega a 40 °C, o apenas lo supera (< 42 °C): dudosa;
  - la termófila parte después del día 10: mesófila alargada (la pila "no partió");
  - recalentamientos sobre 40 °C después del enfriamiento;
  - la maduración no queda como la fase más larga;
  - pilas con anotaciones de campo: se usan las anotaciones (criterio aceptado por
    el co-guía) y se indica la diferencia con las reglas.
También se informa si la pila cumple la norma de higienización (> 55 °C durante
al menos 3 días seguidos). Es información, no define la fase.

Salidas (salida_etapa4/etiquetado/):
  propuesta_etiquetas.csv     inicio de cada fase (día y fecha) y observaciones
  Etiquetado_propuesto.xlsx   planilla para revisar
  Etiquetado_propuesto.pdf    una página por pila con la propuesta sobre la curva
  calibracion_molde.csv       reglas frente a las 5 series etiquetadas

Uso: python experimentos/etiquetado_criterio.py [ruta.xlsx]
"""

import sys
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
from compostaje import COLORES, FASES  # noqa: E402
from compostaje.compilacion import cargar_conjunto, cargar_todo  # noqa: E402

warnings.filterwarnings("ignore")

UMBRAL = 40.0
DIAS_BAJO = 3
VENTANA_MAD, RANGO_MAD, SUBIDA_MAD = 7, 3.0, 8.0
MESOFILA_LARGA = 10
NORMA_T, NORMA_DIAS = 55.0, 3

# Anotaciones de campo aceptadas como etiqueta (fecha de inicio de cada fase).
# Pila 15: anotaciones del 7, 16 y 18 de abril de 2025.
ANOTACIONES = {
    "PILA_15": {"Termófila": "2025-04-07", "Enfriamiento": "2025-04-16", "Maduración": "2025-04-18"},
}
# Pila 11: las anotaciones indican que nunca dejó la fase mesófila antes de madurar.
SIN_TERMOFILA_SEGUN_CAMPO = {"PILA_11": "2025-05-15"}


def reglas(T):
    """Día de inicio de termófila, enfriamiento y maduración (None si no ocurre)."""
    T = np.asarray(T, float)
    n = len(T)
    arriba = np.flatnonzero(T >= UMBRAL)
    if len(arriba) == 0:
        return None, None, None
    t = int(arriba[0])
    pico = t + int(np.argmax(T[t:t + 30]))
    e = next((d for d in range(pico, n - DIAS_BAJO + 1) if np.all(T[d:d + DIAS_BAJO] < UMBRAL)), None)
    if e is None:
        return t, None, None
    m = None
    for d in range(e, n - 3):
        w = T[d:min(n, d + VENTANA_MAD)]
        if w.max() - w.min() <= RANGO_MAD and np.all(T[d:] <= T[d] + SUBIDA_MAD):
            m = d
            break
    return t, e, m


def coma(x):
    return f"{x:.1f}".replace(".", ",")


def racha_max(mask):
    mejor = run = 0
    for v in mask:
        run = run + 1 if v else 0
        mejor = max(mejor, run)
    return mejor


def fases_por_dia(n, t, e, m):
    f = np.array(["Mesófila"] * n, dtype=object)
    for fase, ini in (("Termófila", t), ("Enfriamiento", e), ("Maduración", m)):
        if ini is not None:
            f[ini:] = fase
    return f


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else "Compilacion_temperatura_compost.xlsx"
    out = Path("salida_etapa4") / "etiquetado"
    out.mkdir(parents=True, exist_ok=True)
    crudo, _, _ = cargar_todo(ruta)
    series, _, _ = cargar_conjunto(ruta)

    # 1. Calibración con el molde (5 series etiquetadas)
    cal = []
    for s in series:
        if not s.etiquetada:
            continue
        ref = [int(np.flatnonzero(s.fase_ref == f)[0]) for f in FASES[1:]]
        pro = reglas(s.temperaturas)
        cal.append(dict(serie=s.nombre, **{f"ref_{f}": r for f, r in zip(FASES[1:], ref)},
                        **{f"reglas_{f}": p for f, p in zip(FASES[1:], pro)},
                        **{f"error_{f}": abs(p - r) if p is not None else None
                           for f, p, r in zip(FASES[1:], pro, ref)}))
    cal = pd.DataFrame(cal)
    cal.to_csv(out / "calibracion_molde.csv", index=False)
    print("Calibración con el molde:\n", cal.to_string(index=False))

    # 2. Propuesta para las pilas de campo
    filas, figuras = [], []
    for s in series:
        if s.etiquetada or not s.nombre.startswith("PILA_"):
            continue
        c = crudo[crudo.serie_id == s.nombre].sort_values("fecha")
        f0 = c["fecha"].min().normalize()
        T = s.temperaturas
        n = len(T)
        dia = lambda fecha: int((pd.Timestamp(fecha) - f0).days)  # noqa: E731
        t, e, m = reglas(T)
        obs, estado = [], "Revisar"
        fuente = "Reglas"
        if s.nombre in ANOTACIONES:
            a = ANOTACIONES[s.nombre]
            obs.append(f"Se usan las anotaciones de campo (reglas: termófila día {t}, "
                       f"enfriamiento día {e}, maduración día {m}).")
            t, e, m = dia(a["Termófila"]), dia(a["Enfriamiento"]), dia(a["Maduración"])
            fuente = "Anotación de campo"
        if s.nombre in SIN_TERMOFILA_SEGUN_CAMPO:
            obs.append("Según las anotaciones de campo nunca dejó la fase mesófila; "
                       "el alza a 40 °C fue breve. Se sugiere excluirla.")
            m = dia(SIN_TERMOFILA_SEGUN_CAMPO[s.nombre])
            t = e = None
            fuente = "Anotación de campo"
            estado = "Dudosa"
        tmax = float(T.max())
        if tmax < UMBRAL:
            obs.append(f"No llega a 40 °C (máx. {tmax:.1f} °C): sin fase termófila. Se sugiere excluirla.")
            estado = "Dudosa"
        elif tmax < UMBRAL + 2 and estado != "Dudosa":
            obs.append(f"Apenas supera los 40 °C (máx. {tmax:.1f} °C): termófila poco clara.")
            estado = "Dudosa"
        if t is not None and t > MESOFILA_LARGA:
            obs.append(f"La termófila parte el día {t}: mesófila alargada (la pila tardó en partir).")
        if e is not None:
            rec = np.flatnonzero(T[e:] >= UMBRAL)
            if len(rec) >= 2:
                a, b = e + int(rec[0]), e + int(rec[-1])
                obs.append(f"Recalentamiento sobre 40 °C entre los días {a} y {b} "
                           f"(máx. {T[e:].max():.1f} °C), dentro del enfriamiento.")
        if t is not None and e is None:
            obs.append("No baja de 40 °C de forma sostenida: sin enfriamiento ni maduración.")
        if e is not None and m is None:
            obs.append("La curva no se estabiliza: sin maduración.")
        fpd = fases_por_dia(n, t, e, m)
        dur = {f: int((fpd == f).sum()) for f in FASES}
        if m is not None and dur["Maduración"] < max(dur.values()):
            obs.append("La maduración no alcanza a ser la fase más larga: el registro termina poco después de que comienza.")
        norma = racha_max(T > NORMA_T)
        fila = dict(pila=s.nombre, inicio_registro=f0.date(), dias=n, temp_max=round(tmax, 1),
                    fuente=fuente, estado_sugerido=estado)
        for fase, ini in (("termofila", t), ("enfriamiento", e), ("maduracion", m)):
            fila[f"{fase}_dia"] = ini
            fila[f"{fase}_fecha"] = (f0 + pd.Timedelta(days=ini)).date() if ini is not None else None
        fila.update({f"dur_{f.lower()}": dur[f] for f in FASES})
        fila["norma_55C_3dias"] = "Sí" if norma >= NORMA_DIAS else "No"
        fila["observaciones"] = " ".join(obs)
        filas.append(fila)
        figuras.append((s, c, f0, fpd, fila))

    tabla = pd.DataFrame(filas)
    orden = {"Revisar": 0, "Dudosa": 1}
    tabla.to_csv(out / "propuesta_etiquetas.csv", index=False)
    print("\nPropuesta:\n", tabla.drop(columns=["observaciones"]).to_string(index=False))

    # 3. PDF: una página por pila
    with PdfPages(out / "Etiquetado_propuesto.pdf") as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.text(0.06, 0.92, "Propuesta de etiquetas de fase — pilas de campo", fontsize=18, weight="bold")
        texto = (
            "Criterio común acordado con el profesor Andrés Pérez-San Martín (5 de noviembre de 2026):\n\n"
            "  • Termófila: comienza el primer día con temperatura de 40 °C o más.\n"
            "  • Enfriamiento (mesófila II): comienza cuando, después del pico, la pila pasa 3 días seguidos bajo 40 °C.\n"
            "  • Maduración: comienza cuando la curva se estabiliza (varía a lo más 3 °C en 7 días y no vuelve a subir\n"
            "    más de 8 °C). Es la cola de la curva y la fase más larga.\n"
            "  • Mesófila: desde el inicio hasta la termófila. Si la termófila parte después del día 10, la pila tardó en partir.\n\n"
            "Las reglas se calibraron con las 5 series etiquetadas (tesis doctoral y Peñailillo): error medio de\n"
            f"{coma(cal['error_Termófila'].mean())} días en el inicio de la termófila, "
            f"{coma(cal['error_Enfriamiento'].mean())} en el enfriamiento y "
            f"{coma(cal['error_Maduración'].mean())} en la maduración.\n\n"
            "Cómo revisar cada página:\n"
            "  1. Mira si los colores coinciden con lo que ves en la curva.\n"
            "  2. En la planilla, columna 'Revisión', escribe OK, Corregir o Dudosa.\n"
            "  3. Si corriges, anota el día correcto de inicio de cada fase en las columnas 'Corrección'.\n"
            "  4. Las pilas dudosas quedan fuera del entrenamiento (o se consultan al profesor Andrés).\n\n"
            "Líneas punteadas: 40 °C (umbral termófilo) y 55 °C (norma de higienización)."
        )
        fig.text(0.06, 0.86, texto, fontsize=11, va="top", family="sans-serif")
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORES[f], alpha=0.7) for f in FASES]
        fig.legend(handles, FASES, loc="lower left", bbox_to_anchor=(0.06, 0.08), ncol=4, fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)

        for s, c, f0, fpd, fila in figuras:
            fig, ax = plt.subplots(figsize=(11.7, 8.3))
            fechas = f0 + pd.to_timedelta(np.arange(len(fpd)), unit="D")
            ini = 0
            for k in range(1, len(fpd) + 1):
                if k == len(fpd) or fpd[k] != fpd[ini]:
                    ax.axvspan(fechas[ini], fechas[k - 1] + pd.Timedelta(days=1),
                               color=COLORES[fpd[ini]], alpha=0.7, lw=0)
                    ini = k
            ax.plot(c["fecha"], c["temp_c"], "o", color="0.3", ms=5, label="Mediciones")
            ax.plot(fechas + pd.Timedelta(hours=12), s.temperaturas, color="k", lw=1.4, label="Curva suavizada")
            ax.axhline(UMBRAL, color="firebrick", ls=":", lw=1)
            ax.axhline(NORMA_T, color="0.4", ls=":", lw=1)
            ax.set_ylim(5, 75)
            ax.set_ylabel("Temperatura (°C)")
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m"))
            ax.grid(alpha=0.3)
            ax.set_title(f"{s.nombre}   ·   estado sugerido: {fila['estado_sugerido']}   ·   fuente: {fila['fuente']}",
                         fontsize=13, loc="left")
            inicios = []
            for fase, k in (("Termófila", "termofila"), ("Enfriamiento", "enfriamiento"), ("Maduración", "maduracion")):
                d = fila[f"{k}_dia"]
                inicios.append(f"{fase}: " + (f"día {d} ({pd.Timestamp(fila[k + '_fecha']):%d-%m})" if d is not None else "—"))
            texto = "Inicio propuesto  →  " + "   ·   ".join(inicios)
            texto += f"\nNorma 55 °C × 3 días: {fila['norma_55C_3dias']}   ·   máx. {fila['temp_max']} °C"
            if fila["observaciones"]:
                import textwrap
                texto += "\n" + "\n".join(textwrap.wrap("Observaciones: " + fila["observaciones"], 150))
            fig.text(0.07, 0.03, texto, fontsize=10, va="bottom")
            handles = [plt.Rectangle((0, 0), 1, 1, color=COLORES[f], alpha=0.7) for f in FASES]
            ax.legend(handles, FASES, loc="upper right", fontsize=9)
            fig.subplots_adjust(bottom=0.22, top=0.93)
            pdf.savefig(fig)
            plt.close(fig)

    # 4. Planilla para revisar
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Propuesta"
    cab = ["Pila", "Inicio del registro", "Estado sugerido", "Fuente",
           "Termófila (día)", "Termófila (fecha)", "Enfriamiento (día)", "Enfriamiento (fecha)",
           "Maduración (día)", "Maduración (fecha)", "Norma 55 °C × 3 días", "Observaciones",
           "Revisión", "Corrección termófila (día)", "Corrección enfriamiento (día)",
           "Corrección maduración (día)", "Comentario"]
    ws.append(cab)
    for r in tabla.itertuples():
        ws.append([r.pila, r.inicio_registro, r.estado_sugerido, r.fuente,
                   r.termofila_dia, r.termofila_fecha, r.enfriamiento_dia, r.enfriamiento_fecha,
                   r.maduracion_dia, r.maduracion_fecha, r.norma_55C_3dias, r.observaciones,
                   "", "", "", "", ""])
    gris = PatternFill("solid", fgColor="DDDDDD")
    amarillo = PatternFill("solid", fgColor="FFF2CC")
    for celda in ws[1]:
        celda.font = Font(bold=True)
        celda.fill = gris
        celda.alignment = Alignment(wrap_text=True, vertical="center")
    for fila in ws.iter_rows(min_row=2):
        for celda in fila[12:]:
            celda.fill = amarillo
        fila[11].alignment = Alignment(wrap_text=True, vertical="top")
        for k in (1, 5, 7, 9):
            fila[k].number_format = "DD-MM-YYYY"
    anchos = [10, 12, 10, 14, 10, 12, 11, 12, 11, 12, 10, 70, 11, 12, 12, 12, 30]
    for i, w in enumerate(anchos):
        ws.column_dimensions[chr(65 + i)].width = w
    ws.freeze_panes = "B2"
    dv = DataValidation(type="list", formula1='"OK,Corregir,Dudosa"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"M2:M{ws.max_row}")
    ws2 = wb.create_sheet("Instrucciones")
    for linea in [
        "Cómo revisar la propuesta",
        "1. Abre Etiquetado_propuesto.pdf: hay una página por pila con las fases propuestas sobre la curva.",
        "2. En la columna 'Revisión' (amarilla) elige OK, Corregir o Dudosa.",
        "3. Si eliges Corregir, anota el día correcto en las columnas de corrección (día 0 = inicio del registro).",
        "   Deja en blanco las fases que no cambian.",
        "4. Dudosa = la pila queda fuera del entrenamiento (o se consulta al profesor Andrés).",
        "",
        "Criterio: termófila desde el primer día con 40 °C o más; enfriamiento cuando, tras el pico, pasa 3 días",
        "seguidos bajo 40 °C; maduración cuando la curva se estabiliza (varía a lo más 3 °C en 7 días).",
    ]:
        ws2.append([linea])
    ws2["A1"].font = Font(bold=True, size=13)
    ws2.column_dimensions["A"].width = 110
    wb.save(out / "Etiquetado_propuesto.xlsx")
    print(f"\nRevisar: {(tabla.estado_sugerido == 'Revisar').sum()} · Dudosas: {(tabla.estado_sugerido == 'Dudosa').sum()}")


if __name__ == "__main__":
    main()
