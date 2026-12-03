"""
tablas_informe.py — Tesis INFO-1197, Etapa 4
Escribe en el informe final las cifras del bootstrap, para que el texto y las
tablas salgan siempre de los resultados guardados:
  informe_final/tablas/bootstrap_macros.tex   comandos con las cifras usadas en el texto
  informe_final/tablas/tabla_bootstrap.tex    tabla de resultados por técnica
Requiere haber ejecutado: python experimentos/bootstrap_final.py --resumir
"""

from pathlib import Path

import pandas as pd

OUT = Path("informe_final") / "tablas"
B = Path("salida_etapa4") / "bootstrap"


def c(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def miles(n):
    return f"{int(n):,}".replace(",", ".")


def main():
    r = pd.read_csv(B / "bootstrap_resumen.csv").set_index("metodo")
    p = pd.read_csv(B / "bootstrap_particiones.csv").iloc[0]
    macros = {
        "btRep": miles(p.repeticiones), "btEval": miles(p.evaluables), "btOOB": c(p.oob_media, 1),
        "btPct": c(p.pct_prueba_media, 0), "btPctMin": c(p.pct_prueba_min, 0), "btPctMax": c(p.pct_prueba_max, 0),
        "btDiasEnt": miles(round(p.dias_entrenamiento_media)), "btDiasPru": miles(round(p.dias_prueba_media)),
    }
    for m, k in (("Híbrido", "Hib"), ("DTW", "DTW"), ("KNN-DTW", "KNN")):
        macros[f"bt{k}"] = c(r.loc[m, "f1_macro_media"])
        macros[f"bt{k}Lo"] = c(r.loc[m, "f1_macro_p2.5"])
        macros[f"bt{k}Hi"] = c(r.loc[m, "f1_macro_p97.5"])
    (OUT / "bootstrap_macros.tex").write_text(
        "% Generado por experimentos/tablas_informe.py\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")

    filas = []
    for m in ("Híbrido", "DTW", "KNN-DTW"):
        x = r.loc[m]
        filas.append(f"{m} & {c(x['f1_macro_media'])} & [{c(x['f1_macro_p2.5'])}; {c(x['f1_macro_p97.5'])}] & "
                     + " & ".join(c(x[f'f1_{f}_media']) for f in ("mesófila", "termófila", "enfriamiento", "maduración"))
                     + f" & {c(x['exactitud_media'])} \\\\")
    tabla = r"""\begin{table}[htbp]
\centering
\small
\caption{Bootstrap OOB con las 28 curvas del conjunto oficial: media del F1 en las curvas fuera de la bolsa e intervalo del 95\,\%.}
\label{tab:bootstrap}
\begin{tabular}{lccccccc}
\toprule
 & F1 & Intervalo & \multicolumn{4}{c}{F1 por fase (media)} & \\
T\'ecnica & macro & del 95\,\% & Mes. & Term. & Enfr. & Mad. & Exactitud \\
\midrule
""" + "\n".join(filas) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (OUT / "tabla_bootstrap.tex").write_text(tabla, encoding="utf-8")
    print(macros)


if __name__ == "__main__":
    main()
