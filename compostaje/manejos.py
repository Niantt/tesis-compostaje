"""Registro de manejos de la pila (volteo, riego, material agregado...).

El profesor co-guía explicó que los recalentamientos casi siempre ocurren después de
un manejo. Registrar los manejos junto a la temperatura permite ver esa relación.

Los manejos de un registro se guardan en un archivo CSV al lado del registro, con el
mismo nombre y el sufijo `_manejos` (por ejemplo, `PILA_16_manejos.csv`), para que se
carguen solos la próxima vez que se abra el registro.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .resultado import ResultadoFases
from .serie import SerieTemperatura
from .validador import Aviso

TIPOS = ["Volteo", "Riego", "Material agregado", "Aireación", "Anotación de campo", "Otro"]
DIAS_ANTES_RECALENTAMIENTO = 5      # un manejo hasta 5 días antes puede explicar un recalentamiento


@dataclass
class Manejo:
    dia: int
    tipo: str
    nota: str = ""

    def texto(self, serie: SerieTemperatura | None = None) -> str:
        cuando = serie.texto_dia(self.dia) if serie is not None else f"día {self.dia}"
        return f"{cuando}: {self.tipo}" + (f" — {self.nota}" if self.nota else "")


def ruta_manejos(ruta_registro) -> Path:
    r = Path(ruta_registro)
    return r.with_name(f"{r.stem}_manejos.csv")


def guardar(manejos, ruta_registro, serie: SerieTemperatura | None = None) -> Path:
    destino = ruta_manejos(ruta_registro)
    filas = []
    for m in sorted(manejos, key=lambda m: m.dia):
        fila = {"dia": int(m.dia), "tipo": m.tipo, "nota": m.nota}
        if serie is not None and serie.fecha_inicio is not None:
            fila = {"fecha": serie.fecha_de_dia(m.dia).strftime("%d-%m-%Y"), **fila}
        filas.append(fila)
    pd.DataFrame(filas, columns=(["fecha"] if serie is not None and serie.fecha_inicio is not None else [])
                 + ["dia", "tipo", "nota"]).to_csv(destino, index=False, encoding="utf-8-sig")
    return destino


def leer(ruta_registro) -> list[Manejo]:
    origen = ruta_manejos(ruta_registro)
    if not origen.exists():
        return []
    df = pd.read_csv(origen, encoding="utf-8-sig").fillna("")
    return [Manejo(int(r["dia"]), str(r["tipo"]), str(r["nota"])) for _, r in df.iterrows()]


def desde_notas(serie: SerieTemperatura) -> list[Manejo]:
    """Anotaciones que venían en una columna de texto del propio registro (p. ej., 'Observación')."""
    return [Manejo(int(round(d)), "Anotación de campo", str(t)) for d, t in serie.metadatos.get("notas", [])]


def recalentamientos(resultado: ResultadoFases) -> list[int]:
    """Día de inicio de cada retorno a la fase termófila después del enfriamiento."""
    seg = resultado.segmentos()
    return [int(ini) for (a, _, _), (b, ini, _) in zip(seg, seg[1:]) if a == "Enfriamiento" and b == "Termófila"]


def relacionar(manejos, resultado: ResultadoFases, serie: SerieTemperatura | None = None) -> list[Aviso]:
    """Para cada recalentamiento, indica si un manejo de los días previos puede explicarlo."""
    out = []
    for d in recalentamientos(resultado):
        previos = [m for m in manejos if 0 <= d - m.dia <= DIAS_ANTES_RECALENTAMIENTO
                   and m.tipo != "Anotación de campo"]
        cuando = serie.texto_dia(d) if serie is not None else f"día {d}"
        if previos:
            m = max(previos, key=lambda m: m.dia)
            out.append(Aviso("info", f"Recalentamiento desde {cuando}, {d - m.dia} día(s) después de: "
                                     f"{m.tipo.lower()}" + (f" ({m.nota})" if m.nota else "") + "."))
        else:
            out.append(Aviso("info", f"Recalentamiento desde {cuando} sin un manejo registrado en los "
                                     f"{DIAS_ANTES_RECALENTAMIENTO} días previos."))
    return out
